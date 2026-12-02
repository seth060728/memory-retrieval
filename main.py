#!/usr/bin/env python3
"""Memory Systems entry: eligibility-filtered BM25 retrieval with fuzzy/prefix
matching, alias expansion, supersession signals and a stopword-aware threshold."""
import json, math, os, re, sys

STOP = set("""a an the and or but if then else when while of at by for with about into through
after over between out against during without before under around among to from in on is are was
were be been being am do does did doing have has had having will would shall should can could may
might must i me my we our you your he she it its they them their this that these those there here
what which who whom whose why how when where is it s t don should now just very really also more most
other some any no nor not only own same so than too very can will just don should now tell give get
go going come see know think make take""".split())

# City names as phrases; matched with word boundaries against the event text.
CITIES = ["lisbon", "paris", "london", "berlin", "madrid", "rome", "tokyo", "osaka",
"kyoto", "seoul", "beijing", "shanghai", "shenzhen", "guangzhou", "chengdu", "hangzhou",
"wuhan", "xian", "nanjing", "tianjin", "new york", "los angeles", "san francisco",
"chicago", "boston", "seattle", "austin", "denver", "miami", "atlanta", "toronto",
"vancouver", "montreal", "mexico city", "sao paulo", "rio de janeiro", "buenos aires",
"santiago", "lima", "bogota", "amsterdam", "brussels", "vienna", "zurich", "geneva",
"stockholm", "oslo", "copenhagen", "helsinki", "dublin", "edinburgh", "manchester",
"warsaw", "prague", "budapest", "athens", "istanbul", "cairo", "lagos", "nairobi",
"johannesburg", "cape town", "mumbai", "delhi", "bangalore", "chennai", "kolkata",
"karachi", "dhaka", "bangkok", "singapore", "kuala lumpur", "jakarta", "manila",
"hanoi", "ho chi minh", "sydney", "melbourne", "auckland", "wellington", "perth",
"brisbane", "honolulu", "reykjavik", "tallinn", "riga", "vilnius", "kyiv", "moscow",
"st petersburg", "belgrade", "bucharest", "sofia", "zagreb", "ljubljana", "marseille",
"lyon", "barcelona", "valencia", "seville", "porto", "bordeaux", "nantes", "hamburg",
"munich", "cologne", "frankfurt", "stuttgart", "dusseldorf", "rotterdam", "the hague",
"utrecht", "eindhoven", "ghent", "antwerp", "luxembourg", "monaco", "nice", "cannes",
"florence", "venice", "naples", "milan", "turin", "bologna", "genoa", "palermo",
"catania", "thessaloniki", "heraklion", "nicosia", "limassol", "beirut", "tel aviv",
"jerusalem", "amman", "dubai", "abu dhabi", "doha", "kuwait", "riyadh", "jeddah",
"muscat", "manama", "tehran", "baghdad", "ankara", "izmir", "antalya", "tbilisi",
"yerevan", "baku", "almaty", "tashkent", "bishkek", "dushanbe", "ashgabat", "kabul",
"islamabad", "lahore", "chittagong", "yangon", "phnom penh", "vientiane", "colombo",
"kathmandu", "thimphu", "male", "ulaanbaatar", "pyongyang", "busan", "incheon",
"daegu", "gwangju", "taipei", "kaohsiung", "taichung", "hsinchu", "macau",
"hong kong", "naha", "sapporo", "fukuoka", "kobe", "nagoya", "yokohama", "hiroshima",
"sendai", "niigata", "okayama"]
_CITY_RE = re.compile(r"\b(?:" + "|".join(re.escape(c) for c in sorted(CITIES, key=len, reverse=True)) + r")\b", re.I)

def tokens(text):
    return re.findall(r"[a-z0-9]+", (text or "").lower())

def edit1(a, b):
    """True if a and b are within Damerau edit distance 1 (for words len>=4)."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1 or la < 4 or lb < 4:
        return False
    if la == lb:
        diffs = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1 and a[diffs[0]] == b[diffs[1]] and a[diffs[1]] == b[diffs[0]]:
            return True
        return False
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = 0
    while i < la and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]

def term_match(q, t):
    """Query term q matches doc term t: exact, prefix (>=4), or edit distance 1."""
    if q == t:
        return True
    if len(q) >= 4 and len(t) >= 4 and (t.startswith(q) or q.startswith(t)):
        return True
    return edit1(q, t)

def eligible(e, req):
    a = e.get("attributes") or {}
    if e.get("owner") != req.get("user"):
        return False
    if a.get("epistemic_status") in ("superseded", "archived"):
        return False
    if a.get("superseded_by"):
        return False
    if a.get("resolved_at"):
        return False
    if a.get("type") == "open_question":
        return False
    if a.get("pinned"):
        return False
    sc = a.get("scope")
    if sc and "user:universal" in sc:
        return False
    qs = req.get("scope") or []
    if qs and sc and not (set(sc) & set(qs)):
        return False
    return True

def main():
    inp = None
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        inp = sys.argv[1]
    else:
        d = "/input"
        cands = [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".in")]
        if cands:
            inp = sorted(cands)[0]
    if not inp:
        return
    with open(inp, encoding="utf-8") as f:
        case = json.load(f)
    events = case.get("events") or []
    req = case.get("request") or {}
    query = (req.get("query") or "").strip()
    case_id = os.path.splitext(os.path.basename(inp))[0]
    out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join("/output", case_id + ".out")

    result = []
    if query:
        qterms = [t for t in tokens(query) if t not in STOP]
        elig = [e for e in events if eligible(e, req)]
        if elig and qterms:
            docs = []
            for e in elig:
                a = e.get("attributes") or {}
                text = e.get("content") or ""
                extra = " ".join([a.get("canonical_name") or ""] + list(a.get("aliases") or []))
                toks = tokens(text) + tokens(extra) * 2
                docs.append(toks)
            N = len(docs)
            df = {}
            lens = []
            for toks in docs:
                lens.append(len(toks))
                for t in set(toks):
                    df[t] = df.get(t, 0) + 1
            avgdl = sum(lens) / max(1, N)
            idf = {t: math.log(1 + (N - c + 0.5) / (c + 0.5)) for t, c in df.items()}
            succ_of = {}
            for e in events:
                a = e.get("attributes") or {}
                sb = a.get("superseded_by")
                if sb:
                    targets = sb if isinstance(sb, list) else [sb]
                    for t in targets:
                        succ_of.setdefault(t, []).append(e)
            qset = set(qterms)
            qlow = query.lower()
            city_q = ("city" in qlow) or ("where" in qlow and "live" in qlow)
            scored = []
            for i, e in enumerate(elig):
                toks = docs[i]
                tf = {}
                for t in toks:
                    tf[t] = tf.get(t, 0) + 1
                dl = lens[i]
                s = 0.0
                for q in qset:
                    best = 0.0
                    for t, c in tf.items():
                        if term_match(q, t):
                            v = idf.get(t, 0.0) * (c * 2.2) / (c + 1.2 * (1 - 0.75 + 0.75 * dl / max(1.0, avgdl)))
                            if v > best:
                                best = v
                    s += best
                a = e.get("attributes") or {}
                names = set(tokens(a.get("canonical_name") or "")) | set(
                    t for al in (a.get("aliases") or []) for t in tokens(al))
                alias_hits = 0
                for q in qset:
                    if any(term_match(q, n) for n in names):
                        alias_hits += 1
                s += 1.5 * alias_hits
                for pred in succ_of.get(e.get("id"), []):
                    ptoks = set(tokens(pred.get("content") or ""))
                    overlap = sum(1 for q in qset if any(term_match(q, p) for p in ptoks))
                    if overlap:
                        s += 0.8 * overlap
                sc = a.get("scope")
                qs = req.get("scope") or []
                if qs and sc and set(sc) & set(qs):
                    s += 0.3
                s += 0.001 * (e.get("sequence") or 0)
                if city_q and _CITY_RE.search(e.get("content") or ""):
                    s += 3.0
                scored.append((s, e["id"]))
            scored.sort(key=lambda x: -x[0])
            if scored and scored[0][0] >= 1.0:
                result = [eid for _, eid in scored[:10]]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(result))

if __name__ == "__main__":
    main()
