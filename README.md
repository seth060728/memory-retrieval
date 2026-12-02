# Memory Retrieval for memeval

Eligibility-filtered BM25 retrieval system for the Memory Systems Challenge on make.fun.

- Filters events by the gold eligibility rule: the asking user's own, not superseded or archived, not resolved, not an open question, not pinned, and in scope.
- Ranks eligible events with BM25 over content plus canonical names and aliases, with fuzzy (edit distance 1, incl. transpositions) and prefix matching, alias expansion, supersession-successor boosts, scope matching and a small recency tiebreaker.
- Answers `[]` when no eligible event really matches the query, and handles blank queries as no evidence.

Run: `python3 main.py` — reads the single case in `/input/<id>.in` and writes `/output/<id>.out`.
