# wikievents_coref_llm

Annotator: William Roe. Year: 2026.

Coreference annotations bought in 2026-10 over WikiEvents documents (`annotate_coref.py`). Eval splits are a pair-majority vote of three draws. The WikiEvents event and entity annotations are the upstream corpus.

The notice covers the coreference clusters and the votes in these files. Each record's `provenance.notice` carries the copyright line. The notice does not relicense the source text.

## Notice

Copyright © 2026 William Roe. All Rights Reserved. Internal Research Use Only — Do Not Redistribute.

The underlying text is the WikiEvents corpus (https://github.com/raspberryice/gen-arg). It remains subject to that corpus's terms and must not be exported outside the research environment.

## Access

- These annotations are Proprietary / All Rights Reserved, Internal Research Use Only. Do not add a public LICENSE.md such as CC BY or MIT.
- Licenses govern distribution. If the files stay inside the lab, there is no third-party licensee.
- A public license file inside a private folder can be mistaken for redistribution permission if someone later uploads the folder.
- External collaborators at another institution need a Data Use Agreement from the institution, not a Creative Commons license.
- If an employer owns the IP, check with them before any license or external share.

This reflects standard research data management practices and is not formal legal advice.

## Files

- `data/wikievents_coref_llm.train.jsonl`
- `data/wikievents_coref_llm.dev.jsonl`
- `data/wikievents_coref_llm.test.jsonl`
