# Exercise 3: the vocabulary mapped onto Kvartal

One reasonable answer. Yours can differ as long as each noun is concrete.

| Term | For Kvartal (question answering over earnings calls and filings) |
|---|---|
| System under test | The whole pipeline: find the relevant passages in the filings, then write an answer from them |
| Input | An analyst's question plus the company and period it is about, e.g. "What was Q3 2025 gross margin?" for one company |
| Expected output | The figure or statement a financial analyst confirmed against the filing, e.g. "41.2%", plus the page it comes from |
| Test case | One question, its confirmed answer, and tags such as `numeric`, `guidance`, `multi-period` |
| Dataset | 200 such cases across 20 companies, written and checked by an analyst |
| Task | The function that takes the question and returns Kvartal's answer text |
| Scorer | For numeric questions: does the answer contain the expected figure? For others: a human or model-based check (chapters 6 and 7) |
| Score | 1.0 or 0.0 for that one answer, with the reason |
| Metric | Pass rate on numeric questions; share of answers with a correct source page |
| Run | The whole dataset through one version of the pipeline, saved with the date and the version |
| Baseline | The run for the version in production today |
| Offline eval | The 200 cases, run before each release |
| Online eval | Scoring a sample of real analyst questions each day, with no reference answers |
| Trace | For one question: the search query, the passages returned, the prompt sent to the model, the answer, tokens and timings |
