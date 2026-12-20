# DocMind Studio

One local web app with five tools for working with text and tabular data. It runs on your machine, needs no API key, and uses an LLM only if you provide one.

| Tool | What it does |
|---|---|
| **Ask** | Question answering over your PDFs/notes: hybrid retrieval (BM25 + semantic, fused with RRF, reranked), cited answers, refuses when unsupported |
| **Paper Navigator** | Pulls papers from arXiv (or your own CSV/JSONL), then semantic search, an interactive topic map, rising/falling topic detection, literature-review answers with citations |
| **RAG Lab** | Generates test questions from your corpus, searches 108 retrieval configurations on a training split, reports **held-out** results with a bootstrap confidence interval, and explains failures |
| **Data Chat** | Upload a CSV: automatic profile and data-quality flags, then plain-English questions answered with pandas code you can read |
| **AutoML Studio** | Pick a target column: leakage detection, 5-fold CV across four model families, held-out test, permutation importance, and a "try the model" form |
## Screenshots

![Ask with cited answers](docs/ask.png)
![Refuses off-topic questions](docs/refusal.png)
![Insights and knowledge gaps](docs/insights.png)
![AutoML](docs/AutoML.png)
![Data Chat](docs/datachat.png)
![API and keys](docs/api&Kkeys.png)

## Run it
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH=src                                   # Windows cmd: set PYTHONPATH=src
python -m uvicorn docmind.api:app --reload              # open http://127.0.0.1:8000
```
Optional: `export ANTHROPIC_API_KEY=...` (Windows cmd: `set ANTHROPIC_API_KEY=...`) enables written answers, written literature reviews, natural-language test questions in the Lab, and free-form questions in Data Chat. Without it every tool still works in an offline mode (the UI shows which).
**Product layer:** API keys (hashed, shown once, per-key rate limit, optional enforcement via `DOCMIND_REQUIRE_KEY=1`, admin token via `DOCMIND_ADMIN_TOKEN`), query log, 👍/👎 answer feedback, and an Insights page (answer rate, satisfaction, latency, most-cited docs, **knowledge gaps** = unanswered questions to write docs for, CSV export). Stored as JSONL under `data/store/`; single-process, no multi-tenant isolation yet.

UI: animated, strictly black & white (dark/light toggle); charts use shapes, fills and dash patterns instead of colour.

Also: `pytest -q` (37 tests), `python -m docmind.evaluate`, `docker build -t docmind . && docker run -p 8000:8000 docmind`.

## Measured results
All numbers below were produced by this code; the datasets are public ones in `data/samples/`.

**AutoML Studio** (80/20 split, test metrics on rows never used for training or selection)

| Dataset | Target | Winner | Held-out result | Baseline | Notes |
|---|---|---|---|---|---|
| Titanic (891 rows) | survived | Logistic regression | accuracy 0.81, ROC-AUC 0.84 | 0.62 | Detected and removed `alive` (it is the target in disguise) |
| Penguins (344) | species | Logistic regression | accuracy 0.99 | 0.44 | 3-class |
| Tips (244) | tip | Ridge regression | R² 0.56, RMSE 0.94 | RMSE 1.42 | |
| Diamonds (53,940) | price | Gradient boosting | R² 0.98, RMSE 546 | RMSE 3,981 | 26 s end to end |

**Data Chat**: offline answers are checked against direct pandas results in the tests (e.g. average tip by day, correlations, row counts). Generated code is AST-validated and run in a separate time-limited process; unsafe code (imports, `open`, dunder access, `eval`, `query`, file writers) is rejected.

**Retrieval at scale** (synthetic abstracts, timing only): 20,000 documents index in 4.5 s; hybrid search p50 3.4 ms, p95 3.7 ms. Topic analysis (TF-IDF, SVD, k-means, t-SNE, trends) of 5,000 papers takes 6 s.

**Topic discovery**: on a fixture with planted topics, cluster purity is 1.00 and the topic that was made to grow is ranked fastest-rising. This checks the pipeline, not real-world quality.

**Ask on the 18 sample notes**: recall@5 = 1.00 (standard) / 0.94 (hard paraphrases); hybrid does not beat BM25 on a corpus this small.

## What is and is not verified
- **arXiv fetching** could not be run in my development sandbox (the network blocked arXiv). The Atom parser and month-window logic are tested against a fixture in arXiv's documented format; the first live fetch happens on your machine. If it fails, use "bring your own" (CSV/JSONL with `title` and `abstract`).
- **LLM paths** (written answers, reviews, repair of failing data code) are tested against a mocked API only, not against the live service.
- The Lab's auto-generated questions are keyword-style when no LLM key is set, which favours keyword search; the Lab says so on screen and warns when its questions cannot single out a document.
- Ask abstains when `max BM25 / ln(1+N chunks) − query OOV rate < 0.12`. Tuned on 54 longer questions, checked on 39 short ones: kept 19/19 in-scope, refused 15/20 off-topic (misses: generic science/trivia). Queries with words absent from the corpus (e.g. "RAG") are refused.
- Scanned PDFs are not supported (no OCR). The code executor is defence in depth, not a hard sandbox: use it on your own data.
- Topics are unsupervised k-means clusters; labels are their top terms and can be imperfect. Trend growth over short windows is noisy.

## Layout
```
src/docmind/  bm25 · dense · pipeline · generate · chunking · evaluate   (retrieval engine)
              papers · lab · analyst · _runner · automl · llm · jobs     (studio modules)
              api · studio · static/                                      (FastAPI app + UI)
data/         corpus/ (sample notes) · samples/ (CSV datasets) · eval*.jsonl
tests/        37 tests incl. API flows, planted-topic recovery, leakage detection, mocked LLM
```

## Resume bullets (every number measured above)
- Built DocMind Studio, a full-stack AI and data-science workbench (FastAPI, scikit-learn, vanilla JS): hybrid RAG search, an arXiv topic-map and trend explorer, a RAG evaluation and auto-tuning lab, natural-language data analysis, and an AutoML studio; 37 automated tests.
- Implemented BM25 on an inverted index and hybrid retrieval (RRF + reranking) from scratch: 3.4 ms median search over 20,000 documents.
- Designed the RAG Lab to report tuning gains only on held-out questions with bootstrap confidence intervals, so it flags "no significant difference" instead of overstating improvements.
- Built an AutoML pipeline with automatic leakage detection (caught the target-duplicate column in Titanic), cross-validated model selection, and permutation importance: 0.98 R² on 54k-row Diamonds in 26 s.
- Built a safe natural-language-to-pandas analyst: AST validation plus isolated, time-limited execution, with every answer showing its code.
