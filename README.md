# RAG Knowledge Distillation Platform: Bank Complaint Intelligence

**[Live demo: bank-complaint-intelligence.streamlit.app](https://bank-complaint-intelligence.streamlit.app)** (if it's asleep, click "Yes, get this app back up" and wait about 30 seconds)

An end-to-end data project on **4 million real consumer complaints** published by the US Consumer Financial Protection Bureau (CFPB). It covers three jobs a bank's data team does:

1. **Data engineering:** a bronze, silver and gold pipeline that turns 1.9 GB of raw CSV into clean, tested tables with DuckDB and Parquet.
2. **Analytics:** SQL that answers business questions. Which banks pay customers back most often? Which complaint types are growing? Do older customers get the same outcomes as everyone else?
3. **AI on top of the data:**
   - **RAG (retrieval-augmented generation):** ask a question in plain English and get an answer quoted from real complaints, each tagged with its complaint ID.
   - **Knowledge distillation:** a large "teacher" model trains a small "student" model to route complaints. The student keeps the teacher's accuracy while being 18x smaller and about 18x faster.

Every number below comes from the code in this repo and can be rebuilt with one command.

![The app: ask a question, get an answer quoted from real complaints with their IDs](images/app_ask.png)

**In the live app you can:**
- **Ask the complaints:** type a question and get an answer quoted from real customers. Matching words are highlighted, and each quote links to the complaint on the CFPB site. One click narrows the search to a single bank or to cases where money was paid back.
- **Read a bank's report card:** pick any of 29 large banks to see its money-back rate and rank, its monthly trend, how its issue mix compares with other banks, and quotes from its customers.
- **Beat the AI:** read a real complaint the models never saw, pick the team that should handle it, and see whether you beat the small student model and the big teacher model. You can also paste your own complaint and watch the model colour the words that drove its decision.
- **Explore the map:** see complaints and money-back rates by state, plus a clickable treemap of every issue.

---

## What I found

**Complaints peaked in December and January.** Credit card complaints rose from about 5,850 a month (July to November 2025) to 8,467 in January 2026.

![Change in complaints by issue](images/03_issue_trend.png)

**Card purchase disputes grew fastest: +56%.** They went from 3,437 in July and August to 5,356 in January and February. Complaints about how a company investigated a problem also grew 56%, and fees and interest grew 37%. Opening a bank account was the only issue that fell (−9%).

**How often a bank pays money back varies four-fold between banks.** Of all bank and card-issuer complaints, 14.6% ended with the company paying money back. Among the 12 largest banks, the rate runs from 36% at Bank of America and 28% at Citibank to 10% at JPMorgan Chase and Capital One and 8% at U.S. Bank. A higher rate can mean a bank fixes problems more often, not that it has more of them. Complaint counts are also not adjusted for bank size.

![Money-back rate by bank](images/02_relief_by_bank.png)

**Fee and interest complaints are the most likely to be refunded.** On credit cards, 30.7% of fee and interest complaints and 26.1% of purchase disputes end with money back, compared with 2.2% of complaints about getting a card. Small amounts are refunded more often: 33% of card complaints under $100, against 14% of those over $10,000.

**Older Americans get money back more often on credit cards:** 21.3% of the time, against 16.2% for other customers. This uses the CFPB's own tags on each complaint.

---

## How it works

```mermaid
flowchart LR
    A[4 CFPB zip files<br/>1.9 GB CSV, 4.0M rows] --> B[Bronze<br/>Parquet, untouched<br/>+ lineage columns]
    B --> C[Silver<br/>117,179 bank complaints<br/>typed, cleaned, 15 checks]
    C --> D[Gold<br/>11 SQL tables]
    C --> E[Search index<br/>53,557 narratives<br/>94,956 chunks]
    C --> F[Teacher model<br/>311k features]
    F -->|soft labels| G[Student model<br/>2 MB]
    D --> H[Streamlit app]
    E --> H
    G --> H
```

| Step | What it does | Code |
|---|---|---|
| Bronze | Loads every row of every zip into Parquet, all as text, plus the source file, load time and a row hash. 1.9 GB of CSV becomes 239 MB. | `src/ingest_bronze.py` |
| Silver | Keeps credit cards plus checking and savings accounts, types dates and IDs, and makes the CFPB's privacy masks readable (`XX/XX/XXXX` becomes `[date]`). Pulls out dollar amounts and tags credit bureaus. **15 data quality checks**; the pipeline stops if a critical one fails. | `src/transform_silver.py` |
| Gold | 11 SQL queries in DuckDB: monthly volume, issue summary, bank scorecard, issue mix, trend, vulnerable customers, dollar amounts, channel and speed, states, and per-bank monthly and issue tables for the report cards. | `sql/*.sql`, `src/build_gold.py` |
| Search | Splits narratives into chunks and indexes them with **BM25**, the scoring behind most search engines, with word stemming. Filters by product, bank and date. Optional meaning search with sentence-transformer embeddings and FAISS. | `src/rag/` |
| Answers | Writes an answer from the retrieved complaints and cites the complaint IDs. Three writers: **quotes only** (free, offline, never invents text), a **local model through Ollama**, or **AWS Bedrock**. | `src/rag/answer.py` |
| Distillation | A large teacher classifier teaches a small student to route complaints to one of 16 product and issue teams. | `src/distill.py` |
| App | Ask questions, read bank report cards, play "beat the AI", explore the map. The model's word-by-word explanation is exact, because the student is a linear model. | `app.py`, `src/explain.py` |

### Data quality: what the checks found

All 4,039,912 rows loaded, and every Complaint ID is unique. The checks flagged:

- **11,782 complaints** filed under "Credit card" are about credit bureaus (Equifax, Experian, TransUnion), not card issuers. They are tagged and left out of bank scorecards.
- **2,060 complaints** repeat a story word for word under a different ID. They are kept for counts but indexed once.
- **824 complaints** have no state.
- **62,084 complaints** have no written story. They count toward the totals but can't be searched.
- The share of complaints with a story drops from 61% in July 2025 to 29% in February 2026. This is likely because the CFPB had not yet published every story for recent months.

Full results: [`reports/data_quality.csv`](reports/data_quality.csv)

### Search quality, measured

There's no answer key for "which complaints answer this question", so I used one the CFPB already provides: each complaint has a sub-issue the customer picked (e.g. "Charged too much interest"). For 48 sub-issues, the sub-issue becomes the question. A result counts as correct if its complaint has that sub-issue.

![Search quality](images/04_retrieval_eval.png)

| Method | Top-10 precision | Right answer in top 3 | Speed |
|---|---|---|---|
| Random pick | 3.9% | n/a | n/a |
| TF-IDF | 36.5% | 75.0% | 22 ms |
| BM25 | 41.7% | 81.2% | 3 ms |
| **BM25 + stemming (used in the app)** | **44.6%** | 79.2% | 4 ms |

Stemming reduces words to their root, so "charged" and "charges" match. It raises top-10 precision but slightly lowers top-3, so I report both rather than only the better one.

### Knowledge distillation, measured

**The task:** read a complaint and send it to the right team (product + issue), on 52,028 complaints with an 80/20 train and test split.

- **Teacher:** 311,314 word and character features with logistic regression. Accurate, but 39 MB and slow.
- **Student:** 32,768 hashed word stems with a linear model. Trained two ways, to measure what distillation adds:
  - **Hard labels:** learns only from the CFPB's single label for each complaint.
  - **Distilled:** learns from the teacher's probabilities, e.g. "70% fees, 25% payments". These carry more information than one right answer.

![Teacher vs student](images/05_distillation.png)

| Model | Accuracy | Macro F1 | Size | Time per 1,000 complaints |
|---|---|---|---|---|
| Teacher | 62.7% | 0.578 | 38.9 MB | 1.35 s |
| Student, hard labels | 60.7% | 0.526 | 2.1 MB | 0.08 s |
| **Student, distilled** | **62.7%** | **0.573** | **2.1 MB** | **0.08 s** |

Distillation recovered the teacher's accuracy, and it raised macro F1 by 4.7 points over the hard-label student. Macro F1 gives every team equal weight, so the gain is on the smaller teams. 63% accuracy across 16 teams is lower than it sounds because customers pick their own issue and often pick a close neighbour. Per-team results: [`reports/student_per_class.csv`](reports/student_per_class.csv)

---

## Run it yourself

The repo includes the full search index (all 53,557 narratives) and the trained student model, so the app runs right after cloning:

```bash
git clone https://github.com/khushu-cs/Rag-Knowledge-Distillation-Platform.git
cd Rag-Knowledge-Distillation-Platform
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

### Rebuild everything from the raw data

1. **Get the data.** Download these four public files from the [CFPB narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/) into `data/raw/`. Don't unzip them.
   - `CCDB_Export_12_July_2025_through_August_2025.zip`
   - `CCDB_Export_13_September_2025_through_October_2025.zip`
   - `CCDB_Export_14_November_2025_through_December_2025.zip`
   - `CCDB_Export_15_January_2026_through_February_2026.zip`
2. **Run the pipeline.** Run `python run_pipeline.py`. It takes about 10 minutes, most of it training the teacher. Add `--skip-distill` to skip that step, or `--dense` to also build embeddings.
3. **Run the tests.** Run `pytest`. There are 18 tests covering chunking, search, filters, citations, the LLM calls (mocked), distillation and the cleaning rules.

### Use a real LLM for answers (optional)

- **Ollama (free, local):** install [Ollama](https://ollama.com), run `ollama pull llama3.2`, then choose "Local model via Ollama" in the app.
- **AWS Bedrock:** run `pip install boto3` and set your AWS credentials the usual way. Optionally set `BEDROCK_MODEL_ID` and `AWS_REGION`, then choose "AWS Bedrock" in the app.

Both get the same instructions: answer only from the retrieved complaints and cite their IDs. Any citation that doesn't match a retrieved complaint is removed.

---

## Project layout

```
app.py                  Streamlit app
run_pipeline.py         runs every step in order
sql/                    the gold-layer SQL (DuckDB)
src/
  ingest_bronze.py      zips -> Parquet
  transform_silver.py   cleaning + data quality checks
  build_gold.py         runs sql/ -> data/gold/*.csv
  rag/                  chunking, BM25 index, retriever, answer writers, evaluation
  distill.py            teacher vs student
  make_game_set.py      held-out complaints for the "Beat the AI" game
  explain.py            word-by-word explanation of the student's choice
  names.py              readable bank and issue names
  make_charts.py        README charts
data/gold/              analysis tables (committed, small)
data/index/             search index over all 53,557 narratives (committed, 36 MB)
models/student.joblib   the distilled student (committed, 2 MB)
reports/                data quality, search and distillation results
tests/                  pytest suite
```

## Data source and limits

- **Source:** the [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/), narratives archive, July 2025 to February 2026. It is US government data in the public domain.
- **Narratives are not verified.** They are customers' own accounts, published with consent and with personal details removed by the CFPB.
- **Complaints are not a random sample of customers,** and counts are not adjusted for bank size.

**Built with:** Python, DuckDB, SQL, Parquet, pandas, scikit-learn, NLTK, Streamlit, Plotly, and optionally FAISS, sentence-transformers, Ollama and AWS Bedrock.
