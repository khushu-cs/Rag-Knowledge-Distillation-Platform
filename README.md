# RAG Knowledge Distillation Platform: Bank Complaint Intelligence

Live app: https://bank-complaint-intelligence.streamlit.app
(It's on free hosting, so it sleeps after a few quiet days. If you see a wake-up button, click it and give it about 30 seconds.)

The CFPB publishes the complaints consumers send in about banks, card issuers and other lenders, often with the customer's own written account. I took eight months of them, about 4 million rows, and built three things on top:

- a data pipeline that cleans and checks the raw files and turns them into analysis tables
- SQL analysis of the 117,179 complaints about credit cards and bank accounts
- an AI layer you can question in plain English. Answers quote real complaints and cite their IDs, and a small model routes new complaints to the right team.

Every number in this README comes from the code in this repo and can be rebuilt with one command.

![Asking the app a question](images/app_ask.png)

## Things you can try in the app

- **Ask the complaints.** Type a question and get an answer built from quotes of real customers. Each quote links to the original complaint on the CFPB site, and you can narrow the search to one bank, or to cases where money was paid back.
- **Bank report card.** Pick one of 29 large banks to see how often it pays customers back, how that ranks, what its customers complain about compared with other banks, and a few complaints in customers' own words.
- **Beat the AI.** Read a real complaint that neither model saw in training, pick the team that should handle it, and keep score against the two models. You can also paste in your own complaint and see which words pushed the model's decision.
- **Explore the map.** See complaints and money-back rates by state, plus a breakdown of every issue.

## What I found

**Complaints peaked over the holidays.** Credit card complaints ran at about 5,850 a month from July to November 2025, then jumped to 8,467 in January 2026.

**Disputed card purchases grew fastest.** They rose 56%, from 3,437 in July and August to 5,356 in January and February. Complaints about how a company investigated a problem also grew 56%, and fee and interest complaints grew 37%. Opening a bank account was the only issue that went down (by 9%).

![Change in complaints by issue](images/03_issue_trend.png)

**Banks differ a lot in how often they pay customers back.** Across all bank and card-issuer complaints, 14.6% ended with the customer getting money back. Among the 12 largest banks, the rate runs from 36% at Bank of America and 28% at Citibank, down to 10% at JPMorgan Chase and Capital One and 8% at U.S. Bank. A higher rate doesn't mean a bank has more problems; it may simply fix more of them. These counts also aren't adjusted for bank size. My [US banking platform](https://github.com/khushu-cs/enterprise-data-analytics-platform) does that part.

![Money-back rate by bank](images/02_relief_by_bank.png)

**Fee and interest complaints are the likeliest to get a refund.** On credit cards, 30.7% of fee and interest complaints and 26.1% of disputed purchases ended with money back, compared with 2.2% of complaints about getting a card in the first place. Small amounts also get refunded more often: 33% of card complaints under $100, against 14% of those over $10,000.

**Older customers get money back more often on credit cards.** The rate is 21.3% for older Americans, against 16.2% for everyone else, using the CFPB's own tags.

## How it works

```mermaid
flowchart LR
    A[4 CFPB zip files<br/>1.9 GB, 4.0M rows] --> B[Bronze<br/>raw Parquet]
    B --> C[Silver<br/>117,179 bank complaints]
    C --> D[Gold<br/>11 SQL tables]
    C --> E[Search index<br/>53,557 narratives]
    C --> F[Teacher model]
    F -->|soft labels| G[Student model, 2 MB]
    D --> H[Streamlit app]
    E --> H
    G --> H
```

**Pipeline.** The raw CSVs are loaded into Parquet untouched, then filtered to credit cards and bank accounts and cleaned. The CFPB masks private details with strings like `XX/XX/XXXX`, and the pipeline turns those into readable tags. Fifteen data quality checks run along the way. Two things they caught:

- 11,782 complaints filed under "Credit card" were actually about Equifax, Experian or TransUnion.
- 2,060 complaints repeated another one's text word for word.

Both groups are tagged rather than deleted. The analysis itself is plain SQL in DuckDB, in `sql/`.

**Search.** Each customer's story is split into passages and indexed with BM25, the same scoring idea most search engines use, with word stemming so "charged" also matches "charges". There's no answer key for "which complaints answer this question", so I used one the CFPB already provides. Every complaint has a sub-issue chosen by the customer, so I turned 48 sub-issues into questions and counted how often the top 10 results matched them:

| Method | Top-10 match rate | Right one in top 3 | Speed |
|---|---|---|---|
| Picking at random | 3.9% | | |
| TF-IDF | 36.5% | 75.0% | 22 ms |
| BM25 | 41.7% | 81.2% | 3 ms |
| BM25 with stemming (used in the app) | 44.6% | 79.2% | 4 ms |

Stemming improved the top 10 but slightly hurt the top 3, so I've reported both.

**Answers.** By default, the app builds its answer only from quoted sentences, so it can't make anything up. If you run it on your own machine, you can switch to a local model through Ollama, or to AWS Bedrock. Both get the same instructions: answer only from the retrieved complaints and cite them. Any citation that doesn't match a retrieved complaint is removed.

**Distillation.** The job here is routing: read a complaint and send it to one of 16 teams (product plus issue). I trained two models:

- **The teacher:** a large classifier with 311,314 features. It's accurate but 39 MB.
- **The student:** a small classifier, trained two ways. One version learned only from the CFPB labels. The other learned from the teacher's probabilities (something like "70% fees, 25% payments"), which carry more information than a single label.

![Teacher vs student](images/05_distillation.png)

| Model | Accuracy | Macro F1 | Size | Time per 1,000 complaints |
|---|---|---|---|---|
| Teacher | 62.7% | 0.578 | 38.9 MB | 1.35 s |
| Student, trained on labels only | 60.7% | 0.526 | 2.1 MB | 0.08 s |
| Student, trained on the teacher | 62.7% | 0.573 | 2.1 MB | 0.08 s |

The student that learned from the teacher matched the teacher's accuracy at an eighteenth of its size, and its macro F1 was 4.7 points higher than the labels-only student. Macro F1 gives every team equal weight, so that gain is on the smaller teams. 63% across 16 teams sounds low, but customers choose their own category and often pick a close neighbour, so the labels themselves are noisy.

## Running it

The repo already includes the search index and the trained student model, so the app runs right after cloning:

```bash
git clone https://github.com/khushu-cs/Rag-Knowledge-Distillation-Platform.git
cd Rag-Knowledge-Distillation-Platform
pip install -r requirements.txt
streamlit run app.py
```

To rebuild everything from the raw data:

1. Download these four files from the [CFPB narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/) into `data/raw/`, without unzipping them:
   - `CCDB_Export_12_July_2025_through_August_2025.zip`
   - `CCDB_Export_13_September_2025_through_October_2025.zip`
   - `CCDB_Export_14_November_2025_through_December_2025.zip`
   - `CCDB_Export_15_January_2026_through_February_2026.zip`
2. Run `python run_pipeline.py`. It takes about 10 minutes, mostly training the teacher.
   - Add `--skip-distill` to leave training out.
   - Add `--dense` to also build sentence embeddings.
3. Run `pytest` to run the 18 tests.

To use a real language model for answers:

- **Ollama:** install [Ollama](https://ollama.com) and run `ollama pull llama3.2`.
- **AWS Bedrock:** run `pip install boto3` and set your usual AWS credentials.

Then choose the model in the app's sidebar.

## Notes on the data

- **Source:** the [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) narratives archive, July 2025 to February 2026. It's public US government data.
- **Narratives:** these are customers' own accounts. They're published with consent and with personal details removed, but they aren't verified.
- **Coverage:** complaints aren't a random sample of customers.

Tools: Python, DuckDB, SQL, Parquet, pandas, scikit-learn, NLTK, Streamlit and Plotly. Optional: FAISS, sentence-transformers, Ollama and AWS Bedrock.
