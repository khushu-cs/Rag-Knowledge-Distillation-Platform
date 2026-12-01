"""Bank Complaint Intelligence - Streamlit app.

Run:  streamlit run app.py
The search index in data/index/ ships with the repo, so this runs straight
after cloning; run_pipeline.py rebuilds it from the raw CFPB files.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from config import GOLD_DIR, INDEX_DIR, MODEL_DIR, REPORTS_DIR  # noqa: E402
from rag.answer import answer  # noqa: E402
from rag.retriever import Filters, Retriever  # noqa: E402

BLUE, ORANGE, GREY, INK2 = "#2f6fdb", "#d9772e", "#b9c2cf", "#4b5a6e"
PRODUCT_COLOR = {"Credit card": BLUE, "Checking or savings account": ORANGE}
CFPB_URL = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/detail/{}"
EXAMPLES = [
    "Why are customers charged interest after paying their balance in full?",
    "What do customers say when a bank freezes their account?",
    "Why were fraud disputes on debit cards denied?",
    "Problems with credit card rewards or sign-up bonuses not paid",
]

st.set_page_config(page_title="Bank Complaint Intelligence", layout="wide")


@st.cache_resource(show_spinner="Loading the search index...")
def load_retriever():
    return Retriever(INDEX_DIR)


@st.cache_resource
def load_student():
    path = MODEL_DIR / "student.joblib"
    return joblib.load(path) if path.exists() else None


@st.cache_data
def gold(name):
    return pd.read_csv(GOLD_DIR / f"{name}.csv")


@st.cache_data
def report(name):
    return pd.read_csv(REPORTS_DIR / name)


retriever = load_retriever()
chunks = retriever.chunks

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Filters")
    products = st.multiselect("Product", sorted(chunks["product"].unique()))
    top_companies = chunks["company"].value_counts().head(40).index.tolist()
    companies = st.multiselect("Company", sorted(top_companies))
    dmin, dmax = chunks["date_received"].min().date(), chunks["date_received"].max().date()
    dates = st.date_input("Date received", (dmin, dmax), min_value=dmin, max_value=dmax)
    st.divider()
    st.header("Answer writer")
    llm = st.radio(
        "Who writes the answer?",
        ["extractive", "ollama", "bedrock"],
        format_func={"extractive": "Quotes only (free, offline)",
                     "ollama": "Local model via Ollama",
                     "bedrock": "AWS Bedrock (your keys)"}.get,
        help="Quotes only never invents text. Ollama and Bedrock write a summary "
             "from the same retrieved complaints and must cite them.")
    st.divider()
    st.caption(f"Searching {chunks['complaint_id'].nunique():,} complaint narratives.")
    st.caption("Source: CFPB Consumer Complaint Database, Jul 2025 to Feb 2026. "
               "Narratives are consumers' own accounts and are not verified.")

filters = Filters(products=products, companies=companies,
                  date_from=str(dates[0]) if len(dates) == 2 else None,
                  date_to=str(dates[1]) if len(dates) == 2 else None)

st.title("Bank Complaint Intelligence")
st.caption("Eight months of credit card and bank account complaints sent to the CFPB (105,397 about banks "
           "and card issuers), turned into a searchable knowledge base with cited answers, a bank scorecard, "
           "and a small model that routes new complaints.")

tab_ask, tab_portfolio, tab_route, tab_build = st.tabs(
    ["Ask the complaints", "Portfolio view", "Route a complaint", "How it's built"])

# ---------------------------------------------------------------- ask
with tab_ask:
    if "question" not in st.session_state:
        st.session_state.question = EXAMPLES[0]
    cols = st.columns(len(EXAMPLES))
    for c, ex in zip(cols, EXAMPLES):
        if c.button(ex, use_container_width=True):
            st.session_state.question = ex
    question = st.text_input("Your question", key="question")
    k = st.slider("Complaints to read", 3, 15, 8)

    if question.strip():
        t0 = time.perf_counter()
        hits = retriever.search(question, k=k, filters=filters)
        search_ms = (time.perf_counter() - t0) * 1000
        try:
            with st.spinner("Writing the answer..."):
                result = answer(question, hits, llm=llm)
        except Exception as e:  # LLM not running or no credentials: fall back, say why
            st.warning(f"{llm} isn't available here ({type(e).__name__}). Showing quotes instead.")
            result = answer(question, hits, llm="extractive")

        st.subheader("Answer")
        st.markdown(result.text.replace("\n", "  \n"))
        st.caption(f"{retriever.mode} search, {search_ms:.0f} ms. Writer: {result.method}. "
                   "Numbers in [brackets] are CFPB complaint IDs.")

        st.subheader(f"The {len(hits)} complaints it read")
        for h in hits.itertuples():
            cited = " (cited)" if h.complaint_id in result.cited_ids else ""
            with st.expander(f"{h.complaint_id}{cited}  |  {h.company}  |  {h.issue}  |  "
                             f"{h.date_received:%b %Y}"):
                st.write(h.text)
                st.caption(f"{h.product} / {h.sub_issue or 'no sub-issue'} | outcome: "
                           f"{h.company_response} | [open on CFPB]({CFPB_URL.format(h.complaint_id)})")

# ---------------------------------------------------------------- portfolio
with tab_portfolio:
    monthly = gold("monthly_volume")
    score = gold("company_scorecard")
    total = monthly.complaints.sum()
    relief = (monthly.monetary_relief_rate * monthly.complaints).sum() / total
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Bank complaints", f"{total:,}", help="Credit bureaus excluded")
    k2.metric("Closed with money back", f"{relief:.1%}")
    k3.metric("Answered on time", f"{(score.timely_rate * score.complaints).sum() / score.complaints.sum():.1%}",
              help="Large banks only")
    k4.metric("Banks with 500+ complaints", len(score))

    fig = px.line(monthly, x="month", y="complaints", color="product", markers=True,
                  color_discrete_map=PRODUCT_COLOR, labels={"complaints": "", "month": ""},
                  title="Complaints per month")
    fig.update_layout(legend_title_text="", height=360, margin=dict(t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Bank scorecard")
    st.caption("Counts are not adjusted for size: banks with more customers get more complaints. "
               "A higher money-back rate can mean a bank fixes problems more often, not that it has more of them.")
    show = score.rename(columns={
        "company": "Company", "complaints": "Complaints", "credit_card_share": "Credit card share",
        "monetary_relief_rate": "Money back", "explanation_only_rate": "Explanation only",
        "timely_rate": "On time", "narrative_share": "Wrote a story", "top_issue": "Top issue",
        "top_issue_share": "Top issue share"})
    pct = ["Credit card share", "Money back", "Explanation only", "On time", "Wrote a story", "Top issue share"]
    st.dataframe(show.style.format({c: "{:.1%}" for c in pct} | {"Complaints": "{:,}"}),
                 use_container_width=True, hide_index=True, height=420)

    trend = gold("issue_trend").sort_values("pct_change")
    fig = px.bar(trend, x="pct_change", y="issue", color="product", orientation="h",
                 color_discrete_map=PRODUCT_COLOR, labels={"pct_change": "", "issue": ""},
                 title="Change by issue: Jul-Aug 2025 vs Jan-Feb 2026",
                 hover_data=["first_2_months", "last_2_months"])
    fig.update_layout(xaxis_tickformat=".0%", height=520, legend_title_text="", margin=dict(t=50))
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- route
with tab_route:
    st.write("Paste a complaint. The small distilled model predicts which product and issue team "
             "should handle it, the job a bank's complaint triage desk does by hand.")
    student = load_student()
    default = chunks.iloc[len(chunks) // 3]["text"]
    text = st.text_area("Complaint text", default, height=180)
    if student is None:
        st.warning("models/student.joblib not found. Run `python run_pipeline.py` first.")
    elif text.strip():
        t0 = time.perf_counter()
        proba = student.predict_proba([text])[0]
        ms = (time.perf_counter() - t0) * 1000
        top = pd.DataFrame({"team": student.classes_, "probability": proba}).nlargest(3, "probability")
        fig = px.bar(top.iloc[::-1], x="probability", y="team", orientation="h", text_auto=".0%",
                     color_discrete_sequence=[BLUE], labels={"probability": "", "team": ""})
        fig.update_layout(xaxis_tickformat=".0%", height=230, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Predicted in {ms:.1f} ms by a {(MODEL_DIR / 'student.joblib').stat().st_size / 1e6:.1f} MB model.")

# ---------------------------------------------------------------- build
with tab_build:
    st.subheader("Pipeline")
    manifest_path = REPORTS_DIR / "bronze_manifest.json"
    if manifest_path.exists():
        manifest = pd.DataFrame(json.loads(manifest_path.read_text()))
        st.write(f"**Bronze:** {manifest.rows.sum():,} rows from {len(manifest)} CFPB files "
                 f"({manifest.csv_mb.sum():,.0f} MB of CSV stored as {manifest.parquet_mb.sum():,.0f} MB Parquet). "
                 "**Silver:** 117,179 bank complaints, typed and cleaned. **Gold:** 8 SQL tables.")
        st.dataframe(manifest[["zip", "rows", "csv_mb", "parquet_mb", "seconds"]],
                     hide_index=True, use_container_width=True)
    st.subheader("Data quality checks")
    st.dataframe(report("data_quality.csv"), hide_index=True, use_container_width=True)
    st.subheader("Search quality")
    st.dataframe(report("retrieval_eval.csv"), hide_index=True, use_container_width=True)
    st.subheader("Teacher vs student")
    st.dataframe(report("distillation_results.csv"), hide_index=True, use_container_width=True)
