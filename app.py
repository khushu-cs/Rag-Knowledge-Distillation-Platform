"""Bank Complaint Intelligence - Streamlit app.

Run:  streamlit run app.py
Everything the app needs (search index, gold tables, student model) ships with
the repo; run_pipeline.py rebuilds it all from the raw CFPB files.
"""
import html
import json
import random
import re
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from config import GOLD_DIR, INDEX_DIR, MODEL_DIR, REPORTS_DIR  # noqa: E402
from explain import predict_with_scores, top_drivers, word_contributions  # noqa: E402
from names import BANK_NAMES, bank, issue, team  # noqa: E402
from rag.answer import answer  # noqa: E402
from rag.index import analyze  # noqa: E402
from rag.retriever import Filters, Retriever  # noqa: E402

INK, INK2, MUTED, RULE, PAPER = "#15233a", "#4b5a6e", "#8a95a8", "#dfe4ea", "#f5f7fa"
BLUE, ORANGE, GREEN, RED = "#2f6fdb", "#d9772e", "#2e8b6e", "#b8372b"
PRODUCT_COLOR = {"Credit card": BLUE, "Checking or savings account": ORANGE}
CFPB_URL = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/detail/{}"
STARTERS = [
    "Why are customers charged interest after paying in full?",
    "What happens when a bank freezes an account?",
    "Why were debit card fraud disputes denied?",
    "Sign-up bonus or rewards never paid",
    "Zelle payment sent to a scammer",
]

st.set_page_config(page_title="Bank Complaint Intelligence", page_icon="🏦", layout="wide")

# ------------------------------------------------------------------ style
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');
.stApp, .stApp p, .stApp label, .stApp input, .stApp textarea, .stApp button p {{ font-family: 'IBM Plex Sans', sans-serif; }}
.block-container {{ padding-top: 2.2rem; max-width: 1180px; }}
h1, h2, h3 {{ font-family: 'Source Serif 4', serif !important; color: {INK}; letter-spacing: -0.01em; }}
.hero {{ padding: 6px 0 18px; border-bottom: 1px solid {RULE}; margin-bottom: 8px; }}
.hero h1 {{ font-size: 2.6rem; line-height: 1.12; margin: 0 0 10px; font-weight: 600; }}
.hero p {{ color: {INK2}; font-size: 1.02rem; max-width: 760px; margin: 0; }}
.chips {{ display: flex; gap: 10px; flex-wrap: wrap; margin-top: 16px; }}
.chip {{ background: {PAPER}; border: 1px solid {RULE}; border-radius: 8px; padding: 9px 14px; }}
.chip b {{ font-size: 1.15rem; color: {INK}; display: block; font-variant-numeric: tabular-nums; }}
.chip span {{ font-size: .8rem; color: {INK2}; }}
.case {{ background: #fff; border: 1px solid {RULE}; border-left: 4px solid {BLUE}; border-radius: 8px;
         padding: 14px 18px 12px; margin: 10px 0; }}
.case.checking {{ border-left-color: {ORANGE}; }}
.case .meta {{ font-size: .8rem; color: {INK2}; display: flex; gap: 12px; flex-wrap: wrap; align-items: center; }}
.case .meta a {{ color: {INK2}; }}
.case blockquote {{ font-family: 'Source Serif 4', serif; font-size: 1.02rem; line-height: 1.55; color: {INK} !important; opacity: 1;
                    margin: 8px 0 6px; padding: 0; border: none; }}
.case mark {{ background: #fde9b8; padding: 0 2px; border-radius: 2px; }}
.badge {{ font-size: .72rem; font-weight: 600; padding: 2px 8px; border-radius: 10px; }}
.badge.money {{ background: #e3f3ec; color: {GREEN}; }}
.badge.expl {{ background: #eef1f5; color: {INK2}; }}
.meter {{ display: inline-block; width: 70px; height: 6px; background: #eef1f5; border-radius: 3px; vertical-align: middle; }}
.meter i {{ display: block; height: 6px; background: {BLUE}; border-radius: 3px; }}
.answer {{ background: {PAPER}; border-radius: 10px; padding: 16px 20px; border: 1px solid {RULE}; }}
.answer .lead {{ font-size: .95rem; color: {INK2}; margin-bottom: 8px; }}
.answer li {{ font-family: 'Source Serif 4', serif; font-size: 1.02rem; margin-bottom: 6px; }}
.answer .cite {{ font-family: 'IBM Plex Sans', sans-serif; font-size: .78rem; color: {BLUE}; }}
.score {{ display: flex; gap: 12px; margin: 6px 0 14px; }}
.score div {{ flex: 1; background: {PAPER}; border: 1px solid {RULE}; border-radius: 8px; padding: 10px 14px; }}
.score b {{ font-size: 1.5rem; display: block; font-variant-numeric: tabular-nums; }}
.score span {{ font-size: .8rem; color: {INK2}; }}
.verdict {{ font-family: 'Source Serif 4', serif; font-size: 1.3rem; margin: 8px 0; }}
.why mark.pos {{ background: rgba(47,111,219,var(--a)); color: inherit; border-radius: 2px; padding: 0 1px; }}
.why mark.neg {{ background: rgba(184,55,43,var(--a)); color: inherit; border-radius: 2px; padding: 0 1px; }}
.card-head {{ font-family: 'Source Serif 4', serif; font-size: 1.45rem; color: {INK}; line-height: 1.3; margin: 6px 0 14px; }}
.small {{ font-size: .82rem; color: {INK2}; }}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
@st.cache_resource(show_spinner="Opening 53,557 complaint files...")
def load_retriever():
    return Retriever(INDEX_DIR)


@st.cache_resource
def load_student():
    return joblib.load(MODEL_DIR / "student.joblib")


@st.cache_data
def gold(name):
    return pd.read_csv(GOLD_DIR / f"{name}.csv")


@st.cache_data
def report(name):
    return pd.read_csv(REPORTS_DIR / name)


retriever = load_retriever()
student = load_student()
chunks = retriever.chunks
monthly, scorecard = gold("monthly_volume"), gold("company_scorecard")
total_bank = int(monthly.complaints.sum())
relief_all = (monthly.monetary_relief_rate * monthly.complaints).sum() / total_bank


# ------------------------------------------------------------------ helpers
DATE_MASK = re.compile(r"\[redacted\]/\[redacted\]/(?:year>|\[redacted\]|\d{2,4})|\{?\[date\]\}?")


def tidy(text):
    """CFPB masks some dates as XX/XX/year>; show every masked date the same way."""
    return DATE_MASK.sub("[date]", text)


def highlight(text, terms):
    """Escape the complaint text, then mark words whose stem is in the question."""
    text = tidy(text)
    out = []
    for piece in re.findall(r"[A-Za-z][A-Za-z0-9']*|[^A-Za-z]+", text):
        safe = html.escape(piece)
        stems = analyze(piece) if piece[0].isalpha() else []
        out.append(f"<mark>{safe}</mark>" if stems and stems[0] in terms else safe)
    return "".join(out)


def case_card(h, terms=(), max_chars=700, rel=None):
    text = h.text if len(h.text) <= max_chars else h.text[:max_chars].rsplit(" ", 1)[0] + "..."
    money = bool(h.monetary_relief)
    badge = ('<span class="badge money">Money back</span>' if money
             else f'<span class="badge expl">{html.escape(str(h.company_response).replace("Closed with ", "").capitalize())}</span>')
    meter = (f'<span title="relevance" class="meter"><i style="width:{rel:.0%}"></i></span>'
             if rel is not None else "")
    cls = "case checking" if h.product != "Credit card" else "case"
    st.markdown(f"""
<div class="{cls}">
  <div class="meta">{meter}<b>{html.escape(bank(h.company))}</b><span>{html.escape(issue(h.issue))}</span>
  <span>{h.date_received:%b %Y}</span>{badge}
  <a href="{CFPB_URL.format(h.complaint_id)}" target="_blank">#{h.complaint_id}</a></div>
  <blockquote>{highlight(text, set(terms))}</blockquote>
</div>""", unsafe_allow_html=True)


def render_answer(result, hits):
    text = result.text
    for raw, short in BANK_NAMES.items():
        text = text.replace(raw, short)
    lines = text.split("\n")
    lead = html.escape(lines[0])
    if result.method == "extractive":
        quotes = [l[2:] for l in lines if l.startswith("- ")]
        items = []
        for q in quotes:
            m = re.match(r'"(.*)" \[(\d+)\]$', q)
            if m:
                items.append(f'<li>"{html.escape(tidy(m.group(1)))}" <span class="cite">#{m.group(2)}</span></li>')
        body = f"<ul>{''.join(items)}</ul>"
    else:
        body = "<p>" + html.escape("\n".join(lines[:-2])).replace("\n", "<br>") + "</p>"
        lead = html.escape(lines[-1])
    st.markdown(f'<div class="answer"><div class="lead">{lead}</div>{body}</div>', unsafe_allow_html=True)


def plot_style(fig, h=320):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
                      paper_bgcolor="white", font=dict(family="IBM Plex Sans", color=INK2, size=12),
                      legend_title_text="", hoverlabel=dict(font_family="IBM Plex Sans"))
    fig.update_xaxes(gridcolor=RULE, zeroline=False)
    fig.update_yaxes(gridcolor=RULE, zeroline=False)
    return fig


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### Answer writer")
    llm = st.radio("Who writes the answer?", ["extractive", "ollama", "bedrock"],
                   format_func={"extractive": "Quotes only (free, never invents)",
                                "ollama": "Local model (Ollama)",
                                "bedrock": "AWS Bedrock (your keys)"}.get,
                   label_visibility="collapsed")
    st.caption("Ollama and Bedrock work when you run the app on your own machine. "
               "The online demo uses quotes only.")
    st.divider()
    st.markdown("### About")
    st.markdown(
        "Built by **Khushi Patel** on the public CFPB Consumer Complaint Database "
        "(Jul 2025 to Feb 2026).  \n[Code on GitHub](https://github.com/khushu-cs/Rag-Knowledge-Distillation-Platform)")
    st.caption("Narratives are consumers' own accounts and are not verified by the CFPB.")

# ------------------------------------------------------------------ hero
peak = monthly.groupby("month").complaints.sum().idxmax()
st.markdown(f"""
<div class="hero">
  <h1>What 105,397 bank customers told the regulator</h1>
  <p>Every complaint filed with the CFPB about a credit card or bank account over eight months, cleaned
  into a data pipeline and made searchable. Ask it a question, grade a bank, or try to beat the AI
  at sorting complaints.</p>
  <div class="chips">
    <div class="chip"><b>4,039,912</b><span>raw rows processed</span></div>
    <div class="chip"><b>53,557</b><span>customer stories searchable</span></div>
    <div class="chip"><b>{relief_all:.1%}</b><span>got money back</span></div>
    <div class="chip"><b>{pd.Timestamp(peak):%B %Y}</b><span>busiest month</span></div>
    <div class="chip"><b>18x</b><span>smaller AI, same accuracy</span></div>
  </div>
</div>""", unsafe_allow_html=True)

tab_ask, tab_bank, tab_game, tab_map, tab_hood = st.tabs(
    ["Ask the complaints", "Bank report card", "Beat the AI", "Explore the map", "Under the hood"])

# ================================================================== ASK
with tab_ask:
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("ask_filters", {})

    st.write("Ask anything in plain English. The answer quotes real customers, and every quote "
             "links to the complaint on the CFPB site.")
    starter = st.pills("Try one", STARTERS, label_visibility="collapsed", key="starter")
    with st.expander("Narrow the search", expanded=bool(st.session_state.ask_filters)):
        f = st.session_state.ask_filters
        c1, c2, c3 = st.columns(3)
        products = c1.multiselect("Product", sorted(chunks["product"].unique()), default=f.get("products", []))
        top_cos = chunks["company"].value_counts().head(40).index.tolist()
        companies = c2.multiselect("Bank", top_cos, default=[c for c in f.get("companies", []) if c in top_cos],
                                   format_func=bank)
        money_only = c3.toggle("Only cases where money was paid back", value=f.get("money_only", False))
        k = c3.slider("Complaints to read", 3, 15, 8)

    question = st.chat_input("Ask about fees, fraud, frozen accounts, rewards...")
    if starter and starter != st.session_state.get("last_starter"):
        st.session_state.last_starter = starter
        question = starter

    if question:
        t0 = time.perf_counter()
        hits = retriever.search(question, k=40 if money_only else k,
                                filters=Filters(products=products, companies=companies))
        if money_only:
            hits = hits[hits.monetary_relief].head(k)
        ms = (time.perf_counter() - t0) * 1000
        try:
            result = answer(question, hits, llm=llm)
        except Exception as e:  # no Ollama running / no AWS keys: fall back and say so
            st.toast(f"{llm} isn't reachable here ({type(e).__name__}); showing quotes instead.")
            result = answer(question, hits, llm="extractive")
        st.session_state.history.insert(0, {"q": question, "hits": hits, "result": result, "ms": ms})
        st.session_state.history = st.session_state.history[:5]

    for i, turn in enumerate(st.session_state.history):
        with st.chat_message("user"):
            st.write(turn["q"])
        with st.chat_message("assistant", avatar="🏦"):
            hits, result = turn["hits"], turn["result"]
            if hits.empty:
                st.write("No complaints matched. Try fewer filters or other words.")
                continue
            render_answer(result, hits)
            st.caption(f"Searched {len(chunks):,} passages in {turn['ms']:.0f} ms. Writer: {result.method}.")
            if i == 0:
                top_co = hits.company.value_counts().index[0]
                b1, b2, _ = st.columns([1, 1, 2])
                if b1.button(f"Only {bank(top_co)}", key=f"co{i}"):
                    st.session_state.ask_filters = {"companies": [top_co]}
                    st.rerun()
                if b2.button("Only money-back cases", key=f"mb{i}"):
                    st.session_state.ask_filters = {"money_only": True}
                    st.rerun()
            with st.expander(f"Read the {len(hits)} complaints behind this answer", expanded=(i == 0)):
                terms = analyze(turn["q"])
                top = hits.keyword_score.max() or 1
                for h in hits.itertuples():
                    case_card(h, terms, rel=min(1, h.keyword_score / top))
        if i == 0 and len(st.session_state.history) > 1:
            st.markdown('<p class="small">Earlier questions</p>', unsafe_allow_html=True)

    if not st.session_state.history:
        st.info("Pick a starter question above or type your own in the box at the bottom.")

# ================================================================== BANK REPORT CARD
with tab_bank:
    banks = scorecard.company.tolist()
    choice = st.selectbox("Pick a bank", banks, format_func=bank,
                          index=banks.index("JPMORGAN CHASE & CO."))
    row = scorecard.set_index("company").loc[choice]
    ranked = scorecard.sort_values("monetary_relief_rate", ascending=False).reset_index(drop=True)
    rank = int(ranked.index[ranked.company == choice][0]) + 1
    peer_relief = scorecard.monetary_relief_rate.median()
    direction = "more" if row.monetary_relief_rate > peer_relief else "less"

    st.markdown(
        f'<div class="card-head">{html.escape(bank(choice))} closed <b>{row.monetary_relief_rate:.1%}</b> of its '
        f'{int(row.complaints):,} complaints with money back, {direction} often than the typical large bank '
        f'({peer_relief:.1%}). That ranks <b>#{rank} of {len(scorecard)}</b>.</div>', unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Complaints", f"{int(row.complaints):,}", help="Jul 2025 to Feb 2026. Not adjusted for bank size.")
    m2.metric("Money back", f"{row.monetary_relief_rate:.1%}", f"{(row.monetary_relief_rate - peer_relief) * 100:+.1f} pts vs median")
    m3.metric("Answered on time", f"{row.timely_rate:.1%}")
    m4.metric("Credit card share", f"{row.credit_card_share:.0%}")

    c1, c2 = st.columns([1, 1.25])
    with c1:
        cm = gold("company_monthly")
        cm = cm[cm.company == choice]
        fig = go.Figure(go.Scatter(x=cm.month, y=cm.complaints, mode="lines+markers",
                                   line=dict(color=BLUE, width=2.5), marker=dict(size=7),
                                   hovertemplate="%{x|%b %Y}: %{y:,} complaints<extra></extra>"))
        fig.update_layout(title="Complaints per month")
        st.plotly_chart(plot_style(fig, 300), use_container_width=True)
    with c2:
        mix = gold("company_issue_all")
        mine = mix[mix.company == choice].head(6).copy()
        avg = mix.groupby("product_issue").complaints.sum() / mix.complaints.sum()
        mine["average"] = mine.product_issue.map(avg)
        mine["label"] = mine.product_issue.map(team)
        mine = mine.iloc[::-1]
        fig = go.Figure()
        fig.add_bar(y=mine.label, x=mine.share, orientation="h", marker_color=BLUE, name=bank(choice),
                    hovertemplate="%{y}: %{x:.1%}<extra></extra>")
        fig.add_scatter(y=mine.label, x=mine.average, mode="markers", name="All large banks",
                        marker=dict(symbol="line-ns", size=18, line=dict(width=3, color=INK)),
                        hovertemplate="All large banks: %{x:.1%}<extra></extra>")
        fig.update_layout(title="What its customers complain about", xaxis_tickformat=".0%",
                          legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(plot_style(fig, 300), use_container_width=True)

    st.markdown("#### In customers' words")
    top_issue = mix[mix.company == choice].iloc[0].product_issue.split(": ", 1)[1]
    voices = retriever.search(top_issue, k=3, filters=Filters(companies=[choice], issues=[top_issue]))
    for h in voices.itertuples():
        case_card(h, analyze(top_issue), max_chars=450)
    st.caption("Complaint counts are not adjusted for size: larger banks have more customers. "
               "A higher money-back rate can mean a bank fixes problems more often.")

# ================================================================== BEAT THE AI
with tab_game:
    game = gold("triage_game")
    mode = st.segmented_control("Mode", ["Play: beat the AI", "Test your own complaint"],
                                default="Play: beat the AI", label_visibility="collapsed")

    if mode == "Test your own complaint":
        st.write("Write or paste a complaint. The 2 MB student model routes it as you watch, and colours "
                 "the words that drove its decision.")
        text = st.text_area("Complaint", "I paid my full statement balance on time but the bank still "
                            "charged me interest and a $40 late fee. When I called, they refused to refund it.",
                            height=120, label_visibility="collapsed")
        if text.strip():
            t0 = time.perf_counter()
            preds = predict_with_scores(student, text)
            ms = (time.perf_counter() - t0) * 1000
            best = preds[0][0]
            st.markdown(f'<div class="verdict">Route to <b>{html.escape(team(best))}</b> '
                        f'<span class="small">({preds[0][1]:.0%} sure, decided in {ms:.1f} ms)</span></div>',
                        unsafe_allow_html=True)
            contribs = word_contributions(student, text, best)
            peak = max([abs(c) for _, c in contribs] + [1e-9])
            spans = []
            for w, c in contribs:
                a = 0.18 + 0.6 * abs(c) / peak
                if abs(c) / peak < 0.08:
                    spans.append(html.escape(w))
                else:
                    spans.append(f'<mark class="{"pos" if c > 0 else "neg"}" style="--a:{a:.2f}">{html.escape(w)}</mark>')
            st.markdown(f'<div class="case why"><blockquote>{"".join(spans)}</blockquote>'
                        '<div class="meta">Blue words pushed toward this team, red words pushed away.</div></div>',
                        unsafe_allow_html=True)
            other = pd.DataFrame(preds, columns=["team", "p"])
            other["team"] = other.team.map(team)
            fig = px.bar(other.iloc[::-1], x="p", y="team", orientation="h", text_auto=".0%",
                         color_discrete_sequence=[BLUE])
            fig.update_layout(xaxis_tickformat=".0%", xaxis_title="", yaxis_title="")
            st.plotly_chart(plot_style(fig, 200), use_container_width=True)
    else:
        s = st.session_state
        s.setdefault("g_order", random.Random().sample(range(len(game)), len(game)))
        s.setdefault("g_pos", 0)
        s.setdefault("g_score", {"you": 0, "student": 0, "teacher": 0, "played": 0})
        s.setdefault("g_answered", None)
        item = game.iloc[s.g_order[s.g_pos % len(game)]]
        sc = s.g_score
        n = max(sc["played"], 1)
        st.markdown(f"""<div class="score">
          <div><b>{sc['you']}/{sc['played']}</b><span>You</span></div>
          <div><b>{sc['student']}/{sc['played']}</b><span>Small student AI (2 MB, live)</span></div>
          <div><b>{sc['teacher']}/{sc['played']}</b><span>Big teacher AI (39 MB)</span></div>
        </div>""", unsafe_allow_html=True)
        st.write("A bank's complaint desk must send each complaint to the right team. Read it, pick a team, "
                 "then see how the two AI models did. These complaints were never shown to either model "
                 "during training.")

        st.markdown(f'<div class="case"><blockquote>{html.escape(tidy(item.narrative))}</blockquote>'
                    f'<div class="meta">Complaint #{item.complaint_id}</div></div>', unsafe_allow_html=True)

        preds = predict_with_scores(student, item.narrative, k=3)
        rng = random.Random(int(item.complaint_id))
        options = {item.label, *[p for p, _ in preds]}
        pool = [l for l in game.label.unique() if l not in options]
        while len(options) < 4:
            options.add(rng.choice(pool))
        options = sorted(options, key=lambda o: rng.random())

        if s.g_answered is None:
            pick = st.radio("Which team should handle it?", options, format_func=team, index=None)
            if st.button("Lock in my answer", type="primary", disabled=pick is None):
                sc["played"] += 1
                sc["you"] += pick == item.label
                sc["student"] += preds[0][0] == item.label
                sc["teacher"] += item.teacher_prediction == item.label
                s.g_answered = pick
                st.rerun()
        else:
            right = s.g_answered == item.label
            st.markdown(f'<div class="verdict">{"Correct." if right else "Not quite."} '
                        f'It went to <b>{html.escape(team(item.label))}</b>.</div>', unsafe_allow_html=True)
            r1, r2, r3 = st.columns(3)
            r1.markdown(f"**You:** {team(s.g_answered)} {'(right)' if right else '(wrong)'}")
            r2.markdown(f"**Student:** {team(preds[0][0])} ({preds[0][1]:.0%}) "
                        f"{'(right)' if preds[0][0] == item.label else '(wrong)'}")
            r3.markdown(f"**Teacher:** {team(item.teacher_prediction)} "
                        f"{'(right)' if item.teacher_prediction == item.label else '(wrong)'}")
            drivers = top_drivers(word_contributions(student, item.narrative, preds[0][0]))
            if drivers:
                st.caption("Words that drove the student's choice: " + ", ".join(w for w, _ in drivers))
            if st.button("Next complaint", type="primary"):
                s.g_pos += 1
                s.g_answered = None
                st.rerun()
        st.caption("Customers choose their own complaint category, so even humans disagree with the label "
                   "fairly often. On 10,406 test complaints both AIs scored 62.7%.")

# ================================================================== MAP
with tab_map:
    states = gold("state_summary")
    states = states[states.state.str.len() == 2]
    metric = st.segmented_control("Colour the map by", ["Complaints", "Money-back rate"],
                                  default="Complaints")
    col = "complaints" if metric == "Complaints" else "monetary_relief_rate"
    fig = px.choropleth(states, locations="state", locationmode="USA-states", scope="usa", color=col,
                        color_continuous_scale=["#eef3fc", "#9fbaf0", BLUE, "#16346e"],
                        hover_name="state",
                        hover_data={"complaints": ":,", "monetary_relief_rate": ":.1%", "state": False})
    fig.update_layout(coloraxis_colorbar=dict(title="", tickformat=".0%" if col != "complaints" else ","),
                      geo=dict(bgcolor="white", lakecolor="white"))
    st.plotly_chart(plot_style(fig, 430), use_container_width=True)
    st.caption("Raw counts follow population: big states file more complaints.")

    pick_state = st.selectbox("Zoom into a state", states.state.tolist(), index=0)
    srow = states.set_index("state").loc[pick_state]
    st.markdown(f'<div class="card-head">{pick_state}: {int(srow.complaints):,} complaints, '
                f'{srow.monetary_relief_rate:.0%} got money back</div>', unsafe_allow_html=True)
    in_state = chunks[chunks.state == pick_state].drop_duplicates("complaint_id")
    s1, s2 = st.columns([1, 1])
    with s1:
        tops = (in_state.assign(t=(in_state["product"] + ": " + in_state.issue).map(team))
                .t.value_counts().head(6).iloc[::-1])
        fig = px.bar(x=tops.values, y=tops.index, orientation="h", color_discrete_sequence=[BLUE],
                     labels={"x": "", "y": ""}, title="Top issues (complaints with a story)")
        st.plotly_chart(plot_style(fig, 300), use_container_width=True)
    with s2:
        tb = in_state.company.value_counts().head(6).iloc[::-1]
        fig = px.bar(x=tb.values, y=[bank(c) for c in tb.index], orientation="h",
                     color_discrete_sequence=[ORANGE], labels={"x": "", "y": ""}, title="Most-named companies")
        st.plotly_chart(plot_style(fig, 300), use_container_width=True)

    tree = gold("issue_summary").copy()
    tree["issue_short"] = tree.issue.map(issue)
    fig = px.treemap(tree, path=["product", "issue_short"], values="complaints", color="monetary_relief_rate",
                     color_continuous_scale=["#eef3fc", "#9fbaf0", BLUE, "#16346e"],
                     hover_data={"monetary_relief_rate": ":.1%"},
                     title="Every issue, sized by complaints and coloured by money-back rate (click to zoom)")
    fig.update_layout(coloraxis_colorbar=dict(title="", tickformat=".0%"))
    fig.update_traces(marker=dict(cornerradius=4), root_color="white")
    st.plotly_chart(plot_style(fig, 460), use_container_width=True)

# ================================================================== UNDER THE HOOD
with tab_hood:
    st.markdown("#### The pipeline")
    st.graphviz_chart("""
digraph {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#f5f7fa", color="#dfe4ea", fontname="Helvetica", fontsize=11, fontcolor="#15233a"];
  edge [color="#8a95a8"];
  raw [label="4 CFPB zip files\\n1.9 GB CSV, 4.0M rows"];
  bronze [label="Bronze\\nParquet + lineage"];
  silver [label="Silver\\n117,179 bank complaints\\n15 quality checks"];
  gold [label="Gold\\n11 SQL tables"];
  index [label="Search index\\nBM25, 94,956 passages"];
  teacher [label="Teacher model\\n311k features"];
  student [label="Student model\\n2 MB"];
  app [label="This app", fillcolor="#2f6fdb", fontcolor="white", color="#2f6fdb"];
  raw -> bronze -> silver -> gold -> app;
  silver -> index -> app;
  silver -> teacher;
  teacher -> student [label=" soft labels", fontsize=9, fontcolor="#4b5a6e"];
  student -> app;
}""")
    manifest = pd.DataFrame(json.loads((REPORTS_DIR / "bronze_manifest.json").read_text()))
    st.markdown(f"**{manifest.rows.sum():,} rows** from {len(manifest)} files: "
                f"{manifest.csv_mb.sum():,.0f} MB of CSV stored as {manifest.parquet_mb.sum():,.0f} MB of Parquet.")
    h1, h2 = st.columns(2)
    with h1:
        st.markdown("#### Search quality")
        st.image(str(ROOT / "images" / "04_retrieval_eval.png"))
    with h2:
        st.markdown("#### Teacher vs student")
        st.image(str(ROOT / "images" / "05_distillation.png"))
    st.markdown("#### Data quality checks")
    dq = report("data_quality.csv")
    st.dataframe(dq[["check", "rows_affected", "status", "action"]], hide_index=True, use_container_width=True)
