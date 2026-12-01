"""Step 6 - Charts for the README, drawn from the gold tables and reports."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd

from config import GOLD_DIR, IMAGES_DIR, REPORTS_DIR

INK, INK2, MUTED, RULE = "#14233b", "#4b5a6e", "#8a95a8", "#dfe4ea"
BLUE, ORANGE, GREY = "#2f6fdb", "#d9772e", "#b9c2cf"
PRODUCT_COLOR = {"Credit card": BLUE, "Checking or savings account": ORANGE}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
    "axes.edgecolor": RULE, "axes.labelcolor": INK2, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 24,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": RULE,
    "grid.linewidth": 0.8, "figure.dpi": 150, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, color=INK2, fontsize=9.5, va="bottom")


def short_bank(name):
    fixes = {"JPMORGAN CHASE & CO.": "JPMorgan Chase", "CAPITAL ONE FINANCIAL CORPORATION": "Capital One",
             "CITIBANK, N.A.": "Citibank", "BANK OF AMERICA, NATIONAL ASSOCIATION": "Bank of America",
             "WELLS FARGO & COMPANY": "Wells Fargo", "SYNCHRONY FINANCIAL": "Synchrony",
             "Chime Financial Inc": "Chime", "AMERICAN EXPRESS COMPANY": "American Express",
             "NAVY FEDERAL CREDIT UNION": "Navy Federal", "Block, Inc.": "Block (Cash App)",
             "U.S. BANCORP": "U.S. Bank", "DISCOVER BANK": "Discover",
             "Bread Financial Holdings, Inc.": "Bread Financial", "GOLDMAN SACHS BANK USA": "Goldman Sachs",
             "TD BANK US HOLDING COMPANY": "TD Bank", "BARCLAYS BANK DELAWARE": "Barclays"}
    return fixes.get(name, name.title())


def monthly_volume():
    df = pd.read_csv(GOLD_DIR / "monthly_volume.csv", parse_dates=["month"])
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    for product, g in df.groupby("product"):
        ax.plot(g.month, g.complaints, color=PRODUCT_COLOR[product], lw=2.2, marker="o", ms=5)
        last = g.iloc[-1]
        nudge = 7 if last.complaints == df[df.month == last.month].complaints.max() else -7
        ax.annotate(product, (last.month, last.complaints), xytext=(8, nudge),
                    textcoords="offset points", va="center", color=INK, fontsize=9.5)
    ax.set_ylim(0, df.complaints.max() * 1.15)
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    ax.set_xticks(df.month.unique())
    ax.set_xticklabels([d.strftime("%b\n%Y") if d.month in (7, 1) else d.strftime("%b")
                        for d in pd.to_datetime(df.month.unique())])
    ax.set_title("Bank complaints peaked in December and January")
    subtitle(ax, "Complaints per month sent to the CFPB, credit bureaus excluded")
    ax.set_xlim(df.month.min() - pd.Timedelta(days=12), df.month.max() + pd.Timedelta(days=95))
    fig.savefig(IMAGES_DIR / "01_monthly_volume.png")
    plt.close(fig)


def relief_by_bank():
    df = pd.read_csv(GOLD_DIR / "company_scorecard.csv").head(12).copy()
    df["bank"] = df.company.map(short_bank)
    df = df.sort_values("monetary_relief_rate")
    avg = (df.monetary_relief_rate * df.complaints).sum() / df.complaints.sum()
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    colors = [BLUE if r >= avg else GREY for r in df.monetary_relief_rate]
    ax.barh(df.bank, df.monetary_relief_rate, color=colors, height=0.66)
    for y, (r, n) in enumerate(zip(df.monetary_relief_rate, df.complaints)):
        ax.text(r + 0.004, y, f"{r:.0%}", va="center", fontsize=9.5, color=INK)
        ax.text(0.47, y, f"{n:,}", va="center", ha="right", fontsize=8.5, color=MUTED)
    ax.text(0.47, len(df) - 0.35, "complaints", ha="right", fontsize=8.5, color=MUTED)
    ax.axvline(avg, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.text(avg, -0.95, f"average {avg:.0%}", ha="center", fontsize=9, color=INK2)
    ax.set_xlim(0, 0.47)
    ax.set_xticks([0, .1, .2, .3, .4])
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.set_title("How often the bank paid money back varies 4x between banks")
    subtitle(ax, "Share of complaints closed with monetary relief, 12 largest banks, Jul 2025 to Feb 2026")
    fig.savefig(IMAGES_DIR / "02_relief_by_bank.png")
    plt.close(fig)


def issue_trend():
    df = pd.read_csv(GOLD_DIR / "issue_trend.csv").sort_values("pct_change")
    df["label"] = df.issue.str.replace("Problem with a company's investigation into an existing problem",
                                        "Company's investigation of a problem") \
        .str.replace("Problem with a lender or other company charging your account",
                     "Other company charging your account") \
        .str.replace("Advertising and marketing, including promotional offers", "Advertising and promotions") \
        .str.replace("Problem with a purchase shown on your statement", "Purchase on statement (disputes)")
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    colors = [PRODUCT_COLOR[p] for p in df["product"]]
    ax.barh(df.label, df["pct_change"], color=colors, height=0.66)
    for y, (v, a, b) in enumerate(zip(df["pct_change"], df.first_2_months, df.last_2_months)):
        ax.text(max(v, 0) + 0.01, y, f"{v:+.0%}  ({a:,} to {b:,})",
                va="center", ha="left", fontsize=8.8, color=INK)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlim(-0.12, 0.85)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1, decimals=0))
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in PRODUCT_COLOR.values()]
    ax.legend(handles, PRODUCT_COLOR.keys(), loc="lower right", frameon=False, fontsize=9)
    ax.set_title("Card purchase disputes grew 56%")
    subtitle(ax, "Change in complaints, Jul-Aug 2025 vs Jan-Feb 2026 (issues with 100+ complaints)")
    fig.savefig(IMAGES_DIR / "03_issue_trend.png")
    plt.close(fig)


def retrieval_eval():
    df = pd.read_csv(REPORTS_DIR / "retrieval_eval.csv")
    df = pd.concat([pd.DataFrame([{"method": "Random pick", "precision_at_10": df.random_precision.iloc[0]}]), df])
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    colors = [GREY] * (len(df) - 1) + [BLUE]
    ax.barh(df.method, df.precision_at_10, color=colors, height=0.6)
    for y, v in enumerate(df.precision_at_10):
        ax.text(v + 0.006, y, f"{v:.1%}", va="center", fontsize=9.5)
    ax.set_xlim(0, 0.55)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1, decimals=0))
    ax.grid(axis="y", visible=False)
    best = df.iloc[-1]
    ax.set_title(f"Search finds the right kind of complaint {best.precision_at_10 / df.precision_at_10.iloc[0]:.0f}x "
                 "more often than chance")
    subtitle(ax, "Precision@10: share of the top 10 results that match the question's sub-issue (48 questions)")
    ax.invert_yaxis()
    fig.savefig(IMAGES_DIR / "04_retrieval_eval.png")
    plt.close(fig)


def distillation():
    df = pd.read_csv(REPORTS_DIR / "distillation_results.csv")
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3), sharey=True)
    colors = [GREY, "#9fb8e6", BLUE]
    metrics = [("accuracy", "Accuracy", lambda v: f"{v:.1%}", (0, 0.75)),
               ("size_kb", "Model size", lambda v: f"{v / 1024:.1f} MB", None),
               ("ms_per_1000_complaints", "Time per 1,000 complaints", lambda v: f"{v / 1000:.2f} s", None)]
    names = ["Teacher (large)", "Student, hard labels", "Student, distilled"]
    for ax, (col, title, fmt, lim) in zip(axes, metrics):
        ax.barh(names, df[col], color=colors, height=0.6)
        for y, v in enumerate(df[col]):
            ax.text(v * 1.02 if lim is None else v + 0.01, y, fmt(v), va="center", fontsize=9)
        ax.set_title(title, fontsize=10.5, loc="left", pad=6)
        ax.set_xlim(0, (lim[1] if lim else df[col].max() * 1.35))
        ax.set_xticks([])
        ax.tick_params(axis="y", length=0)
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
    axes[0].invert_yaxis()
    t, s = df.iloc[0], df.iloc[2]
    fig.suptitle(f"The distilled student matches the teacher's accuracy at "
                 f"{t.size_kb / s.size_kb:.0f}x smaller and {t.ms_per_1000_complaints / s.ms_per_1000_complaints:.0f}x faster",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK, y=1.04)
    fig.text(0.01, 0.95, "Routing 10,406 held-out complaints to one of 16 product + issue teams",
             fontsize=9.5, color=INK2)
    fig.savefig(IMAGES_DIR / "05_distillation.png")
    plt.close(fig)


def main():
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    for f in (monthly_volume, relief_by_bank, issue_trend, retrieval_eval, distillation):
        f()
        print(f"chart   {f.__name__}")


if __name__ == "__main__":
    main()
