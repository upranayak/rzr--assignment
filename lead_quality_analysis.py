"""
Lead quality case study - all charts and tables.

Calculations use numpy; every chart and table is drawn with matplotlib.
pandas (with xlrd) is used only to open the .xls file.

    pip install numpy matplotlib pandas xlrd
    python lead_quality_analysis.py

Images are written to output/charts, the printed numbers to output/results.txt.
"""
from math import erfc, exp, gamma, sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "charts"
OUT.mkdir(parents=True, exist_ok=True)
results = []


def log(text=""):
    results.append(text)
    print(text)


# ---------------------------------------------------------------------------
# 1. Load the data into numpy arrays
# ---------------------------------------------------------------------------
raw = pd.read_excel(ROOT / "Analyst_case_study_dataset_1_(1).xls")


def text(col):
    return raw[col].fillna("").to_numpy(dtype=str)


created = raw["LeadCreated"].to_numpy(dtype="datetime64[s]")
month = created.astype("datetime64[M]").astype(int) % 12 + 1
days = (created.astype("datetime64[D]") - created.min().astype("datetime64[D]")).astype(float)

status = text("CallStatus")                     # blank = Unknown
closed = status == "Closed"
ep = np.isin(status, ["EP Sent", "EP Received", "EP Confirmed"])
bad_contact = np.isin(status, ["Unable to contact - Bad Contact Information",
                               "Contacted - Invalid Profile"])
not_qualified = status == "Contacted - Doesn't Qualify"
bad = bad_contact | not_qualified
unknown = status == ""

# "google" is search traffic, "Google" is the content network (see referral domains)
partner = text("Partner")
source = np.select(
    [partner == "google", partner == "Google", partner == "yahoo", partner == "Call_Center"],
    ["Google search", "Google content network", "Yahoo search", "Call center"],
    "AdKnowledge")                              # includes 3 Advertise.com leads

adgroup = text("AdGroup")
words = np.array([" ".join(w).lower() for w in zip(adgroup, text("Keyword"), text("SearchQuery"))])
student = (np.char.find(words, "student") >= 0) | (np.char.find(words, "default") >= 0)

debt = text("DebtLevel")
DEBT = {"7500-10000": "$7.5-10k", "7500-15000": "$7.5-15k (old form)", "10001-15000": "$10-15k",
        "15001-20000": "$15-20k", "20001-30000": "$20-30k", "30001-50000": "$30-50k",
        "50001-70000": "$50-70k", "70001-90000": "$70-90k", "90000-100000": "$90-100k",
        "More_than_100000": "Over $100k"}
debt_label = np.array([DEBT[d] for d in debt])

widget = text("WidgetName")
DESIGN = {"": "Default", "white": "White", "CreditSolutions": "CreditSolutions (branded)",
          "yellowarrow": "Yellow arrow", "yellowarrow-blue": "Yellow arrow",
          "yellowarrow-dark": "Yellow arrow", "BlueMeter": "BlueMeter", "Head2": "Head2", "Head3": "Head3"}
design = np.array([DESIGN[w.split("DC", 1)[1].lstrip("-")] for w in widget])
pages = np.where(np.char.find(widget, "2DC") >= 0, "2 pages", "1 page")
branded = np.where(np.char.startswith(text("AdvertiserCampaignName"), "creditsolutions"), "Branded", "Generic")
phone = raw["PhoneScore"].to_numpy(dtype=float)
address = raw["AddressScore"].to_numpy(dtype=float)

N, K = len(closed), int(closed.sum())
BASE = K / N


# ---------------------------------------------------------------------------
# 2. Statistics, written in numpy
# ---------------------------------------------------------------------------
def wilson(k, n, z=1.959964):
    """95% Wilson confidence interval for a proportion."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    mid = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return mid - half, mid + half


def chi2_pvalue(x, df):
    """Upper tail of the chi-square distribution, whole-number df."""
    q, a = (erfc(sqrt(x / 2)), 0.5) if df % 2 else (exp(-x / 2), 1.0)
    while a < df / 2:
        q += (x / 2) ** a * exp(-x / 2) / gamma(a + 1)
        a += 1
    return q


def chi2_test(groups, outcome):
    """Do close rates differ between groups? (Yates correction for 2x2 tables)"""
    _, g = np.unique(groups, return_inverse=True)
    obs = np.zeros((g.max() + 1, 2))
    np.add.at(obs, (g, outcome.astype(int)), 1)
    expected = obs.sum(1, keepdims=True) * obs.sum(0) / obs.sum()
    diff = np.abs(obs - expected)
    if len(obs) == 2:
        diff = diff - np.minimum(0.5, diff)
    return chi2_pvalue((diff**2 / expected).sum(), len(obs) - 1)


def logistic(y, columns):
    """Logistic regression by Newton's method. Returns coefficients and p-values (no intercept)."""
    X = np.column_stack([np.ones(len(y))] + [np.asarray(c, float) for c in columns])
    scale = np.abs(X).max(0)
    Xs, b = X / scale, np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-Xs @ b))
        H = Xs.T @ (Xs * (p * (1 - p))[:, None])
        step = np.linalg.solve(H, Xs.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    pvals = np.array([erfc(abs(z) / sqrt(2)) for z in b / se])
    return (b / scale)[1:], pvals[1:]


def trend(y, mask=None, controls=()):
    """Change in odds per 30 days, and its p-value."""
    m = np.ones(N, bool) if mask is None else mask
    b, p = logistic(y[m].astype(float), [days[m]] + [c[m] for c in controls])
    return np.exp(b[0] * 30), p[0]


def rates(groups, order=None, mask=None, min_n=1, sort=False):
    """Label, leads, closes, close rate and 95% interval for each group."""
    m = np.ones(N, bool) if mask is None else mask
    g, c = groups[m], closed[m]
    labels = np.array(list(order)) if order is not None else np.unique(g)
    n = np.array([(g == x).sum() for x in labels])
    k = np.array([c[g == x].sum() for x in labels])
    labels, n, k = labels[n >= min_n], n[n >= min_n], k[n >= min_n]
    r = k / n
    lo, hi = wilson(k, n)
    i = np.argsort(-r, kind="stable") if sort else np.arange(len(r))
    return labels[i], n[i], k[i], r[i], lo[i], hi[i]


def ptext(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


# ---------------------------------------------------------------------------
# 3. Drawing helpers
# ---------------------------------------------------------------------------
NAVY, LIGHT, RED, GREY, INK = "#2f5475", "#9fb8cc", "#b5533c", "#a9adb2", "#333333"
plt.rcParams.update({"font.family": ["Calibri", "DejaVu Sans"], "font.size": 11, "text.parse_math": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "savefig.dpi": 220})
WHITE = dict(facecolor="white", edgecolor="none", pad=1)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)


def percent(axis, step=0.05):
    axis.set_major_locator(mtick.MultipleLocator(step))
    axis.set_major_formatter(mtick.PercentFormatter(1, 0))


def bar_chart(data, name, height, weak=()):
    labels, n, k, r, lo, hi = data
    y = np.arange(len(r))
    fig, ax = plt.subplots(figsize=(6.3, height))
    ax.axvline(BASE, color="#555555", lw=0.9, ls=(0, (4, 3)), zorder=0)
    ax.barh(y, r, height=0.62, color=[RED if x in weak else NAVY for x in labels])
    ax.errorbar(r, y, xerr=[r - lo, hi - r], fmt="none", ecolor="#777777", lw=1, capsize=2.5)
    for i in y:
        ax.text(hi[i] + 0.004, i, f"{r[i]:.1%} of {n[i]:,}", va="center", fontsize=10, bbox=WHITE)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, hi.max() * 1.28)
    percent(ax.xaxis)
    ax.set_xlabel("Close rate")
    save(fig, name)


def draw_table(rows, widths, name, left=1):
    """Plain ruled table. The first `left` columns are left-aligned, the rest right-aligned."""
    widths = np.array(widths, float)
    edges = np.concatenate([[0], np.cumsum(widths)]) / widths.sum()
    lines = np.array([max(str(c).count("\n") + 1 for c in row) for row in rows])
    heights = 0.10 + 0.175 * lines
    total = heights.sum()
    fig = plt.figure(figsize=(6.3, total + 0.04))
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
    ax.set_xlim(0, 1)
    ax.set_ylim(total, 0)
    ax.axis("off")
    top = np.concatenate([[0], np.cumsum(heights)])
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            is_left = j < left
            ax.text(edges[j] + 0.006 if is_left else edges[j + 1] - 0.006, (top[i] + top[i + 1]) / 2, str(cell),
                    ha="left" if is_left else "right", va="center", fontsize=10.5,
                    fontweight="bold" if i == 0 else "normal")
    for y, lw in ((top[0], 1.0), (top[1], 0.7), (top[-1], 1.0)):
        ax.axhline(y, color=INK, lw=lw, clip_on=False)
    fig.savefig(OUT / name)
    plt.close(fig)


def log_rates(title, data, p=None):
    log(f"\n{title}" + (f"  (p = {ptext(p)})" if p is not None else ""))
    for lab, n, k, r, lo, hi in zip(*data):
        log(f"  {str(lab):32s} {k:4d} of {n:5d}  {r:6.1%}  ({lo:.1%} to {hi:.1%})")


# ---------------------------------------------------------------------------
# 4. Overview
# ---------------------------------------------------------------------------
log(f"{N} leads, {K} closed, close rate {BASE:.1%}")
draw_table([["Group", "Statuses included", "Leads", "Share"]] +
           [[a, b, f"{m.sum():,}", f"{m.mean():.1%}"] for a, b, m in [
               ("Closed", "Closed", closed),
               ("Good, not closed", "EP Sent, EP Received, EP Confirmed", ep),
               ("Bad", "Unable to contact, Invalid profile, Doesn't qualify", bad),
               ("Unknown", "Blank in the file", unknown)]],
           [1.4, 3.4, 0.7, 0.7], "leads_by_outcome.png", left=2)

# ---------------------------------------------------------------------------
# 5. Question 1: trend over time
# ---------------------------------------------------------------------------
MONTHS = np.arange(4, 10)
NAMES = ["Apr", "May", "Jun", "Jul", "Aug", "Sep"]
_, n, k, r, lo, hi = by_month = rates(month, MONTHS)
before_sep = month < 9
log_rates("Close rate by month", by_month, chi2_test(month, closed))
log(f"  months excluding September: p = {ptext(chi2_test(month[before_sep], closed[before_sep]))}")

x = np.arange(6)
fig, ax = plt.subplots(figsize=(6.3, 2.9))
ax.axhline(BASE, color="#555555", lw=0.9, ls=(0, (4, 3)), zorder=0)
ax.text(5.5, BASE + 0.002, f"average {BASE:.1%}", ha="right", fontsize=9.5)
ax.errorbar(x, r, yerr=[r - lo, hi - r], color=NAVY, marker="o", ms=5, lw=1.8, ecolor=GREY, elinewidth=1.2, capsize=3)
for i in x:
    low_point = i in (1, 3)
    ax.text(i + 0.1, r[i] + (-0.011 if low_point else 0.004), f"{r[i]:.1%}", fontsize=10.5)
ax.set_xticks(x, [f"{a}\n{b} leads" for a, b in zip(NAMES, n)])
ax.set_xlim(-0.4, 5.55)
ax.set_ylim(0, 0.15)
percent(ax.yaxis)
ax.set_ylabel("Close rate")
save(fig, "monthly_close_rate.png")

ep_share = np.array([ep[month == m].mean() for m in MONTHS])
log("  worksheet (EP) share: " + ", ".join(f"{a} {b:.1%}" for a, b in zip(NAMES, ep_share)))
log("  student-loan share:   " + ", ".join(f"{a} {student[month == m].mean():.1%}" for a, m in zip(NAMES, MONTHS)))
fig, ax = plt.subplots(figsize=(6.3, 2.6))
ax.bar(x, r, color=NAVY, width=0.55, label="Closed")
ax.bar(x, ep_share, bottom=r, color=LIGHT, width=0.55, label="Worksheet (EP) stage, not closed")
for i in x:
    ax.text(i, r[i] / 2, f"{r[i]:.1%}", ha="center", va="center", color="white", fontsize=10)
    ax.text(i, r[i] + ep_share[i] / 2, f"{ep_share[i]:.1%}", ha="center", va="center", fontsize=10)
ax.set_xticks(x, NAMES)
ax.set_ylim(0, 0.22)
percent(ax.yaxis)
ax.set_ylabel("Share of month's leads")
ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=10)
save(fig, "closed_and_worksheet_stage.png")

mix = [source == s for s in ("AdKnowledge", "Call center", "Google content network", "Yahoo search")] + [student]
tests = [("Close rate, April to September", trend(closed)),
         ("Close rate, April to August only", trend(closed, before_sep)),
         ("Close rate, April to August, adjusted for traffic mix", trend(closed, before_sep, mix)),
         ("Closed plus worksheet stage", trend(closed | ep)),
         ("All bad statuses", trend(bad)),
         ("Bad contact details only (no \"Doesn't Qualify\")", trend(bad_contact))]


def verdict(o, p):
    return "No clear trend" if p >= 0.05 else "Rising" if o > 1 else "Falling"


draw_table([["Measure", "Change in odds\nper 30 days", "p-value", "Reading"]] +
           [[a, f"{(o - 1) * 100:+.0f}%", ptext(p), verdict(o, p)] for a, (o, p) in tests],
           [3.4, 1.1, 0.7, 1.1], "trend_tests.png")
log("\nTrend tests (odds multiplier per 30 days, p)")
for a, (o, p) in tests:
    log(f"  {a:55s} x{o:.3f}  p = {p:.4f}")

# ---------------------------------------------------------------------------
# 6. Question 2: drivers
# ---------------------------------------------------------------------------
d = rates(source, sort=True)
log_rates("Traffic source", d, chi2_test(source, closed))
bar_chart(d, "traffic_source.png", 2.4, ["Google content network"])

kw = np.where(student, "Student-loan / loan-default", "All other keywords")
log_rates("Keyword type", rates(kw), chi2_test(kw, closed))
log_rates("Keyword type, Google content network only", rates(kw, mask=source == "Google content network"))

d = rates(adgroup, order=np.unique(adgroup[adgroup != ""]), min_n=50, sort=True)
log_rates("Ad groups with at least 50 leads", d)
bar_chart(d, "ad_groups.png", 3.9, ["Student Debt", "Loan Default"])

d = rates(debt_label, DEBT.values())
log_rates("Stated debt", d, chi2_test(debt, closed))
for key in DEBT:
    log(f"  doesn't-qualify share, {DEBT[key]:20s} {not_qualified[debt == key].mean():.1%}")
bar_chart(d, "stated_debt.png", 3.2, ["$7.5-10k", "Over $100k"])

phone_label = np.array([f"Score {v:.0f}" if v > 0 else "" for v in phone])
bar_chart(rates(phone_label, ["Score 5", "Score 4", "Score 3", "Score 2"]), "phone_score.png", 1.9)
for label, score in (("Phone", phone), ("Address", address)):
    m = ~np.isnan(score)
    g = np.where(score == 5, "score 5", "below 5")
    log_rates(f"{label} score", rates(g, mask=m), chi2_test(g[m], closed[m]))

d = rates(design, sort=True)
log_rates("Widget design", d, chi2_test(design, closed))
bar_chart(d, "widget_design.png", 2.7)
log_rates("Form length", rates(pages), chi2_test(pages, closed))
log_rates("Branding", rates(branded), chi2_test(branded, closed))

mid_debt = ~np.isin(debt, ["7500-10000", "7500-15000", "More_than_100000"])
terms = [("Student-loan or loan-default keyword", "other keywords", student),
         ("Google content network", "Google search", source == "Google content network"),
         ("Yahoo search", "Google search", source == "Yahoo search"),
         ("Call center", "Google search", source == "Call center"),
         ("AdKnowledge", "Google search", source == "AdKnowledge"),
         ("Debt $10k to $100k", "under $10k", mid_debt),
         ("Debt over $100k", "under $10k", debt == "More_than_100000")]
b, p = logistic(closed.astype(float), [t[2] for t in terms] + [debt == "7500-15000", days])
draw_table([["Factor", "Compared with", "Odds of closing", "p-value"]] +
           [[a, c, f"{np.exp(bi):.2f}x", ptext(pi)] for (a, c, _), bi, pi in zip(terms, b, p)],
           [2.6, 1.5, 1.2, 0.8], "combined_model.png", left=2)
log("\nCombined model (also controls for date and the old $7.5-15k form option)")
for (a, c, _), bi, pi in zip(terms, b, p):
    log(f"  {a:38s} vs {c:15s} odds x{np.exp(bi):.3f}  p = {pi:.4f}")

# ---------------------------------------------------------------------------
# 7. Question 3: scenarios
# ---------------------------------------------------------------------------
TARGET, REVENUE = 0.096, N * 30
content = source == "Google content network"
limits = np.isin(debt, ["7500-10000", "More_than_100000"])
scenarios = [("Today", np.zeros(N, bool)), ("A: drop student-loan keywords", student),
             ("B: drop Google content network", content), ("A and B", student | content),
             ("A, B and debt limits", student | content | limits)]
names = [s[0] for s in scenarios]
n = np.array([(~c).sum() for _, c in scenarios])
k = np.array([closed[~c].sum() for _, c in scenarios])
r = k / n
lo, hi = wilson(k, n)

y = np.arange(len(n))
fig, ax = plt.subplots(figsize=(6.3, 2.5))
ax.barh(y, r, color=[GREY] + [NAVY] * 4, height=0.6)
ax.axvline(TARGET, color=RED, lw=1.3)
ax.text(TARGET + 0.001, -0.75, "target 9.6%", color=RED, fontsize=10, va="center")
ax.errorbar(r, y, xerr=[r - lo, hi - r], fmt="none", ecolor="#777777", lw=1, capsize=2.5)
for i in y:
    ax.text(max(hi[i], TARGET) + 0.003, i, f"{r[i]:.1%}, {n[i]:,} leads", va="center", fontsize=10, bbox=WHITE)
ax.set_yticks(y, names)
ax.tick_params(axis="y", length=0)
ax.set_ylim(len(n) - 0.5, -1.1)
ax.set_xlim(0, 0.175)
percent(ax.xaxis)
ax.set_xlabel("Close rate of the leads that remain")
save(fig, "scenarios.png")

rows = [["Scenario", "Leads\nkept", "Closes\nkept", "Close\nrate", "Revenue\nat $30", "Revenue\nat $33", "Revenue\nat $36"]]
log(f"\nScenarios (today's revenue ${REVENUE:,})")
for i in y:
    paid = [f"${n[i] * c:,}" if (c == 30) != (r[i] >= TARGET) else "-" for c in (30, 33, 36)]
    rows.append([names[i], f"{n[i]:,}", k[i], f"{r[i]:.1%}"] + paid)
    need = {c: max(int(np.ceil(REVENUE / c)) - n[i], 0) for c in (33, 36)}
    log(f"  {names[i]:32s} {n[i]:5d} leads {k[i]:4d} closes {r[i]:.1%} ({lo[i]:.1%} to {hi[i]:.1%}); "
        f"extra leads to match today's revenue: {need[33]} at $33, {need[36]} at $36")
draw_table(rows, [2.3, 0.6, 0.6, 0.6, 0.85, 0.85, 0.85], "scenario_revenue.png")

(ROOT / "output" / "results.txt").write_text("\n".join(results), encoding="utf-8")
