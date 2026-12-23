"""
build_reports.py: one command to reproduce every deliverable.

    python build_reports.py

1. Re-creates the notebook from quickdash_analysis.py and executes it top to bottom
   (writes figures/ and output/key_metrics.json)
2. Renders the full report:     output/QuickDash_Final_Report.pdf  (+ .html)
3. Renders the 2–3 page summary: output/QuickDash_Executive_Summary.pdf (+ .html)

Requirements: Python packages in requirements.txt, pandoc, and Node.js with Playwright
(`npm install --prefix assets` adds a local MathJax for offline PDF printing).
Without Node you can open the .html files in a browser and "Print → Save as PDF".
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT, ASSETS = ROOT / "output", ROOT / "assets"
NB = ROOT / "QuickDash_Final_Project.ipynb"
OUT.mkdir(exist_ok=True)


def run(*cmd, **kw):
    print("→", " ".join(map(str, cmd)))
    subprocess.run(list(map(str, cmd)), check=True, cwd=ROOT, **kw)


def pandoc_html(md_path, html_path, css, title):
    run("pandoc", md_path, "-f", "markdown-yaml_metadata_block-implicit_figures+tex_math_dollars+raw_html", "-t", "html5", "--mathml",
        "--standalone", "--embed-resources", f"--resource-path={md_path.parent}:{ROOT}",
        "--css", css, "--metadata", f"pagetitle={title}", "-o", html_path)


def to_pdf(html, pdf):
    if shutil.which("node"):
        run("node", ASSETS / "make_pdf.js", html, pdf)
    else:
        print(f"Node/Playwright not found: open {html} in a browser and print to PDF.")


# ---- 1. notebook ------------------------------------------------------------
if "--no-exec" not in sys.argv:
    run(sys.executable, "-m", "jupytext", "--to", "ipynb", "quickdash_analysis.py", "-o", NB.name, "-q")
    run(sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", NB.name)

# ---- 1b. lightweight copy for Google Colab: same notebook, outputs cleared --------
import nbformat
_nb = nbformat.read(NB, as_version=4)
for _c in _nb.cells:
    if _c.cell_type == "code":
        _c.outputs, _c.execution_count = [], None
nbformat.write(_nb, ROOT / "QuickDash_Final_Project_Colab.ipynb")

# ---- 2. full report -----------------------------------------------------------
# nbconvert's own HTML export; cells tagged "narrative" show only their output.
# The shareable HTML loads MathJax from its CDN; the PDF is printed from a copy that uses
# the local MathJax in assets/node_modules (npm install --prefix assets), so it works offline.
build = OUT / "_build"
shutil.rmtree(build, ignore_errors=True); build.mkdir()
local_mj = ASSETS / "node_modules" / "mathjax" / "MathJax.js"
extra_css = "<style>\n" + (ASSETS / "report.css").read_text() + "\n</style>\n</head>"
for target, mj in [(OUT / "QuickDash_Final_Report.html", None),
                   (build / "report_print.html", local_mj if local_mj.exists() else None)]:
    cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", "--template", "lab", "--no-prompt",
           "--TagRemovePreprocessor.enabled=True", "--TagRemovePreprocessor.remove_input_tags=narrative",
           NB.name, "--output-dir", target.parent, "--output", target.stem]
    if mj:
        cmd.insert(-4, f"--HTMLExporter.mathjax_url=file://{mj}?config=TeX-AMS_CHTML-full,Safe")
    run(*cmd)
    target.write_text(target.read_text().replace("</head>", extra_css, 1))
to_pdf(build / "report_print.html", OUT / "QuickDash_Final_Report.pdf")

# ---- 3. executive summary --------------------------------------------------------------
K = json.loads((OUT / "key_metrics.json").read_text())
pct = lambda x, d=1: f"{100 * x:.{d}f}%"
usd = lambda x, d=0: f"-\\${abs(x):,.{d}f}" if x < 0 else f"\\${x:,.{d}f}"
D0, V0, Z0 = K["x_now"]; D1, V1, Z1 = K["x_opt"]
g = K["grad_now"]

summary = f"""
# QuickDash Delivery Services: Executive Summary
<div class="sub">DATA 605 Final Project · Customer retention, revenue drivers, forecasting, and operations optimization</div>

<div class="kpis">
<div class="kpi"><b>{pct(K['churn_12'])}</b><span>of new Active customers churned within 12 months</span></div>
<div class="kpi"><b>{usd(K['b_orders'], 2)}</b><span>revenue per extra monthly order, the one significant revenue driver</span></div>
<div class="kpi"><b>{pct(K['growth_all'], 2)}</b><span>monthly revenue growth (≈{pct(K['growth_y'], 0)} a year)</span></div>
<div class="kpi"><b>≈{D1:.0f} drivers</b><span>profit-maximizing scale ({V1:.0f} vehicles, {Z1:.0f} zones)</span></div>
</div>

## Purpose
Management asked four questions: how customers move between activity levels, what drives revenue,
how to forecast revenue in the short term, and how to size drivers, vehicles and service zones to
maximize profit. We answered each with a quantitative model: an absorbing Markov chain, multiple
regression, Taylor-series approximation, and multivariable optimization. The datasets are small
(15 customers, 12 months, 10 operating days), so we flag where conclusions are firm and where they
are indicative. All results are reproducible from the accompanying notebook.

## 1. Customer retention: every customer is eventually lost, and Inactive is the danger zone
* **Churned is an absorbing state.** Once customers churn, none return, so long-run churn is **100%** unless
  QuickDash builds a win-back channel.
* Of a cohort that starts Active, **{pct(K['churn_1'])} churn in month 1, {pct(K['churn_6'])} by month 6 and
  {pct(K['churn_12'])} by month 12**. Half are gone by month {K['t_half']:.0f}. A new Active customer stays
  **{K['life_active']:.1f} months** on average.
* **Churn is accelerating.** Among customers still active, monthly churn rises from {pct(K['hazard_1'])} to
  {pct(K['hazard_12'])} within a year, as survivors slide into Occasional and Inactive.
* **Biggest risk: Inactive customers.** They churn {pct(K['p_inactive_churn'])} a month and last only
  {K['life_inactive']:.1f} months. Occasional is the gateway: {pct(K['p_occ_inactive'])} of Occasional customers fall to
  Inactive every month.
* **Recommendation:** win-back offers for Inactive customers, order-frequency triggers for Occasional
  customers, loyalty perks for Active customers, plus a program aimed at churned customers. Together,
  modest improvements lift a new customer's expected lifetime from **{K['life_active']:.1f} to
  {K['life_active_combo']:.1f} months** and 12-month retention from {pct(K['ret12'])} to **{pct(K['ret12_combo'])}**.

![]({ROOT / 'figures' / 'p1_simulation.png'}){{width=58%}}

## 2. Revenue drivers: orders drive revenue, and faster delivery drives orders
* The regression explains **{pct(K['r2'], 1)}** of revenue variation. **Orders are the only individually
  significant predictor**: each extra monthly order adds **{usd(K['b_orders'], 2)}** (p < 0.001).
* Satisfaction and delivery time are not significant once orders are included (joint p = {K['joint_p']:.2f}).
  This is because all three move in lockstep (VIF up to {K['vif_max']:.0f}), not because service quality
  does not matter. Customers with **5-minute-faster deliveries place ≈{K['orders_dt5']:.1f} more orders and bring
  ≈{usd(K['rev_dt5'], 2)} more revenue a month** ({pct(K['rev_dt5'] / K['base_rev'], 0)} of the average customer).
* **Recommendations:** grow order frequency (subscriptions, bundles, reorder prompts). Cut delivery
  times, starting with customers waiting over 40 minutes. Support satisfaction with live tracking and
  delay credits. Confirm with an A/B test, since 15 customers cannot establish causation.

## 3. Forecasting: Taylor approximations give a reliable 1–3 month run-rate
* Revenue grows **exponentially at {pct(K['growth_all'], 2)} per month**. The dollar gains rise each month while
  the percentage rate stays steady. Fitted on months 1–9, the model forecast months 10–12 within
  {K['mape_exp']} MAPE.
* **First-order Taylor (run-rate):** revenue is rising by about **{usd(K['R1'])} per month**. **Second-order
  Taylor** adds acceleration (+{usd(K['R2'], 2)}/month²) and matches the full model almost exactly over three
  months (holdout MAPE: T₁ {K['mape_t1']}, T₂ {K['mape_t2']}).
* **Next-quarter forecast (T₂):** {usd(K['fwd_T2'][0])}, {usd(K['fwd_T2'][1])}, **{usd(K['fwd_T2'][2])}** for months
  {K['tN'] + 1:.0f}–{K['tN'] + 3:.0f}.
* **Limits:** accuracy decays quickly with horizon (T₁ is {pct(K['t1_err12'], 1)} off 12 months out). The
  approximations carry no uncertainty bands, and 12 months of history cannot reveal seasonality or a
  slowdown. Re-anchor monthly and add a statistical time-series model as history grows.

![]({ROOT / 'figures' / 'p3_taylor.png'}){{width=76%}}

## 4. Operations: QuickDash is close to its most profitable size
* Profit (= revenue − cost) peaks at about **{usd(K['profit_peak_obs'])}/day** at 25–30 drivers and **falls** beyond
  that. On the {K['over_D']:.0f}-driver day it dropped to {usd(K['over_profit'])} because costs grew faster than revenue.
* Drivers, vehicles and zones always scale together (≈{K['v1']:.2f} vehicles and {K['z1']:.2f} zones per driver),
  so the model optimizes **along that operating mix**. The **directional derivative** of profit (gradient · mix
  direction) is **+{usd(K['dirderiv_now'])}/day** per extra driver-bundle at today's average and reaches zero at
  **D\\* ≈ {K['D_star']:.1f} drivers**. Moving the average operation there adds ≈{usd(K['opt_gain'])}/day.

![]({ROOT / 'figures' / 'p4_path.png'}){{width=74%}}

| Decision | Answer | Evidence |
|---|---|---|
| Hire more drivers? | **Yes, up to ≈{D1:.0f}**, not beyond | Marginal profit along the mix is +{usd(K['dirderiv_now'])}/day at {D0:.1f} drivers and turns negative after ≈{K['D_star']:.0f} |
| Add vehicles? | **Yes, in step with drivers** (≈{V1:.0f}) | Positive partial effect ({usd(K['bV'])}/day), but vehicles were never added without drivers |
| Expand service zones? | **Only modestly (≈{Z1:.0f})** | Weakest, least reliable effect; the {K['over_Z']:.0f}-zone day had the lowest margin |

## Priority actions
1. **Stop the churn cascade:** launch triggers for Occasional customers and win-back offers for Inactive customers now, and build a channel to win back churned customers.
2. **Invest in delivery speed**, starting with the slowest deliveries. It is the clearest lever on orders, and orders drive revenue.
3. **Hold fleet growth at ≈{D1:.0f} drivers / {V1:.0f} vehicles / {Z1:.0f} zones.** Pursue further profit through efficiency (routing, batching, cost per order), not capacity.
4. **Track a monthly Taylor run-rate** (R′ ≈ {usd(K['R1'])}/month) for 1–3 month forecasts, and re-anchor every month.

<div class="sub" style="margin-top:8px;font-size:8.5pt">Methods, diagnostics and code: see the full report and notebook. Small samples (15 customers,
10 operating days) and highly correlated inputs mean effects are associations. Confirm them with controlled pilots before full roll-out.</div>
"""
md = build / "exec.md"
md.write_text(summary)
pandoc_html(md, OUT / "QuickDash_Executive_Summary.html", ASSETS / "exec.css", "QuickDash – Executive Summary")
to_pdf(OUT / "QuickDash_Executive_Summary.html", OUT / "QuickDash_Executive_Summary.pdf")

# ---- 4. Word versions (for Google Docs / Microsoft Word) -----------------------------
def html_tables_to_markdown(text):
    """pandas writes HTML tables; Word export needs real tables, so convert each one with pandoc."""
    text = re.sub(r"<style scoped>.*?</style>\n?", "", text, flags=re.S)
    def conv(m):
        out = subprocess.run(["pandoc", "-f", "html", "-t", "gfm"], input=m.group(0),
                             capture_output=True, text=True, check=True).stdout
        return "\n\n" + out.strip() + "\n\n"
    text = re.sub(r"<div>\s*<table.*?</table>\s*</div>|<table.*?</table>", conv, text, flags=re.S)
    text = re.sub(r"(?m)^\s*</?div>\s*$", "", text)       # leftover wrapper tags would swallow what follows
    return re.sub(r"(?m)^---\s*$", "\n* * *\n", text)      # a bare --- right above text reads as a table


def blank_line_before_lists(text):
    """Jupyter shows a list straight after a paragraph; pandoc needs a blank line first."""
    out, fence, prev = [], False, ""
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
        if (not fence and re.match(r"(\*|-|\d+\.) ", line) and prev.strip()
                and not re.match(r"\s*(\*|-|\d+\.) ", prev) and not prev.startswith(" ")):
            out.append("")
        out.append(line); prev = line
    return "\n".join(out) + "\n"


def to_docx(md_path, docx_path, title):
    run("pandoc", md_path, "-f", "markdown-yaml_metadata_block-implicit_figures+tex_math_dollars+raw_html",
        "-t", "docx", f"--resource-path={md_path.parent}:{ROOT}", "--metadata", f"title={title}",
        "-o", docx_path)


# full report: same content as the PDF (code of narrative cells hidden)
run(sys.executable, "-m", "jupyter", "nbconvert", "--to", "markdown", NB.name, "--no-prompt",
    "--TagRemovePreprocessor.enabled=True", "--TagRemovePreprocessor.remove_input_tags=narrative",
    "--output-dir", build, "--output", "report")
rmd = build / "report.md"
rtext = blank_line_before_lists(html_tables_to_markdown(rmd.read_text()))
rtext = re.sub(r"^# Optimizing a Food Delivery Platform.*\n", "", rtext, count=1, flags=re.M)
rmd.write_text(rtext)
to_docx(rmd, OUT / "QuickDash_Final_Report.docx",
        "Optimizing a Food Delivery Platform Using Stochastic Modeling, Regression, and Optimization")

# executive summary: KPI cards become a table, the title comes from metadata
kpis = re.findall(r'<div class="kpi"><b>(.*?)</b><span>(.*?)</span></div>', summary)
kpi_table = "| " + " | ".join(v for v, _ in kpis) + " |\n|" + "---|" * len(kpis) + "\n| " + " | ".join(t for _, t in kpis) + " |\n"
etext = re.sub(r'<div class="kpis">.*?\n</div>\n', kpi_table, summary, flags=re.S)
etext = re.sub(r"^# QuickDash Delivery Services: Executive Summary\n", "", etext.lstrip(), count=1)
etext = re.sub(r'<div class="sub"[^>]*>(.*?)</div>', r"*\1*", etext, flags=re.S)
emd = build / "exec_docx.md"
emd.write_text(etext)
to_docx(emd, OUT / "QuickDash_Executive_Summary.docx", "QuickDash Delivery Services: Executive Summary")

shutil.rmtree(build, ignore_errors=True)
print("\nDone. Deliverables are in", OUT)
