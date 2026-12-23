# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Optimizing a Food Delivery Platform Using Stochastic Modeling, Regression, and Optimization
# **DATA 605 Final Project: QuickDash Delivery Services**
#
# ---
#
# ## Contents
# 1. Introduction
# 2. Markov Chain Analysis of Customer Retention
# 3. Regression Analysis of Customer Revenue
# 4. Taylor Series Revenue Forecasting
# 5. Multivariable Optimization of Delivery Operations
# 6. Executive Recommendations
# 7. References

# %% [markdown]
# ## 1. Introduction
#
# QuickDash Delivery Services faces four connected problems: falling customer
# retention, regional variation in delivery times, rising operating costs, and revenue
# forecasts that are becoming less reliable. Each section of this notebook uses one
# DATA 605 tool on one of these problems.
#
# | Business question | Method (course week) | Dataset |
# |---|---|---|
# | How do customers move between activity states? | Markov chains & random walks (Wk 10) | `customer_states.csv` |
# | What explains revenue? | Multiple regression (Wk 12) | `customer_revenue.csv` |
# | Can approximations improve short-term forecasts? | Taylor series (Wk 14) | `monthly_revenue.csv` |
# | How should resources be allocated to maximize profit? | Functions of several variables (Wk 15) | `operations.csv` |
#
# **Data.** The four course datasets are small: a 4×4 table of one-month state transitions
# (1,000 customers observed per starting state), 15 customers, 12 months of revenue, and 10
# daily operating snapshots. Small samples limit statistical power, so this report states
# where a conclusion is firm and where it is only indicative.
#
# **Reproducibility.** The notebook reads the four datasets directly from the project's GitHub
# repository (`JDO-MSDS/DATA-605`, folder `FinalProject/data`), so it runs anywhere with internet
# access, Google Colab included, without downloading files. Running all cells top to bottom
# re-creates every number and figure (random seed 605 for the Monte Carlo simulation). Sentences that
# quote numbers are generated from the results.

# %%
# ---- Setup -----------------------------------------------------------------
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import optimize, stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from IPython.display import Markdown, display

ROOT = Path.cwd()
DATA, FIG = ROOT / "data", ROOT / "figures"
FIG.mkdir(exist_ok=True)
SEED = 605
rng = np.random.default_rng(SEED)

# ---- Data source: the course datasets in the project's public GitHub repository ------------
DATA_URL = "https://raw.githubusercontent.com/JDO-MSDS/DATA-605/main/FinalProject/data/"
FILES = {"states": "customer_states.csv", "revenue": "final_customer_revenue.csv",
         "monthly": "monthly_revenue.csv", "operations": "operations.csv"}


def load(key):
    """Read a dataset from GitHub; fall back to a local data/ copy only if GitHub can't be reached."""
    name = FILES[key]
    try:
        return pd.read_csv(DATA_URL + name)
    except Exception as err:
        if (DATA / name).exists():
            print(f"GitHub unavailable ({type(err).__name__}); using local data/{name}")
            return pd.read_csv(DATA / name)
        raise


print("Reading data from", DATA_URL)

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
                     "axes.titleweight": "bold", "font.size": 10})
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
PAL = {"Active": "#1b9e77", "Occasional": "#7570b3", "Inactive": "#d95f02", "Churned": "#c0392b"}

pct = lambda x, d=1: f"{100 * x:.{d}f}%"
# Currency: escaped "$" inside its own <span> so MathJax can never pair two amounts as a formula
usd = lambda x, d=0: f"<span>{'-' if x < 0 else ''}\\${abs(x):,.{d}f}</span>"
md = lambda s: display(Markdown(s))
KPI = {}  # key results collected for the executive summary


def savefig(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.show()


def pick(df, *candidates):
    """Return the first column whose name matches a candidate (ignoring case, spaces, underscores)."""
    norm = lambda s: "".join(ch for ch in s.lower() if ch.isalnum())
    lookup = {norm(c): c for c in df.columns}
    for c in candidates:
        if norm(c) in lookup:
            return df[lookup[norm(c)]]
    raise KeyError(f"None of {candidates} found in {list(df.columns)}")


# %% [markdown]
# ---
# ## 2. Markov Chain Analysis of Customer Retention
#
# ### Step 1: Transition probability matrix

# %%
cs = load("states")
states = cs.iloc[:, 0].astype(str).str.strip().tolist()
C = cs.iloc[:, 1:].set_axis(states, axis=0).astype(int)
C.index.name, C.columns.name = "From", "To"
C

# %% [markdown]
# Each row of the count matrix is one starting state. Dividing each count by its row
# total gives the maximum-likelihood estimate of the one-month transition probability
#
# $$p_{ij}=P(X_{t+1}=j\mid X_t=i)=\frac{n_{ij}}{\sum_k n_{ik}}.$$

# %%
P = C.div(C.sum(axis=1), axis=0)
assert np.allclose(P.sum(axis=1), 1)      # each row is a probability distribution
Pm = P.values
P.round(4)

# %%
fig, ax = plt.subplots(figsize=(5.6, 4))
im = ax.imshow(Pm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(4), states); ax.set_yticks(range(4), states); ax.grid(False)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{Pm[i, j]:.2f}", ha="center", va="center",
                color="white" if Pm[i, j] > .55 else "black")
ax.set_xlabel("Next month"); ax.set_ylabel("This month")
ax.set_title("One-month transition probabilities"); fig.colorbar(im, ax=ax, shrink=.8)
savefig(fig, "p1_transition_heatmap")

# %% tags=["narrative"]
iA, iO, iI, iC = (states.index(s) for s in ["Active", "Occasional", "Inactive", "Churned"])
absorbing = np.isclose(Pm[iC, iC], 1)
md(f"""**Reading the matrix.** The diagonal shows how "sticky" each state is. Active customers stay
Active with probability **{Pm[iA, iA]:.2f}**, slip to Occasional with probability {Pm[iA, iO]:.2f}, and
{pct(Pm[iA, iC])} churn outright each month. Occasional customers are evenly balanced: {pct(Pm[iO, iO])} stay,
{pct(Pm[iO, iA])} move back up to Active, and {pct(Pm[iO, iI] + Pm[iO, iC])} move down. Inactive customers are the
most fragile: **{pct(Pm[iI, iC])} churn within a single month** and only {pct(Pm[iI, iA])} return to Active.
""" + ("""**Churned is an absorbing state** ($p_{CC}=1$): no churned customer is ever won back. The chain is
therefore an *absorbing Markov chain*. Active, Occasional and Inactive are transient states, and every
customer eventually ends up in Churned. This one fact drives the long-run results below."""
       if absorbing else f"Churned is not absorbing: {pct(1 - Pm[iC, iC])} of churned customers return each month."))

# %% [markdown]
# ### Step 2: Multi-step transition matrices $P^2$ and $P^3$
#
# By the Chapman–Kolmogorov equations, $P^{(n)}=P^n$. Entry $(i,j)$ of $P^n$ is the
# probability that a customer in state $i$ today is in state $j$ exactly $n$ months from now.

# %%
mpow = lambda n: np.linalg.matrix_power(Pm, n)
P2, P3 = mpow(2), mpow(3)
as_df = lambda M: pd.DataFrame(M, index=states, columns=states).round(4)
display(Markdown("**$P^2$: two-month transitions**"), as_df(P2))
display(Markdown("**$P^3$: three-month transitions**"), as_df(P3))

# %% tags=["narrative"]
md(f"""**Interpretation.**

* **Churn accumulates quickly.** An Active customer has churned with probability {pct(Pm[iA, iC])} after one
  month, **{pct(P2[iA, iC])}** after two, and **{pct(P3[iA, iC])}** after three. The probability they are still
  Active falls from {pct(Pm[iA, iA])} to {pct(P2[iA, iA])} to {pct(P3[iA, iA])}.
* **Inactive customers are mostly lost within a quarter.** Starting Inactive, the chance of being churned
  is {pct(Pm[iI, iC])} after one month, {pct(P2[iI, iC])} after two, and **{pct(P3[iI, iC])}** after three. Only
  {pct(P3[iI, iA])} are Active three months later.
* **The Churned column only grows.** Each power of $P$ moves more probability into the Churned column
  (row averages {pct(Pm[:3, iC].mean())} → {pct(P2[:3, iC].mean())} → {pct(P3[:3, iC].mean())} for the three live
  states), because churned customers never come back. $P^n$ therefore converges to a matrix whose every
  row is (0, 0, 0, 1).""")

# %% [markdown]
# ### Step 3: 12-month simulation
#
# The simulation follows a **cohort of customers who start Active** (for example, a month's new
# sign-ups). It is run two ways: **exactly**, with $\pi_t=\pi_0P^t$ and $\pi_0=(1,0,0,0)$, and as a
# **Monte Carlo random walk** of 10,000 individual customers. The two should agree.

# %%
pi0 = np.eye(4)[iA]
months = np.arange(13)
exact = np.array([pi0 @ mpow(t) for t in months])


def simulate_chain(P, pi0, n_cust=10_000, n_months=12, rng=rng):
    """Random walk on the state space: each customer takes one step per month."""
    S = np.empty((n_cust, n_months + 1), dtype=int)
    S[:, 0] = rng.choice(len(pi0), n_cust, p=pi0)
    cum = P.cumsum(axis=1)
    for m in range(n_months):
        u = rng.random(n_cust)
        S[:, m + 1] = np.minimum((u[:, None] > cum[S[:, m]]).sum(axis=1), P.shape[0] - 1)  # inverse-CDF sampling
    return S


S = simulate_chain(Pm, pi0)
mc = np.array([np.bincount(S[:, m], minlength=4) / len(S) for m in months])

tab12 = pd.DataFrame(100 * exact, columns=[f"{s} %" for s in states], index=months).round(2)
tab12["Churned % (Monte Carlo)"] = (100 * mc[:, iC]).round(2)
tab12.index.name = "Month"
tab12

# %%
fig, ax = plt.subplots(figsize=(8.5, 4))
for j, s in enumerate(states):
    ax.plot(months, exact[:, j], color=PAL[s], lw=2, label=s)
    ax.plot(months, mc[:, j], "o", mfc="none", color=PAL[s], ms=5)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1)); ax.set_xticks(months)
ax.set_xlabel("Month"); ax.set_ylabel("Share of cohort")
ax.set_title("12-month path of a cohort that starts Active\n"
             "lines: exact π₀Pᵗ   circles: Monte Carlo, 10,000 customers", fontsize=10)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, -.15), frameon=False)
savefig(fig, "p1_simulation")

# %% [markdown]
# **Long-run behaviour.** In an absorbing chain, write $P$ in canonical form with $Q$ = the
# transitions among the transient (live) states. Then $Q^n\to 0$, so $P^n$ converges to a matrix
# that sends every customer to Churned. The **fundamental matrix** $N=(I-Q)^{-1}$ gives the
# expected number of months spent in each live state before churning, and $t=N\mathbf 1$ the
# expected lifetime. The spectral radius $\rho(Q)$ sets the long-run churn speed: among
# customers still live, a fraction $1-\rho(Q)$ churn each month in the long run (the
# *quasi-stationary* churn rate).

# %%
live = [i for i in range(4) if i != iC]
live_names = [states[i] for i in live]
Q = Pm[np.ix_(live, live)]
N = np.linalg.inv(np.eye(3) - Q)
lifetime = pd.Series(N.sum(axis=1), index=live_names)
display(Markdown("**Fundamental matrix N: expected months in each state (columns) by starting state (rows)**"),
        pd.DataFrame(N, index=live_names, columns=live_names).round(2))

eigQ, vecQ = np.linalg.eig(Q.T)
k = np.argmax(np.real(eigQ)); rhoQ = float(np.real(eigQ[k]))
qsd = np.real(vecQ[:, k]); qsd = qsd / qsd.sum()            # quasi-stationary mix of live customers
P_long = mpow(120)
display(Markdown("**$P^{120}$: ten years ahead**"), as_df(P_long))

# churn hazard among survivors, and time until x% of the Active cohort has churned
far = np.array([pi0 @ mpow(t) for t in range(0, 61)])
hazard = np.diff(far[:, iC]) / (1 - far[:-1, iC])
t_half = int(np.argmax(far[:, iC] >= .5)); t_90 = int(np.argmax(far[:, iC] >= .9))
display(pd.DataFrame({"Monthly churn among still-live cohort members": hazard[:13]},
                     index=pd.Index(range(1, 14), name="Month")).T.round(3))

# %%
P12 = mpow(12)
kpi = pd.DataFrame({"Value": [
    pct(P_long[iA, iA], 2), pct(P_long[iA, iC], 2), pct(exact[12, iA]), pct(exact[12, iC]),
    pct(1 - exact[12, iC]), pct((S[:, 1:] != iC).all(axis=1).mean()),
    pct(1 - Pm[iA, iC]), pct(1 - Pm[iO, iC]), pct(1 - Pm[iI, iC]),
    f"{lifetime['Active']:.1f}", f"{lifetime['Occasional']:.1f}", f"{lifetime['Inactive']:.1f}",
    f"{t_half} / {t_90}", pct(1 - rhoQ)]},
    index=["Long-term Active share (P¹²⁰, start Active)", "Long-term churn (P¹²⁰, start Active)",
           "Active share at month 12", "Churn rate at month 12 (cumulative)",
           "12-month retention (not churned)", "12-month retention (Monte Carlo)",
           "1-month retention | Active", "1-month retention | Occasional", "1-month retention | Inactive",
           "Expected lifetime (months) | start Active", "Expected lifetime (months) | start Occasional",
           "Expected lifetime (months) | start Inactive",
           "Months until 50% / 90% of cohort churned", "Long-run monthly churn of live customers, 1 − ρ(Q)"])
kpi

# %% [markdown]
# ### Step 4: Discussion

# %%
def chain_metrics(M):
    Qm = M[np.ix_(live, live)]
    life = np.linalg.inv(np.eye(3) - Qm).sum(axis=1)
    p12 = np.linalg.matrix_power(M, 12)
    return {"Lifetime | Active (mo)": life[0], "Lifetime | Inactive (mo)": life[2],
            "12-mo retention | Active": 1 - p12[iA, iC], "12-mo Active share": p12[iA, iA],
            "Long-run monthly churn": 1 - max(np.real(np.linalg.eigvals(Qm)))}


def shift(M, frm, out_of, into, pp):
    M = M.copy(); M[frm, out_of] -= pp; M[frm, into] += pp; return M


scen = {"Current": Pm,
        "A: Inactive win-back (−10 pp Inactive→Churned, to Occasional)": shift(Pm, iI, iC, iO, .10),
        "B: Re-engage Occasional (−5 pp Occasional→Inactive, to Active)": shift(Pm, iO, iI, iA, .05),
        "C: Protect Active (−5 pp Active→Occasional, stay Active)": shift(Pm, iA, iO, iA, .05),
        "A + B + C combined": shift(shift(shift(Pm, iI, iC, iO, .10), iO, iI, iA, .05), iA, iO, iA, .05)}
scen_tab = pd.DataFrame({k: chain_metrics(v) for k, v in scen.items()}).T
display(scen_tab.style.format({c: ("{:.1f}" if "Lifetime" in c else "{:.1%}") for c in scen_tab.columns}))

# %% tags=["narrative"]
outflow = {s: Pm[i, iC] for s, i in zip(live_names, live)}
md(f"""**Is customer churn increasing?** **Yes, on every measure.**
* *Cumulative churn rises without limit.* Of a cohort that starts Active, {pct(exact[1, iC])} have churned after
  one month, {pct(exact[6, iC])} after six and **{pct(exact[12, iC])} after twelve**. Half are gone by month
  {t_half} and 90% by month {t_90}. Because Churned is absorbing, the long-run churn rate is **100%** and the
  long-run Active share is **0%**. Without win-back, every customer is eventually lost.
* *The monthly churn rate itself rises.* Among cohort members who are still customers, monthly churn climbs
  from {pct(hazard[0])} in month 1 to {pct(hazard[11])} in month 12, approaching the long-run rate of
  **{pct(1 - rhoQ)}**. The reason is that survivors drift from Active into Occasional and Inactive, which
  churn much faster.

**Which state is the biggest risk?** **Inactive.** It churns {pct(outflow['Inactive'])} of its customers every month
({outflow['Inactive'] / outflow['Active']:.0f}× the Active rate), and an Inactive customer lasts only
{lifetime['Inactive']:.1f} months on average against {lifetime['Active']:.1f} for an Active one. Occasional is the
*gateway*: {pct(Pm[iO, iI])} of Occasional customers fall to Inactive each month and {pct(Pm[iO, iC])} churn directly,
so it is where intervention has the most room to change a customer's path.

**Recommended retention strategy** (scenario table above; each lever is a modest, plausible change):
1. **Win back Inactive customers** before they churn (personalised offers, "we miss you" credits). Moving
   10 pp of Inactive→Churned into Inactive→Occasional raises 12-month retention of a new Active
   customer from {pct(scen_tab.iloc[0, 2])} to {pct(scen_tab.iloc[1, 2])}.
2. **Re-engage Occasional customers** with order-frequency triggers (e.g. no order in 14 days → targeted
   offer). Just 5 pp more Occasional→Active lifts expected lifetime to {scen_tab.iloc[2, 0]:.1f} months.
3. **Protect the Active base** with loyalty perks or a subscription plan.
4. Combined, the three levers raise the expected lifetime of a new Active customer from
   **{scen_tab.iloc[0, 0]:.1f} to {scen_tab.iloc[4, 0]:.1f} months** and 12-month retention from
   **{pct(scen_tab.iloc[0, 2])} to {pct(scen_tab.iloc[4, 2])}**. Even then churn stays absorbing, so a standing
   **win-back program for churned customers** is the only way to make long-run churn less than 100%.""")

KPI.update(churn_1=exact[1, iC], churn_6=exact[6, iC], churn_12=exact[12, iC], active_12=exact[12, iA],
           ret12=1 - exact[12, iC], t_half=t_half, t_90=t_90, hazard_1=hazard[0], hazard_12=hazard[11],
           lr_churn_rate=1 - rhoQ, absorbing=bool(absorbing),
           p_inactive_churn=Pm[iI, iC], p_occ_inactive=Pm[iO, iI], p_active_churn=Pm[iA, iC],
           life_active=lifetime["Active"], life_occ=lifetime["Occasional"], life_inactive=lifetime["Inactive"],
           life_active_combo=scen_tab.iloc[4, 0], ret12_combo=scen_tab.iloc[4, 2],
           ret12_winback=scen_tab.iloc[1, 2])

# %% [markdown]
# ---
# ## 3. Regression Analysis of Customer Revenue
#
# ### Step 1: Exploratory analysis

# %%
cr_raw = load("revenue")
cr = pd.DataFrame({"Revenue": pick(cr_raw, "Revenue", "MonthlyRevenue", "TotalRevenue"),
                   "Orders": pick(cr_raw, "Orders", "NumOrders", "OrderCount"),
                   "Satisfaction": pick(cr_raw, "Satisfaction", "SatisfactionScore", "CSAT"),
                   "DeliveryTime": pick(cr_raw, "DeliveryTime", "AvgDeliveryTime", "Delivery_Time")})
try:
    cr["MonthlyFee"] = pick(cr_raw, "MonthlyFee", "Fee", "Plan")
except KeyError:
    pass
cr = cr.dropna()
NUM = ["Revenue", "Orders", "Satisfaction", "DeliveryTime"]
display(cr.describe().T.round(2))
display(Markdown("**Correlation matrix**"), cr.corr().round(3))

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for ax, (x, lab, col) in zip(axes, [("Orders", "Orders per month", "#2171b5"),
                                    ("Satisfaction", "Satisfaction score", "#1b9e77"),
                                    ("DeliveryTime", "Delivery time (min)", "#d95f02")]):
    ax.scatter(cr[x], cr.Revenue, s=36, alpha=.8, color=col, edgecolor="white")
    xs = np.linspace(cr[x].min(), cr[x].max(), 100)
    ax.plot(xs, np.polyval(np.polyfit(cr[x], cr.Revenue, 1), xs), "k", lw=1.4)
    ax.set_title(f"{lab} vs Revenue   (r = {cr[x].corr(cr.Revenue):.3f})", fontsize=10)
    ax.set_xlabel(lab)
axes[0].set_ylabel("Revenue ($)")
axes[0].yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
fig.tight_layout(); savefig(fig, "p2_eda_scatter")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].scatter(cr.DeliveryTime, cr.Satisfaction, s=36, color="#7570b3", edgecolor="white")
axes[0].set(title=f"Delivery time vs satisfaction (r = {cr.DeliveryTime.corr(cr.Satisfaction):.3f})",
            xlabel="Delivery time (min)", ylabel="Satisfaction")
axes[1].scatter(cr.DeliveryTime, cr.Orders, s=36, color="#d95f02", edgecolor="white")
axes[1].set(title=f"Delivery time vs orders (r = {cr.DeliveryTime.corr(cr.Orders):.3f})",
            xlabel="Delivery time (min)", ylabel="Orders")
fig.tight_layout(); savefig(fig, "p2_eda_predictors")

# %% tags=["narrative"]
r = cr.corr()
md(f"""**EDA findings.** All three relationships are strong and close to linear. Orders vs revenue:
r = {r.loc['Orders', 'Revenue']:.3f}. Satisfaction vs revenue: r = {r.loc['Satisfaction', 'Revenue']:.3f}. Delivery
time vs revenue: r = {r.loc['DeliveryTime', 'Revenue']:.3f}. Customers with fast deliveries are more satisfied,
order more and generate more revenue.

The predictors are, however, **almost perfectly correlated with each other**: delivery time vs orders
r = {r.loc['DeliveryTime', 'Orders']:.3f}, satisfaction vs orders r = {r.loc['Satisfaction', 'Orders']:.3f}, delivery time vs
satisfaction r = {r.loc['DeliveryTime', 'Satisfaction']:.3f}. With only n = {len(cr)} customers, a multiple regression
will struggle to separate their individual effects (multicollinearity). This matters for Step 3.
{"The dataset also has a MonthlyFee (plan tier) column, correlated " + f"{r.loc['MonthlyFee', 'Revenue']:.3f}" + " with revenue. It is not part of the specified model and is left out." if "MonthlyFee" in cr else ""}""")

# %% [markdown]
# ### Step 2: Multiple regression model
#
# $$\text{Revenue}_i=\beta_0+\beta_1\,\text{Orders}_i+\beta_2\,\text{Satisfaction}_i+\beta_3\,\text{DeliveryTime}_i+\varepsilon_i$$

# %%
fit = smf.ols("Revenue ~ Orders + Satisfaction + DeliveryTime", data=cr).fit()
print(fit.summary())

# %% [markdown]
# ### Step 3: Model evaluation
# #### Coefficients and statistical significance

# %%
X_COLS = ["Orders", "Satisfaction", "DeliveryTime"]
b, ci = fit.params, fit.conf_int()
std_beta = b[X_COLS] * cr[X_COLS].std() / cr.Revenue.std()
coef_tab = pd.DataFrame({"Estimate": b, "Std. Error": fit.bse, "t": fit.tvalues, "p-value": fit.pvalues,
                         "95% CI low": ci[0], "95% CI high": ci[1], "Std. beta": std_beta}).loc[b.index]
display(coef_tab.round(4))
# Joint test: do satisfaction and delivery time add anything once orders are in the model?
joint = fit.f_test("Satisfaction = 0, DeliveryTime = 0")
fit_orders = smf.ols("Revenue ~ Orders", data=cr).fit()
display(pd.DataFrame({"Model": ["Orders only", "Orders + Satisfaction + DeliveryTime"],
                      "R²": [fit_orders.rsquared, fit.rsquared], "Adj. R²": [fit_orders.rsquared_adj, fit.rsquared_adj],
                      "AIC": [fit_orders.aic, fit.aic]}).set_index("Model").round(4))
print(f"Joint F-test H0: β_Satisfaction = β_DeliveryTime = 0 → F = {float(joint.fvalue):.3f}, p = {float(joint.pvalue):.4f}")

# %% tags=["narrative"]
fp = lambda p: "< 0.001" if p < .001 else f"= {p:.3f}"
jp = float(joint.pvalue)
md(f"""* **Orders:** each extra order adds about **{usd(b.Orders, 2)}** of revenue with satisfaction and delivery
  time held fixed (p {fp(fit.pvalues.Orders)}, 95% CI {usd(ci.loc['Orders', 0], 2)} to {usd(ci.loc['Orders', 1], 2)}).
  This is the only individually significant predictor.
* **Satisfaction:** estimate {usd(b.Satisfaction, 2)} per point (p {fp(fit.pvalues.Satisfaction)}). The 95% CI
  ({usd(ci.loc['Satisfaction', 0], 2)} to {usd(ci.loc['Satisfaction', 1], 2)}) includes zero, so **no independent effect
  can be detected** once orders are known.
* **Delivery time:** estimate {usd(b.DeliveryTime, 2)} per minute (p {fp(fit.pvalues.DeliveryTime)}), also not
  significant. Its positive sign is counter-intuitive and is a symptom of multicollinearity, not a real
  effect. On its own, delivery time is strongly *negatively* related to revenue (r = {r.loc['DeliveryTime', 'Revenue']:.3f}).
* **Intercept** ({usd(b.Intercept, 2)}) extrapolates far outside the data and has no business meaning.
* **Overall significance:** F = {fit.fvalue:,.1f}, p {fp(fit.f_pvalue)}. The model as a whole is highly
  significant: we reject H₀: β₁ = β₂ = β₃ = 0.
* **Joint test of satisfaction and delivery time:** p {fp(jp)}. {"They add no significant explanatory power beyond orders" if jp > .05 else "Together they add significant explanatory power beyond orders"}.
  The orders-only model has R² = {fit_orders.rsquared:.4f}.

**Goodness of fit:** R² = **{fit.rsquared:.4f}**, adjusted R² = {fit.rsquared_adj:.4f}. The model explains
{pct(fit.rsquared, 1)} of the variation in revenue. Residual standard error = {usd(np.sqrt(fit.mse_resid), 2)}.

**How to read this:** delivery time and satisfaction still matter, but **through orders**. Faster, more
satisfying service goes with customers who order more, and orders are what generate revenue. The data
cannot tell how much of their effect is direct, because in these 15 customers the three variables move
almost in lockstep.""")

# %% [markdown]
# #### Residual diagnostics

# %%
infl = fit.get_influence()
res, fitted = fit.resid, fit.fittedvalues
std_res = infl.resid_studentized_internal
lev, cook = infl.hat_matrix_diag, infl.cooks_distance[0]
fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
ax = axes[0, 0]; ax.scatter(fitted, res, s=30); ax.axhline(0, color="k", lw=.8)
ax.set(title="Residuals vs Fitted", xlabel="Fitted revenue", ylabel="Residual")
ax = axes[0, 1]; sm.qqplot(std_res, line="45", ax=ax, markersize=4); ax.set_title("Normal Q-Q")
ax = axes[1, 0]; ax.scatter(fitted, np.sqrt(np.abs(std_res)), s=30)
ax.set(title="Scale-Location", xlabel="Fitted revenue", ylabel="√|standardized residual|")
ax = axes[1, 1]; ax.scatter(lev, std_res, s=30 + 300 * cook, alpha=.7)
for i in np.argsort(cook)[-2:]:
    ax.annotate(f"cust {cr_raw.iloc[i, 0]}", (lev[i], std_res[i]), fontsize=8, xytext=(4, 4), textcoords="offset points")
ax.set(title="Residuals vs Leverage (size = Cook's D)", xlabel="Leverage", ylabel="Standardized residual")
fig.tight_layout(); savefig(fig, "p2_diagnostics")

# %%
bp_lm, bp_p, _, _ = het_breuschpagan(res, fit.model.exog)
sw_stat, sw_p = stats.shapiro(res)
Xc = sm.add_constant(cr[X_COLS])
vif = pd.Series([variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])], index=X_COLS)
display(pd.DataFrame({"Statistic": [bp_lm, sw_stat, cook.max(), *vif],
                      "p-value": [bp_p, sw_p, np.nan, np.nan, np.nan, np.nan]},
                     index=["Breusch–Pagan (heteroskedasticity)", "Shapiro–Wilk (normality)", "Max Cook's distance",
                            *[f"VIF {c}" for c in X_COLS]]).round(4))
fit_rob = smf.ols("Revenue ~ Orders + Satisfaction + DeliveryTime", data=cr).fit(cov_type="HC3")
display(Markdown("**OLS vs heteroskedasticity-robust (HC3, suited to small samples) standard errors**"),
        pd.DataFrame({"OLS SE": fit.bse, "Robust SE": fit_rob.bse, "Robust p": fit_rob.pvalues}).round(4))

# %% tags=["narrative"]
n_infl = int((cook > 4 / len(cr)).sum())
md(f"""**Diagnostic interpretation.**
* *Linearity:* residuals scatter around zero with no clear curve, so the linear form is adequate.
* *Constant variance:* Breusch–Pagan p {fp(bp_p)}, {"so no significant heteroskedasticity" if bp_p > .05 else "so there is evidence of heteroskedasticity"}. Robust (HC3) standard
  errors lead to the same significance conclusions.
* *Normality:* Shapiro–Wilk p {fp(sw_p)}, {"consistent with normal errors" if sw_p > .05 else "suggesting non-normal errors"}. The Q-Q plot follows the line.
* *Multicollinearity:* **VIFs of {vif.min():.0f}–{vif.max():.0f}**, far above the usual threshold of 5–10. This is the
  model's main weakness. Coefficients for satisfaction and delivery time are unstable, and their standard
  errors are inflated about {np.sqrt(vif.min()):.0f}–{np.sqrt(vif.max()):.0f}× (√VIF).
* *Influence:* maximum Cook's distance = {cook.max():.2f}. {n_infl} customer(s) exceed the 4/n = {4 / len(cr):.2f} rule of thumb,
  but none exceed 1, so no single customer dominates the fit.
* *Sample size:* with n = {len(cr)} and 4 parameters there are only {int(fit.df_resid)} residual degrees of freedom.
  Conclusions should be confirmed on a larger customer sample.""")

# %% [markdown]
# ### Step 4: Recommendations
#
# Because the individual coefficients for satisfaction and delivery time are not separately identified,
# the recommendations use the **total relationships**: how revenue and orders move with each factor on
# its own (simple regressions), together with the well-estimated orders effect.

# %%
tot = {x: smf.ols(f"Revenue ~ {x}", data=cr).fit() for x in ["DeliveryTime", "Satisfaction"]}
ord_on = {x: smf.ols(f"Orders ~ {x}", data=cr).fit() for x in ["DeliveryTime", "Satisfaction"]}
rec = pd.DataFrame({
    "Revenue change": [b.Orders, -5 * tot["DeliveryTime"].params.DeliveryTime, 0.5 * tot["Satisfaction"].params.Satisfaction],
    "Orders change": [1, -5 * ord_on["DeliveryTime"].params.DeliveryTime, 0.5 * ord_on["Satisfaction"].params.Satisfaction],
    "Simple-regression R²": [fit_orders.rsquared, tot["DeliveryTime"].rsquared, tot["Satisfaction"].rsquared]},
    index=["+1 order per customer (multiple regression)", "−5 min delivery time (total association)",
           "+0.5 satisfaction point (total association)"])
display(rec.round(3))
base_rev = cr.Revenue.mean()

# %% tags=["narrative"]
d5 = rec.iloc[1, 0]; s05 = rec.iloc[2, 0]
md(f"""1. **Improving revenue: grow order frequency.** Orders are the one clearly significant driver. Each
   extra monthly order is worth about **{usd(b.Orders, 2)}** per customer, or {pct(b.Orders / base_rev)} of the average
   customer's {usd(base_rev, 2)}. Levers: subscription or free-delivery passes, bundles, and reorder reminders.
2. **Reducing delivery times.** Customers whose deliveries are 5 minutes faster place about
   {rec.iloc[1, 1]:.1f} more orders and bring in about **{usd(d5, 2)}** more revenue a month ({pct(d5 / base_rev)} of average).
   Delivery time is the most actionable lever because it drives both satisfaction and order frequency. Start with
   the slowest deliveries: {int((cr.DeliveryTime > 40).sum())} of {len(cr)} customers wait over 40 minutes, and they are the lowest-revenue customers.
3. **Improving satisfaction.** Half a point of satisfaction goes with about {rec.iloc[2, 1]:.1f} more orders and
   **{usd(s05, 2)}** more revenue a month. Order accuracy, live tracking and proactive delay credits support it.

*Caveat:* with 15 customers and strongly correlated predictors these are associations, not causal effects.
An A/B test (for example, priority dispatch for a random group of customers) would show whether faster
delivery *causes* more orders.""")
KPI.update(b_orders=b.Orders, p_orders=fit.pvalues.Orders, p_sat=fit.pvalues.Satisfaction, p_dt=fit.pvalues.DeliveryTime,
           r2=fit.rsquared, r2_orders=fit_orders.rsquared, n_cust=len(cr), vif_max=vif.max(), vif_min=vif.min(),
           joint_p=jp, rev_dt5=d5, orders_dt5=rec.iloc[1, 1], rev_sat05=s05, base_rev=base_rev)

# %% [markdown]
# ---
# ## 4. Taylor Series Revenue Forecasting
#
# ### Step 1: Choosing the growth function
#
# To test forecasts honestly, the models are fitted on the first 9 months and the **last 3 months
# are held out**. Four functional forms are compared.

# %%
mr_raw = load("monthly")
mr = pd.DataFrame({"Revenue": pick(mr_raw, "Revenue", "MonthlyRevenue", "TotalRevenue").astype(float)})
mr["t"] = np.arange(1, len(mr) + 1)
H = max(3, min(6, len(mr) // 4))
train, test = mr.iloc[:-H], mr.iloc[-H:]
t0 = int(train.t.max())

expf = lambda t, a, b: a * np.exp(b * t)


def fit_exp(df):
    c = np.polyfit(df.t, np.log(df.Revenue), 1)                    # log-linear start values
    (a, b_), cov = optimize.curve_fit(expf, df.t, df.Revenue, p0=[np.exp(c[1]), c[0]])
    return a, b_, cov


a_hat, b_hat, cov_ab = fit_exp(train)
models = {
    "Linear":      (2, lambda t, c=np.polyfit(train.t, train.Revenue, 1): np.polyval(c, t)),
    "Quadratic":   (3, lambda t, c=np.polyfit(train.t, train.Revenue, 2): np.polyval(c, t)),
    "Logarithmic": (2, lambda t, c=np.polyfit(np.log(train.t), train.Revenue, 1): np.polyval(c, np.log(t))),
    "Exponential": (2, lambda t: expf(t, a_hat, b_hat)),
}
rmse = lambda y, f: float(np.sqrt(np.mean((np.asarray(y) - np.asarray(f)) ** 2)))
n_tr = len(train)
cmp = pd.DataFrame({name: {
    "Parameters": k,
    "Train RMSE": rmse(train.Revenue, f(train.t.values)),
    "AIC": n_tr * np.log(np.mean((train.Revenue - f(train.t.values)) ** 2)) + 2 * (k + 1),
    "Holdout RMSE": rmse(test.Revenue, f(test.t.values)),
    "Holdout MAPE": float(np.mean(np.abs(test.Revenue - f(test.t.values)) / test.Revenue))}
    for name, (k, f) in models.items()}).T.astype(float)
display(cmp.style.format({"Parameters": "{:.0f}", "Train RMSE": "{:,.0f}", "AIC": "{:.1f}",
                          "Holdout RMSE": "{:,.0f}", "Holdout MAPE": "{:.2%}"}))
diffs = np.diff(mr.Revenue)
display(pd.DataFrame({"Month-over-month change ($)": diffs, "Growth rate": diffs / mr.Revenue.values[:-1]},
                     index=pd.Index(mr.t.values[1:], name="Month")).T.style.format("{:,.3f}"))

# %%
fig, ax = plt.subplots(figsize=(8.5, 4))
tg = np.linspace(1, mr.t.max() + 3, 300)
ax.scatter(mr.t, mr.Revenue, color="k", s=20, zorder=3, label="Actual")
for (name, (_, f)), c in zip(models.items(), ["#999999", "#7570b3", "#e6ab02", "#c0392b"]):
    ax.plot(tg, f(tg), color=c, lw=1.8, label=name)
ax.axvline(t0 + .5, ls=":", color="k"); ax.text(t0 + .6, mr.Revenue.min(), "holdout →", fontsize=8)
ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
ax.set(title="Candidate growth functions (fitted on months 1–%d)" % t0, xlabel="Month", ylabel="Monthly revenue")
ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(.5, -.15))
savefig(fig, "p3_candidates")

# %% tags=["narrative"]
md(f"""**Choice: exponential growth, R(t) = a·e<sup>bt</sup>**, with â = {usd(a_hat)} and b̂ = {b_hat:.5f}
(SE {np.sqrt(cov_ab[1, 1]):.5f}).

* *The data grow by a roughly constant percentage.* Month-over-month growth stays between
  {pct((diffs / mr.Revenue.values[:-1]).min())} and {pct((diffs / mr.Revenue.values[:-1]).max())}, while the dollar increments
  rise from {usd(diffs[0])} to {usd(diffs[-1])}. A constant *percentage* rate with growing *dollar* increments is
  exactly the signature of exponential growth. The fitted rate is **{pct(np.exp(b_hat) - 1, 2)} per month**
  (about {pct(np.exp(12 * b_hat) - 1, 0)} a year), a number the CFO can read directly.
* *Statistics:* exponential beats linear on the holdout (MAPE {pct(cmp.loc['Exponential', 'Holdout MAPE'], 2)} vs
  {pct(cmp.loc['Linear', 'Holdout MAPE'], 2)}), so curvature matters. Logarithmic is clearly wrong: it implies slowing
  growth ({pct(cmp.loc['Logarithmic', 'Holdout MAPE'], 1)} MAPE). The quadratic scores
  {"lower" if cmp.loc['Quadratic', 'Holdout MAPE'] < cmp.loc['Exponential', 'Holdout MAPE'] else "higher"} on this 3-month holdout
  ({pct(cmp.loc['Quadratic', 'Holdout MAPE'], 2)}), but it uses an extra parameter, has no business interpretation, and a
  3-point holdout cannot separate the two reliably. Its second-order Taylor polynomial is also the quadratic
  itself, which would make the approximation exercise trivial.
* *Taylor-friendly:* every derivative is closed-form: R⁽ⁿ⁾(t) = a·bⁿ·e<sup>bt</sup>.""")

# %% [markdown]
# ### Steps 2–3: First- and second-order Taylor approximations
#
# Expand about the **last training month $t_0$**:
#
# $$R(t)\approx\underbrace{R(t_0)+R'(t_0)(t-t_0)}_{T_1(t)}+\tfrac12R''(t_0)(t-t_0)^2 = T_2(t)$$
#
# with $R(t_0)=ae^{bt_0}$, $R'(t_0)=ab\,e^{bt_0}$, $R''(t_0)=ab^2e^{bt_0}$.


# %%
def taylor(a, b_, t0):
    R0, R1, R2 = a * np.exp(b_ * t0), a * b_ * np.exp(b_ * t0), a * b_ ** 2 * np.exp(b_ * t0)
    return (R0, R1, R2, lambda t: R0 + R1 * (t - t0),
            lambda t: R0 + R1 * (t - t0) + .5 * R2 * (t - t0) ** 2)


R0, R1, R2, T1, T2 = taylor(a_hat, b_hat, t0)
Rf = lambda t: expf(t, a_hat, b_hat)
display(pd.Series({"t0 (month)": t0, "R(t0)": R0, "R'(t0)  $/month": R1, "R''(t0) $/month²": R2}).round(2).to_frame("Value"))

# %% tags=["narrative"]
md(f"""* **First order:** T₁(t) = {usd(R0)} + {usd(R1)}·(t − {t0}). At month {t0}, revenue is growing by about
  **{usd(R1)} per month**.
* **Second order:** T₂(t) = T₁(t) + {usd(R2 / 2, 2)}·(t − {t0})². The positive second derivative
  ({usd(R2, 2)}/month²) means growth is *accelerating*, so the straight-line T₁ will increasingly **under-predict**.""")

# %% [markdown]
# ### Step 4: Comparison with actual revenue

# %%
h = test.t.values - t0
fc = pd.DataFrame({"Month": test.t.values, "h": h, "Actual": test.Revenue.values,
                   "Exponential": Rf(test.t.values), "Taylor-1": T1(test.t.values), "Taylor-2": T2(test.t.values)})
fc["T1 − Exp"] = fc["Taylor-1"] - fc["Exponential"]
fc["T2 − Exp"] = fc["Taylor-2"] - fc["Exponential"]
fc["Lagrange bound |R₁|"] = .5 * R2 * np.exp(b_hat * h) * h ** 2   # max|R''| on [t0,t]·h²/2
display(fc.round(0))
mape = lambda f: float(np.mean(np.abs(fc.Actual - f) / fc.Actual))
acc = pd.DataFrame({"RMSE": [rmse(fc.Actual, fc[c]) for c in ["Exponential", "Taylor-1", "Taylor-2"]],
                    "MAPE": [pct(mape(fc[c]), 2) for c in ["Exponential", "Taylor-1", "Taylor-2"]]},
                   index=["Exponential model", "1st-order Taylor", "2nd-order Taylor"])
acc.round(0)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axes[0]
tt = np.linspace(1, mr.t.max() + 3, 400)
ax.axvspan(t0, mr.t.max(), color="steelblue", alpha=.08)
ax.plot(tt, Rf(tt), "k", lw=2, label="Exponential fit R(t)")
ax.plot(tt, T1(tt), "--", color="#d95f02", lw=2, label="1st-order Taylor T₁")
ax.plot(tt, T2(tt), "-.", color="#2171b5", lw=2, label="2nd-order Taylor T₂")
ax.scatter(train.t, train.Revenue, color="k", s=22, zorder=3, label="Actual (fit)")
ax.scatter(test.t, test.Revenue, facecolor="white", edgecolor="k", s=36, zorder=3, label="Actual (holdout)")
ax.axvline(t0, ls=":", color="k")
ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
ax.set(title=f"Taylor approximations about t₀ = {t0}", xlabel="Month", ylabel="Monthly revenue")
ax.legend(frameon=False, fontsize=8)
ax = axes[1]
hh = np.arange(-8, 13)
ax.plot(hh, np.abs(T1(t0 + hh) - Rf(t0 + hh)) / Rf(t0 + hh), "o-", color="#d95f02", ms=4, label="1st-order")
ax.plot(hh, np.abs(T2(t0 + hh) - Rf(t0 + hh)) / Rf(t0 + hh), "s-", color="#2171b5", ms=4, label="2nd-order")
ax.axvspan(0, H, color="steelblue", alpha=.08)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1, decimals=0))
ax.set(title="Approximation error grows with distance from t₀", xlabel="Months from t₀", ylabel="Relative error vs R(t)")
ax.legend(frameon=False)
fig.tight_layout(); savefig(fig, "p3_taylor")

# %% tags=["narrative"]
md(f"""**Comparison.** Over the {H}-month holdout, T₂ is almost indistinguishable from the exponential model
(maximum deviation {pct(np.max(np.abs(fc['T2 − Exp']) / fc.Exponential), 3)}), while T₁ falls below it by up to
{pct(np.max(np.abs(fc['T1 − Exp']) / fc.Exponential), 2)}. Every T₁ gap stays inside its Lagrange remainder bound.
Against **actual** revenue the MAPEs are: exponential {acc.MAPE.iloc[0]}, T₁ {acc.MAPE.iloc[1]}, T₂ {acc.MAPE.iloc[2]}.
Actual revenue grew slightly faster than the fitted curve, so every forecast is a little low, and T₁ (which
ignores acceleration) is lowest. The right-hand panel shows the key property of Taylor polynomials: the error is
tiny near t₀ and grows like |t − t₀|² for T₁ and |t − t₀|³ for T₂, in both directions. Twelve months
past t₀, T₁ is off by {pct(abs(T1(t0 + 12) - Rf(t0 + 12)) / Rf(t0 + 12), 1)} and T₂ by {pct(abs(T2(t0 + 12) - Rf(t0 + 12)) / Rf(t0 + 12), 1)}.""")

# %% [markdown]
# **Forward forecast for the CFO.** The validated method is now refitted on all 12 months and
# re-anchored at the latest month to forecast the next quarter.

# %%
a_all, b_all, _ = fit_exp(mr)
tN = int(mr.t.max())
R0n, R1n, R2n, T1n, T2n = taylor(a_all, b_all, tN)
fut = np.arange(tN + 1, tN + 4)
fwd = pd.DataFrame({"Month": fut, "Exponential": expf(fut, a_all, b_all), "Taylor-1": T1n(fut), "Taylor-2": T2n(fut)})
display(fwd.round(0))
md(f"Refitted on all 12 months: growth **{pct(np.exp(b_all) - 1, 2)} per month**. At month {tN}, revenue is rising by "
   f"{usd(R1n)} per month (R′) and accelerating by {usd(R2n, 2)} per month² (R″). The second-order Taylor forecast for "
   f"month {tN + 3} is **{usd(fwd['Taylor-2'].iloc[-1])}**.")

# %% [markdown]
# ### Step 5: When approximations help, and their limits
#
# **Useful when:**
# * **The horizon is short (1–3 months).** The error is negligible, and $T_1$ gives an easy-to-explain
#   run-rate: "revenue is rising by about \$X per month."
# * **Quick sensitivity is needed.** $R'$ and $R''$ are revenue's velocity and acceleration. Finance can
#   apply them in a spreadsheet without re-fitting a model.
# * **The underlying model is complex.** Taylor expansion turns any smooth model into a simple polynomial for
#   budgets, scenario tools or optimizers. The quadratic profit model in Section 5 is itself a second-order
#   approximation of an unknown profit function.
#
# **Limitations in business forecasting:**
# * **Local only.** The error grows like $(t-t_0)^{n+1}$, so these approximations do not suit annual plans.
# * **No better than the base model.** Taylor terms copy the fitted curve, not reality. Structural breaks
#   (new competitors, market saturation, regulation) and seasonality are invisible to them, and exponential
#   growth cannot continue indefinitely.
# * **Very little history.** Twelve monthly points cannot reveal seasonality or a slowdown.
# * **No uncertainty.** These are point forecasts without prediction intervals. Pair them with a statistical
#   time-series model (ETS/ARIMA) once more history is available.
# * **Anchor sensitivity.** If $t_0$ is an unusual month, the anomaly carries into every forecast, so
#   re-anchor each month.

# %%
KPI.update(growth_m=np.exp(b_hat) - 1, growth_all=np.exp(b_all) - 1, growth_y=np.exp(12 * b_all) - 1,
           R1=R1n, R2=R2n, tN=tN, fwd_T2=fwd["Taylor-2"].tolist(), fwd_T1=fwd["Taylor-1"].tolist(),
           mape_exp=acc.MAPE.iloc[0], mape_t1=acc.MAPE.iloc[1], mape_t2=acc.MAPE.iloc[2], H=H,
           t1_err12=abs(T1(t0 + 12) - Rf(t0 + 12)) / Rf(t0 + 12))

# %% [markdown]
# ---
# ## 5. Multivariable Optimization of Delivery Operations
#
# ### Step 1: Profit variable

# %%
op_raw = load("operations")
op = pd.DataFrame({"Drivers": pick(op_raw, "Drivers", "NumDrivers"),
                   "Vehicles": pick(op_raw, "Vehicles", "NumVehicles"),
                   "Zones": pick(op_raw, "Zones", "ZonesServed", "ServiceZones", "NumZones"),
                   "Revenue": pick(op_raw, "Revenue", "DailyRevenue", "TotalRevenue"),
                   "Cost": pick(op_raw, "Cost", "DailyCost", "OperatingCost", "TotalCost")}).dropna().astype(float)
op["Profit"] = op.Revenue - op.Cost          # Profit = Revenue − Cost (daily)
op["Margin"] = op.Profit / op.Revenue
op.round(3)

# %%
IN = ["Drivers", "Vehicles", "Zones"]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
axes[0].plot(op.Drivers, op.Revenue, "o-", label="Revenue", color="#2171b5")
axes[0].plot(op.Drivers, op.Cost, "s-", label="Cost", color="#d95f02")
axes[0].set(title="Revenue and cost by fleet size", xlabel="Drivers", ylabel="$ per day"); axes[0].legend(frameon=False)
axes[1].plot(op.Drivers, op.Profit, "o-", color="#1b9e77")
axes[1].set(title="Profit = Revenue − Cost", xlabel="Drivers", ylabel="Profit ($ per day)")
axes[2].scatter(op.Drivers, op.Vehicles, label="Vehicles", color="#7570b3")
axes[2].scatter(op.Drivers, op.Zones, label="Zones", color="#e6ab02")
axes[2].set(title="Inputs move together", xlabel="Drivers", ylabel="Units"); axes[2].legend(frameon=False)
for ax in axes[:2]:
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
fig.tight_layout(); savefig(fig, "p4_eda")
display(op[IN].corr().round(4))

# %% tags=["narrative"]
imax = int(op.Profit.idxmax())
md(f"""**What the data show.** Across the {len(op)} operating snapshots, revenue rises with scale but at a
**decreasing rate**, while cost rises roughly in a straight line. Profit therefore climbs from
{usd(op.Profit.iloc[0])} at {op.Drivers.iloc[0]:.0f} drivers to a plateau of about {usd(op.Profit.max())} at
{op.Drivers[op.Profit == op.Profit.max()].min():.0f}–{op.Drivers[op.Profit == op.Profit.max()].max():.0f} drivers, then **falls** to
{usd(op.Profit.iloc[-1])} at {op.Drivers.iloc[-1]:.0f} drivers. The profit margin shrinks from {pct(op.Margin.iloc[0])} to
{pct(op.Margin.iloc[-1])}. Diminishing returns are visible before any model is fitted.

Drivers, vehicles and zones **scale together** (pairwise correlations ≥ {op[IN].corr().values[np.triu_indices(3, 1)].min():.3f}).
QuickDash has grown along a fixed operating mix of about {np.polyfit(op.Drivers, op.Vehicles, 1)[0]:.2f} vehicles and
{np.polyfit(op.Drivers, op.Zones, 1)[0]:.2f} zones per driver. This shapes what the models can and cannot tell us.""")

# %% [markdown]
# ### Step 2: Multivariate model
#
# **Model A (linear, as specified):**
# $\text{Profit}=\beta_0+\beta_1\text{Drivers}+\beta_2\text{Vehicles}+\beta_3\text{Zones}+\varepsilon$

# %%
mA = smf.ols("Profit ~ Drivers + Vehicles + Zones", data=op).fit()
print(mA.summary().tables[1]); print(f"R² = {mA.rsquared:.4f}   adj. R² = {mA.rsquared_adj:.4f}   F-test p = {mA.f_pvalue:.4f}")
XcA = sm.add_constant(op[IN])
vifA = pd.Series([variance_inflation_factor(XcA.values, i) for i in range(1, 4)], index=IN)
display(vifA.round(1).to_frame("VIF"))

# %% [markdown]
# Model A has two problems. **(1) Extreme multicollinearity:** VIFs are in the hundreds to
# thousands, so each partial effect has a huge standard error and an unreliable sign, and no coefficient
# is individually significant. **(2) No curvature:** a linear surface has a *constant* gradient, so it can
# never have a maximum, which contradicts the profit plateau and decline in the data.
#
# **Model B** adds one curvature term to capture diminishing returns:
#
# $$\text{Profit}=\beta_0+\beta_1D+\beta_2V+\beta_3Z+\gamma D^2+\varepsilon$$
#
# With only 10 observations, a full quadratic (10 parameters) cannot be estimated, so a single squared term
# is used. Because the inputs move together, putting the curvature on drivers, vehicles or zones gives
# almost the same fit and the same optimum (checked below). Drivers is chosen because labour is
# the input managers adjust most directly.

# %%
mB = smf.ols("Profit ~ Drivers + Vehicles + Zones + I(Drivers**2)", data=op).fit()
print(mB.summary().tables[1]); print(f"R² = {mB.rsquared:.4f}   adj. R² = {mB.rsquared_adj:.4f}")
ftest = sm.stats.anova_lm(mA, mB)
display(ftest.round(4))

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
for ax, m, nm in zip(axes, [mA, mB], ["Model A (linear)", "Model B (with D²)"]):
    ax.scatter(m.fittedvalues, m.resid, s=30); ax.axhline(0, color="k", lw=.8)
    ax.set(title=f"{nm}: residuals vs fitted", xlabel="Fitted profit", ylabel="Residual")
fig.tight_layout(); savefig(fig, "p4_diag")

# %% tags=["narrative"]
md(f"""Adding D² raises adjusted R² from {mA.rsquared_adj:.3f} to **{mB.rsquared_adj:.3f}**. The partial F-test p
{fp(ftest['Pr(>F)'].iloc[1])} confirms that curvature is real. Model A's residuals bend (positive in the middle,
negative at both ends), which is the signature of a missing concave term. Model B's residuals show no pattern.
Model B is used for the gradient and optimization.""")

# %% [markdown]
# ### Step 3: Partial effects

# %%
cB = mB.params
bD, bV, bZ, gam = cB["Drivers"], cB["Vehicles"], cB["Zones"], cB["I(Drivers ** 2)"]
grad = lambda x: np.array([bD + 2 * gam * x[0], bV, bZ])     # ∇Profit for Model B
xbar = op[IN].mean().values
g_bar = grad(xbar)
pe = pd.DataFrame({"Average level": xbar, "Model A ∂Profit/∂x": mA.params[IN].values,
                   "Model A p-value": mA.pvalues[IN].values, "Model B ∂Profit/∂x at average": g_bar,
                   "Model B p-value (linear term)": mB.pvalues[IN].values}, index=IN)
pe.round(3)

# %% tags=["narrative"]
md(f"""Partial effect = change in daily profit from one more unit of an input **with the other two held fixed**.

* **Drivers:** Model B gives ∂Profit/∂D = {bD:.1f} + 2({gam:.2f})·D. At the average of {xbar[0]:.1f} drivers, one more
  driver *on its own* changes profit by **{usd(g_bar[0])}/day**: extra labour without extra vehicles or zones
  does not pay. The value of a driver falls by {usd(-2 * gam, 2)} for every driver added
  (∂²Profit/∂D² = {2 * gam:.2f}), which is diminishing returns to labour.
* **Vehicles:** about **{usd(bV)}/day** per extra vehicle (Model A: {usd(mA.params.Vehicles)}).
* **Zones:** about **{usd(bZ)}/day** per extra zone (Model A: {usd(mA.params.Zones)}).

**Interpret these with care.** The data never vary one input while holding the others fixed. Drivers, vehicles
and zones always grew together, so the individual partial effects are poorly identified: Model A's estimates
(including the negative zone effect) have very wide confidence intervals and none is significant. What the data
measure well is the effect of moving along the operating mix QuickDash actually uses. The next step therefore uses
the **directional derivative** of profit along that path.""")

# %% [markdown]
# ### Step 4: Gradient, its meaning, and the profit-maximizing point
#
# **Gradient of Model B:**
#
# $$\nabla\text{Profit}(D,V,Z)=\left(\frac{\partial P}{\partial D},\frac{\partial P}{\partial V},\frac{\partial P}{\partial Z}\right)=(\beta_1+2\gamma D,\ \beta_2,\ \beta_3)$$
#
# **Operating path.** Vehicles and zones are tied to drivers by the company's operating mix,
# $V(D)=v_0+v_1D$ and $Z(D)=z_0+z_1D$ (fitted below). Along this path the direction of change is
# $\mathbf u=(1,v_1,z_1)$: one more driver *with* the vehicles and zones that usually come with it. By the
# chain rule, the rate of change of profit along the path is the **directional derivative**
#
# $$\frac{d}{dD}\text{Profit}\big(D,V(D),Z(D)\big)=\nabla\text{Profit}\cdot\mathbf u=\beta_1+2\gamma D+\beta_2v_1+\beta_3z_1 .$$
#
# Setting it to zero gives the profit-maximizing scale
# $D^*=-\dfrac{\beta_1+\beta_2v_1+\beta_3z_1}{2\gamma}$, which is a maximum when $\gamma<0$ (second derivative $2\gamma$).
# This is the same answer the Lagrange-multiplier method gives for maximizing profit subject to the two mix
# constraints.

# %%
pathV = smf.ols("Vehicles ~ Drivers", data=op).fit(); pathZ = smf.ols("Zones ~ Drivers", data=op).fit()
v0, v1 = pathV.params; z0, z1 = pathZ.params
u = np.array([1, v1, z1])
print(f"Operating mix: V = {v0:.2f} + {v1:.3f}·D (R² = {pathV.rsquared:.3f});  Z = {z0:.2f} + {z1:.3f}·D (R² = {pathZ.rsquared:.3f})")
on_path = lambda D: np.array([D, v0 + v1 * D, z0 + z1 * D])
profitB = lambda x: float(mB.predict(pd.DataFrame([dict(zip(IN, x))])).iloc[0])
dir_deriv = lambda D: float(grad(on_path(D)) @ u)
D_star = -(bD + bV * v1 + bZ * z1) / (2 * gam)
x_star = on_path(D_star)

# numerical check of the gradient (central finite differences) at the average operating point
eps = 1e-3
num_grad = [(profitB(xbar + eps * e) - profitB(xbar - eps * e)) / (2 * eps) for e in np.eye(3)]
display(pd.DataFrame([g_bar, num_grad], index=["Analytic ∇Profit(x̄)", "Numerical (finite diff.)"], columns=IN).round(3))
Hm = np.diag([2 * gam, 0, 0])
display(Markdown("**Hessian of Model B**"), pd.DataFrame(Hm, index=IN, columns=IN))

# robustness: put the curvature on each input in turn and re-optimize along the path
rob = {}
for term in IN:
    m = smf.ols(f"Profit ~ Drivers + Vehicles + Zones + I({term}**2)", data=op).fit()
    f = lambda D, m=m: -float(m.predict(pd.DataFrame([dict(zip(IN, on_path(D)))])).iloc[0])
    o = optimize.minimize_scalar(f, bounds=(op.Drivers.min(), op.Drivers.max()), method="bounded")
    rob[f"Curvature on {term}"] = {"Adj. R²": m.rsquared_adj, "AIC": m.aic, "Optimal drivers D*": o.x,
                                   "Max profit/day": -o.fun}
display(pd.DataFrame(rob).T.round(2))

# %%
cur_D = xbar[0]
D_plan = round(D_star)                                   # whole drivers; vehicles & zones follow the mix
pts = pd.DataFrame([on_path(cur_D), x_star, on_path(D_plan)], columns=IN,
                   index=["Current average (on mix)", "Optimum D* (exact)", f"Plan: {D_plan} drivers on the mix"])
pts["Predicted profit/day"] = [profitB(x) for x in pts[IN].values]
pts["Gain vs current"] = pts["Predicted profit/day"] - pts["Predicted profit/day"].iloc[0]
pr = mB.get_prediction(pd.DataFrame([dict(zip(IN, on_path(D_plan)))])).summary_frame(alpha=.05)
display(pts.round(1))
g_star = grad(x_star)
display(pd.DataFrame({"∇Profit": [g_bar, g_star], "∇Profit · u (per driver-bundle)": [dir_deriv(cur_D), dir_deriv(D_star)]},
                     index=["At current average", "At optimum"]))

# %%
Dg = np.linspace(op.Drivers.min() - 2, op.Drivers.max() + 2, 200)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
ax = axes[0]
ax.scatter(op.Drivers, op.Profit, color="k", zorder=3, label="Observed profit")
ax.plot(Dg, [profitB(on_path(D)) for D in Dg], color="#1b9e77", lw=2.2, label="Model B along operating mix")
ax.plot(Dg, mA.params.Intercept + np.array([on_path(D) for D in Dg]) @ mA.params[IN].values, "--", color="grey",
        label="Model A (linear)")
ax.axvline(D_star, color="#c0392b", ls=":"); ax.plot(D_star, profitB(x_star), "*", color="#c0392b", ms=16, mec="k",
                                                     label=f"Optimum D* ≈ {D_star:.1f}")
ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
ax.set(title="Daily profit along the operating path", xlabel="Drivers (vehicles & zones scale with them)",
       ylabel="Profit ($/day)"); ax.legend(frameon=False, fontsize=8)
ax = axes[1]
ax.plot(Dg, [dir_deriv(D) for D in Dg], color="#2171b5", lw=2.2)
ax.axhline(0, color="k", lw=.8); ax.axvline(D_star, color="#c0392b", ls=":")
ax.fill_between(Dg, [dir_deriv(D) for D in Dg], 0, where=np.array([dir_deriv(D) for D in Dg]) > 0, alpha=.15, color="#1b9e77")
ax.fill_between(Dg, [dir_deriv(D) for D in Dg], 0, where=np.array([dir_deriv(D) for D in Dg]) < 0, alpha=.15, color="#c0392b")
ax.annotate("expand: profit rises", (op.Drivers.min() + 1, dir_deriv(op.Drivers.min()) * .5), fontsize=9, color="#1b9e77")
ax.annotate("over-expanded: profit falls", (D_star + 1, dir_deriv(op.Drivers.max()) * .6), fontsize=9, color="#c0392b")
ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
ax.set(title="Directional derivative ∇Profit·u (marginal profit of one more driver-bundle)",
       xlabel="Drivers", ylabel="$/day per extra driver")
ax.title.set_fontsize(9.5)
fig.tight_layout(); savefig(fig, "p4_path")

# %% tags=["narrative"]
gain = pts["Gain vs current"].iloc[2]
dstar_range = pd.DataFrame(rob).T["Optimal drivers D*"]
md(f"""**Gradient at today's average operation** (D = {xbar[0]:.1f}, V = {xbar[1]:.1f}, Z = {xbar[2]:.1f}):
∇Profit = ({g_bar[0]:,.1f}, {g_bar[1]:,.1f}, {g_bar[2]:,.1f}) dollars of daily profit per extra driver, vehicle and zone.

**Meaning.** Each component is a marginal profit with the other inputs fixed. The vector points in the
direction of fastest profit increase, and its length ({usd(np.linalg.norm(g_bar))}) is the rate of increase per unit
step in that direction. For QuickDash the most useful single number is the gradient's **projection onto the
operating path**, ∇Profit·u = **{usd(dir_deriv(cur_D))} per day** for each extra driver plus the
{v1:.2f} vehicles and {z1:.2f} zones that come with it. It is positive, so profit still rises as the operation scales up
from the average level. It falls by {usd(-2 * gam, 2)} per added driver and reaches **zero at D\\* ≈ {D_star:.1f}**.

**Second-order check.** The Hessian is diag({2 * gam:.2f}, 0, 0). It is negative *semi*-definite: Model B is concave
in drivers but linear in vehicles and zones, so it has **no unconstrained maximum**. Taken literally, it would say
"add vehicles and zones without limit", an extrapolation to combinations of inputs QuickDash has never run. Along the
operating path the second derivative is 2γ = {2 * gam:.2f} < 0, so D\\* is a **true maximum** of the constrained problem.

**Profit-maximizing operating conditions:** about **{round(x_star[0])} drivers, {round(x_star[1])} vehicles and
{round(x_star[2])} zones**. Predicted profit is **{usd(pr['mean'].iloc[0])}/day** (95% CI {usd(pr['mean_ci_lower'].iloc[0])}–{usd(pr['mean_ci_upper'].iloc[0])}),
{usd(gain)}/day more than at the average configuration. This matches the data: the observed profit
plateau sits at {op.Drivers[op.Profit >= op.Profit.max() - 100].min():.0f}–{op.Drivers[op.Profit >= op.Profit.max() - 100].max():.0f} drivers.
Putting the curvature on vehicles or zones instead moves D\\* only within {dstar_range.min():.1f}–{dstar_range.max():.1f},
so the conclusion is robust.""")

# %% [markdown]
# ### Step 5: Management recommendation

# %%
step = lambda D: profitB(on_path(D)) - profitB(on_path(cur_D))
mv = pd.Series({f"Scale from average ({cur_D:.1f}) to optimum ({D_plan} drivers)": step(D_plan),
                f"Scale to {op.Drivers.max():.0f} drivers (largest observed)": step(op.Drivers.max()),
                "+1 vehicle only (partial effect, indicative)": bV, "+1 zone only (partial effect, indicative)": bZ,
                f"+1 driver only at {cur_D:.0f} drivers (partial effect, indicative)": g_bar[0]},
               name="Δ profit per day")
display(mv.round(0).to_frame())
over = op.iloc[-1]

# %% tags=["narrative"]
md(f"""* **Should the company hire more drivers? Yes, up to about {round(x_star[0])}, and no further.** At the average
  operating level ({cur_D:.1f} drivers) each extra driver-bundle still adds {usd(dir_deriv(cur_D))}/day. Beyond
  ≈{D_star:.0f} drivers the directional derivative turns negative. The {over.Drivers:.0f}-driver day earned only
  {usd(over.Profit)}, below the {usd(op.Profit.max())} peak, even though revenue was higher: the extra cost outran the extra revenue.
* **Should it add vehicles? Yes, in step with drivers** (about {v1:.2f} per driver, i.e. ≈{round(x_star[1])} vehicles at the optimum).
  Model B's partial effect of {usd(bV)}/vehicle/day is positive, but the data cannot show that vehicles pay off *on their
  own*. Adding vehicles without drivers to use them is not supported by the evidence.
* **Should it expand service zones? Only modestly, to about {round(x_star[2])}.** The zone effect is the least reliable
  (Model A: {usd(mA.params.Zones)}, Model B: {usd(bZ)}, neither significant). The lowest-margin day in the data was also the
  one with the most zones ({over.Zones:.0f}). Add new zones as the fleet grows, not ahead of it.

**Bottom line:** QuickDash is near its profit-maximizing scale. Moving the average operation to
**≈{round(x_star[0])} drivers / {round(x_star[1])} vehicles / {round(x_star[2])} zones** adds about **{usd(gain)} per day**
(≈{usd(gain * 365)} a year). Expanding much beyond {op.Drivers[op.Profit >= op.Profit.max() - 100].max():.0f} drivers destroys profit. Further profit growth
should come from **efficiency** (cost per order, routing, batching), not from more capacity.

*Caveats:* 10 observations, inputs that move together, and a one-curvature-term model. To measure each input's
separate effect, QuickDash should run deliberate experiments, e.g. vary vehicles per driver across regions.""")
KPI.update(x_now=on_path(cur_D).tolist(), x_opt=[float(v) for v in np.round(x_star)], D_star=D_star,
           grad_now=g_bar.tolist(), dirderiv_now=dir_deriv(cur_D), opt_gain=gain, profit_opt=pr["mean"].iloc[0],
           profit_peak_obs=op.Profit.max(), over_D=over.Drivers, over_profit=over.Profit, over_Z=over.Zones,
           adjr2_A=mA.rsquared_adj, adjr2_B=mB.rsquared_adj, vifA_max=vifA.max(), v1=v1, z1=z1,
           bV=bV, bZ=bZ, gam=gam, plateau=[float(op.Drivers[op.Profit >= op.Profit.max() - 100].min()),
                                            float(op.Drivers[op.Profit >= op.Profit.max() - 100].max())])

# %% [markdown]
# ---
# ## 6. Executive Recommendations

# %% tags=["narrative"]
md(f"""| Area | Key finding | Recommendation | Quantified impact |
|---|---|---|---|
| **Retention** | Churned is absorbing: {pct(KPI['churn_12'])} of a new Active cohort is lost within 12 months, and long-run churn is 100%. Inactive customers churn {pct(KPI['p_inactive_churn'])}/month | Win-back for Inactive, re-engagement triggers for Occasional, loyalty for Active, plus a churned win-back program | Lifetime of a new customer {KPI['life_active']:.1f} → {KPI['life_active_combo']:.1f} months; 12-month retention {pct(KPI['ret12'])} → {pct(KPI['ret12_combo'])} |
| **Revenue** | Orders are the only significant driver ({usd(KPI['b_orders'], 2)}/order, R² = {KPI['r2']:.3f}). Delivery time and satisfaction act through orders (VIF up to {KPI['vif_max']:.0f}) | Grow order frequency with subscriptions, bundles and reminders | +1 order/customer ≈ +{usd(KPI['b_orders'], 2)}/month |
| **Delivery** | 5 minutes faster goes with ≈{KPI['orders_dt5']:.1f} more orders | Fix the slowest deliveries (> 40 min) first | ≈ +{usd(KPI['rev_dt5'], 2)}/customer/month |
| **Forecasting** | Exponential growth of {pct(KPI['growth_all'], 2)}/month; T₂ matches the model over 3 months | Use T₁/T₂ for 1–3 month run-rate; re-anchor monthly | Month {KPI['tN'] + 3} forecast ≈ {usd(KPI['fwd_T2'][-1])} |
| **Operations** | Profit peaks at ≈{KPI['x_opt'][0]:.0f} drivers / {KPI['x_opt'][1]:.0f} vehicles / {KPI['x_opt'][2]:.0f} zones; it falls beyond that | Scale drivers + vehicles together to the optimum; do not over-expand zones | +{usd(KPI['opt_gain'])}/day vs average |""")

# %%
# Save key results for the executive summary (build_reports.py)
(ROOT / "output").mkdir(exist_ok=True)
conv = lambda v: float(v) if isinstance(v, (np.floating, np.integer)) else v
with open(ROOT / "output" / "key_metrics.json", "w") as f:
    json.dump({k: conv(v) for k, v in KPI.items()}, f, indent=2)
print("Saved output/key_metrics.json")

# %% [markdown]
# ## 7. References
#
# 1. Grinstead, C. M., & Snell, J. L. (1997). *Introduction to Probability* (2nd ed.), Ch. 11: Markov Chains. American Mathematical Society.
# 2. Ross, S. M. (2019). *Introduction to Probability Models* (12th ed.). Academic Press.
# 3. James, G., Witten, D., Hastie, T., Tibshirani, R., & Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer.
# 4. Faraway, J. J. (2014). *Linear Models with R* (2nd ed.). CRC Press.
# 5. Breusch, T. S., & Pagan, A. R. (1979). A simple test for heteroscedasticity and random coefficient variation. *Econometrica*, 47(5), 1287–1294.
# 6. White, H. (1980). A heteroskedasticity-consistent covariance matrix estimator. *Econometrica*, 48(4), 817–838.
# 7. Stewart, J. (2015). *Calculus: Early Transcendentals* (8th ed.), §11.10 Taylor and Maclaurin Series; Ch. 14 Partial Derivatives. Cengage.
# 8. Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts.
# 9. Myers, R. H., Montgomery, D. C., & Anderson-Cook, C. M. (2016). *Response Surface Methodology* (4th ed.). Wiley.
# 10. Seabold, S., & Perktold, J. (2010). statsmodels: Econometric and statistical modeling with Python. *Proc. 9th Python in Science Conference*.
# 11. Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362.
# 12. Virtanen, P., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods*, 17, 261–272.
