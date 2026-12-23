# QuickDash Delivery Services: DATA 605 Final Project

**Optimizing a Food Delivery Platform Using Stochastic Modeling, Regression, and Optimization**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JDO-MSDS/DATA-605/blob/main/FinalProject/QuickDash_Final_Project.ipynb)

The project models a food delivery company's customers, revenue and operations with four
DATA 605 tools:

| Business question | Method (course week) | Dataset |
|---|---|---|
| How do customers move between activity states? | Markov chains & random walks (Wk 10) | `customer_states.csv` |
| What explains revenue? | Multiple regression (Wk 12) | `final_customer_revenue.csv` |
| Can approximations improve short-term forecasts? | Taylor series (Wk 14) | `monthly_revenue.csv` |
| How should resources be allocated to maximize profit? | Functions of several variables (Wk 15) | `operations.csv` |

## Deliverables

| Deliverable | File |
|---|---|
| Python notebook (all code, results and interpretation) | [`QuickDash_Final_Project.ipynb`](QuickDash_Final_Project.ipynb) |
| Same code as a plain Python script | [`quickdash_analysis.py`](quickdash_analysis.py) |
| Full report (PDF) | [`output/QuickDash_Final_Report.pdf`](output/QuickDash_Final_Report.pdf) |
| Executive summary (PDF, 3 pages) | [`output/QuickDash_Executive_Summary.pdf`](output/QuickDash_Executive_Summary.pdf) |
| Figures | [`figures/`](figures/) |
| Supporting code (rebuilds the PDFs) | [`build_reports.py`](build_reports.py), [`assets/`](assets/) |

## Key results

- **Retention:** Churned is an absorbing state, so long-run churn is 100%. 82.8% of a new Active cohort churns within 12 months. Inactive is the riskiest state (36% churn per month).
- **Revenue:** R² = 0.990. Orders is the only significant predictor (+$2.41 per order). Delivery time and satisfaction act through orders: the three are highly collinear (VIF up to 47).
- **Forecasting:** Revenue grows exponentially at 4.26% per month. The second-order Taylor approximation matches the model closely over a 3-month horizon.
- **Operations:** Profit peaks at about 26 drivers, 22 vehicles and 10 zones along the company's operating mix, and falls when the operation grows beyond that.

## Repository layout

```
FinalProject/
├── README.md
├── QuickDash_Final_Project.ipynb   # main notebook, saved with outputs
├── quickdash_analysis.py           # same code as a script (jupytext "percent" format)
├── requirements.txt
├── build_reports.py                # rebuilds the notebook, PDFs and Word files
├── data/                           # the four course datasets
├── figures/                        # charts produced by the notebook
├── output/                         # report and executive summary (PDF)
└── assets/                         # styling and PDF printing helper for build_reports.py
```

## Data

The notebook reads the datasets directly from this repository:

`https://raw.githubusercontent.com/JDO-MSDS/DATA-605/main/FinalProject/data/`

A local `data/` folder is used only if GitHub cannot be reached.

| File | Columns | Rows |
|---|---|---|
| `customer_states.csv` | `CurrentState, Active, Occasional, Inactive, Churned` (one-month transition counts) | 4 |
| `final_customer_revenue.csv` | `CustomerID, Orders, DeliveryTime, Satisfaction, MonthlyFee, Revenue` | 15 |
| `monthly_revenue.csv` | `Month, Revenue` | 12 |
| `operations.csv` | `Drivers, Vehicles, ZonesServed, DailyCost, DailyRevenue` | 10 |

## How to run

**In Google Colab:** click the badge at the top, then choose **Runtime → Run all**. No files need to
be uploaded.

**Locally:**
```bash
pip install -r requirements.txt
jupyter notebook QuickDash_Final_Project.ipynb
```

The random seed is 605, so the Monte Carlo simulation gives the same results on every run.

**Rebuilding the PDFs (optional)** also needs [pandoc](https://pandoc.org) and Node.js with Playwright:
```bash
npm install --prefix assets
python build_reports.py
```

## Tools

Python: pandas, NumPy, SciPy, statsmodels, matplotlib. Jupyter `nbconvert`, pandoc and headless
Chromium (Playwright) produce the PDFs.
