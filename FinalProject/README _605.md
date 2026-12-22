# QuickDash Delivery Services: DATA 605 Final Project (Python)

| Deliverable | File |
|---|---|
| Python notebook (main analysis) | `QuickDash_Final_Project.ipynb` |
| Same code as a plain Python script (jupytext "percent" format) | `quickdash_analysis.py` |
| Rendered report (PDF / HTML) | `output/QuickDash_Final_Report.pdf`, `output/QuickDash_Final_Report.html` |
| Executive summary (3 pages) | `output/QuickDash_Executive_Summary.pdf` |
| Supporting code | `build_reports.py`, `assets/` |
| Figures | `figures/*.png` |

## Report structure
1. Introduction · 2. Markov Chain Analysis · 3. Regression Analysis · 4. Taylor Series Forecasting ·
5. Multivariable Optimization · 6. Executive Recommendations · 7. References

## Data
The course datasets are in `data/` (`final_customer_revenue.csv` was saved as `customer_revenue.csv`):

| File | Columns | Rows |
|---|---|---|
| `customer_states.csv` | `CurrentState, Active, Occasional, Inactive, Churned` (one-month transition counts) | 4 |
| `customer_revenue.csv` | `CustomerID, Orders, DeliveryTime, Satisfaction, MonthlyFee, Revenue` | 15 |
| `monthly_revenue.csv` | `Month, Revenue` | 12 |
| `operations.csv` | `Drivers, Vehicles, ZonesServed, DailyCost, DailyRevenue` | 10 |

## Reproduce
```bash
pip install -r requirements.txt
npm install --prefix assets        # local MathJax + needs Node.js with Playwright for PDF printing
python build_reports.py            # re-runs the notebook, rebuilds the PDFs
```
Or just open `QuickDash_Final_Project.ipynb` and Run All. Random seed: 605.
