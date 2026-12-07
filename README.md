# Profitability Decision Support (Streamlit)

An interactive web app that helps managers understand **why strong sales are not turning into profit**, test
interventions, and find realistic routes to a profit or margin target.

The app works on **any compatible orders CSV uploaded by the user**. No dataset is included in this repository,
and no particular cities, products, campaigns, dates or findings are hard-coded. Every figure and insight is
computed from the uploaded file.

> **Privacy:** this is a public classroom application. Do not upload confidential or personal data.
> Uploaded files are processed in server memory for the uploading browser session only. They are not written to
> disk, cached across sessions, logged or sent to external services. Data is discarded when the file is removed or
> replaced, or when the session ends.

## What the app does

| Tab | Purpose |
|---|---|
| **Overview** | Gross and net sales, contribution profit, margin, return rate, discount, delivery and rating KPIs; a profit bridge from gross sales to profit; and a trend over time. |
| **Profit drivers** | Ranks the factors that separate profitable from unprofitable orders, with margin by category, product, campaign, channel, city, discount band, delivery timeliness, time of day, day of week and list-price band. Includes an hour-of-day profile, a two-way heatmap and the loss-making combinations. |
| **Customers & delivery** | Return reasons and the profit lost to them, return rates, on-time delivery, delay versus returns and ratings, and rating distribution. |
| **Management insights** | Plain-language findings generated from the filtered data. |
| **What-if scenarios** | Interactive levers: discount cap (all orders or selected campaigns or categories), returns avoided (by reason), recovery value of returned goods, and product, delivery and return-handling cost reductions, plus a one-off implementation cost. Shows a step-by-step profit bridge, sensitivity analysis and side-by-side comparison of saved scenarios. |
| **Goal seek** | Enter a target profit or margin and the limits you can accept. The app finds the smallest change that meets the target, or reports whether the target is **proven unattainable** within those limits or simply **not found** by the search. |
| **Action plan** | Estimates and ranks each intervention at a level you set, with your own ease and confidence scores. Shows the combined effect and the interaction (overlap) between interventions. |
| **Definitions & data** | Measure definitions, assumptions, profit reconciliation, data-quality log and column mapping. |

Sidebar filters (date range, category, product, campaign, channel, city) update every tab, including scenarios
and goal seeking.

## Input data

**Required columns:** `Units`, `Gross_Sales_INR`, `Net_Sales_INR`, `Unit_Cost_INR`, `Delivery_Cost_INR`,
`Return_Handling_Cost_INR`, `Returned` (Yes/No).

**Optional columns (each unlocks more analysis):** `Order_ID`, `Order_Date`, `Order_Hour`, `City`, `Category`,
`Product`, `Sales_Channel`, `Campaign`, `List_Price_INR`, `Discount_Pct`, `Delivery_Distance_km`,
`Promised_Delivery_Hours`, `Actual_Delivery_Hours`, `Return_Reason`, `Customer_Rating`,
`Contribution_Profit_INR`. A file's own profit column is used only to reconcile against the app's calculation.

Column names are matched ignoring case, spaces and underscores, and the `_INR` suffix is optional. The file can
have any name and must be a comma-separated CSV of no more than 50 MB.

### Data cleaning (the original file is never modified)

- Exact duplicate rows are removed.
- Text values are trimmed, and spellings that differ only by case are merged.
- Values that look like alternative names for the same thing (for example an old and an official city name)
  are detected from the data and shown in the sidebar. They are merged **only if the user ticks them**; no names
  are built into the code.
- Rows are removed if they have a non-numeric or missing financial value, non-positive units, negative amounts,
  net sales above gross sales, or an unrecognised `Returned` value.
- Ratings outside 1–5 are treated as missing. Unrated orders are excluded from rating averages, not counted as
  zero.
- A missing or invalid discount % is derived from gross and net sales.
- Every action is listed, with row counts, in **Definitions & data → Data quality**.

## Financial measures

| Measure | Calculation |
|---|---|
| Net sales | Σ Net_Sales_INR (after discount, before returns) |
| Discounts | Gross sales − Net sales |
| Refunds | Net sales of returned orders (assumed fully refunded) |
| Retained revenue | Net sales − Refunds |
| Product cost | Σ Units × Unit_Cost_INR, on all orders (returned goods are assumed not to be resold) |
| Contribution profit | Retained revenue − Product cost − Delivery cost − Return handling cost |
| **Profit margin** | **Contribution profit ÷ Net sales** (denominator: net sales after discount, before returns) |
| Return rate | Returned orders ÷ Orders |

Each cost is deducted once. Discounts and refunds are already excluded from retained revenue, so they are not
deducted again. For the supplied dataset this reproduces the file's `Contribution_Profit_INR` exactly in every
row.

### Scenario model

Each lever changes one term of the order-level profit equation, using expected values:

`profit = w × [(1 − p) × net − cost × (1 − p × recovery) − delivery − handling]`

- `w` is the chance the order still happens after a discount cut. It comes from a **user-set volume-loss
  assumption**, not from the data.
- `p` is the chance the order is returned.
- With no changes set, the model reproduces the actual results exactly.
- Levers interact, for example an avoided return is valued at the capped price. The scenario bridge adds levers
  one at a time, so interactions are never double-counted.
- Results are hypothetical estimates, not forecasts or guarantees. Historical associations, such as late
  delivery going with more returns, are not treated as causal.

## Run locally

Requires **Python 3.13** (3.11–3.12 should also work); it was developed and tested on 3.13.

```bash
# Windows
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py

# macOS / Linux
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open http://localhost:8501 and upload your orders CSV in the sidebar.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub. The `.gitignore` keeps datasets, `.venv/` and secrets out of the
   repository.
2. Go to https://share.streamlit.io, choose **Create app → Deploy a public app from GitHub**, and pick this
   repository, the `main` branch and `app.py` as the main file.
3. Under **Advanced settings**, set **Python version to 3.13** (recorded in `.python-version`). No secrets are
   needed.
4. Click **Deploy**. Then open the app and upload the dataset through the sidebar.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface (main file) |
| `analytics.py` | Data validation, cleaning, measures, scenario model, goal seek and insights. Pure Python with no I/O. |
| `requirements.txt` | Pinned dependencies (Streamlit, pandas, NumPy, Plotly) |
| `.streamlit/config.toml` | 50 MB upload limit, usage statistics disabled, error details limited |
| `.python-version` | Python version used (3.13) |
