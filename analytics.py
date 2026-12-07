"""Analytics engine for the profitability decision-support app.

Everything here is pure computation on in-memory pandas objects:
no Streamlit, no disk writes, no network access. All findings are computed
from the data passed in; nothing about particular cities, products, campaigns
or dates is hard-coded.
"""
from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass, field, fields, replace

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

REQUIRED_COLUMNS = {
    "Units": "Number of units in the order",
    "Gross_Sales_INR": "Order value at list price (Units x List Price), before discount",
    "Net_Sales_INR": "Order value after discount, before returns",
    "Unit_Cost_INR": "Product cost per unit",
    "Delivery_Cost_INR": "Outbound delivery cost of the order",
    "Return_Handling_Cost_INR": "Cost of processing a return (0 if not returned)",
    "Returned": "Whether the order was returned (Yes/No)",
}

OPTIONAL_COLUMNS = {
    "Order_ID": "Order identifier",
    "Order_Date": "Order date",
    "Order_Hour": "Hour of day the order was placed",
    "City": "Delivery city",
    "Category": "Product category",
    "Product": "Product name",
    "Sales_Channel": "Sales channel",
    "Campaign": "Marketing campaign",
    "List_Price_INR": "List price per unit",
    "Discount_Pct": "Discount percentage (derived from sales if absent)",
    "Delivery_Distance_km": "Delivery distance",
    "Promised_Delivery_Hours": "Promised delivery time",
    "Actual_Delivery_Hours": "Actual delivery time",
    "Return_Reason": "Reason given for the return",
    "Customer_Rating": "Customer rating (1-5)",
    "Contribution_Profit_INR": "Profit reported in the file (used only for reconciliation)",
}

DIMENSIONS = {
    "Category": "Category",
    "Product": "Product",
    "Campaign": "Campaign",
    "Sales_Channel": "Sales channel",
    "City": "City",
}

NUMERIC_REQUIRED = [c for c in REQUIRED_COLUMNS if c != "Returned"]
NUMERIC_OPTIONAL = [
    "Order_Hour", "List_Price_INR", "Discount_Pct", "Delivery_Distance_km",
    "Promised_Delivery_Hours", "Actual_Delivery_Hours", "Customer_Rating",
    "Contribution_Profit_INR",
]

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
TRUE_VALUES = {"yes", "y", "true", "t", "1", "returned"}
FALSE_VALUES = {"no", "n", "false", "f", "0", "not returned"}



class DataValidationError(Exception):
    """Raised when an uploaded file cannot be analysed. Message is user-facing."""


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


# ---------------------------------------------------------------------------
# Loading and cleaning
# ---------------------------------------------------------------------------

@dataclass
class CleanResult:
    data: pd.DataFrame
    raw_rows: int
    issues: list = field(default_factory=list)   # dicts: check, rows, action
    column_map: dict = field(default_factory=dict)
    ignored_columns: list = field(default_factory=list)
    reconciliation: dict = field(default_factory=dict)

    def has(self, col: str) -> bool:
        return col in self.data.columns


def read_csv_bytes(data: bytes) -> pd.DataFrame:
    """Parse uploaded bytes into a DataFrame with friendly errors."""
    if data is None or len(data) == 0 or not data.strip():
        raise DataValidationError("The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise DataValidationError("The file is larger than 50 MB. Please upload a smaller extract.")
    if b"\x00" in data[:4096]:
        raise DataValidationError(
            "The file does not look like a text CSV (it contains binary content). "
            "If it is an Excel workbook, save it as 'CSV (Comma delimited)' first."
        )
    last_err = None
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(data), encoding=enc, skipinitialspace=True)
            break
        except UnicodeDecodeError as e:
            last_err = e
        except pd.errors.EmptyDataError:
            raise DataValidationError("The file contains no data rows.")
        except (pd.errors.ParserError, ValueError) as e:
            raise DataValidationError(
                "The file could not be read as a comma-separated CSV "
                f"(parser message: {str(e).splitlines()[0][:160]})."
            )
    else:
        raise DataValidationError(f"Unsupported text encoding ({last_err}).")
    if df.shape[1] < 2:
        raise DataValidationError(
            "Only one column was found. The file must be comma-separated with a header row."
        )
    if len(df) == 0:
        raise DataValidationError("The file has a header row but no data rows.")
    return df


def map_columns(df: pd.DataFrame) -> tuple[dict, list]:
    """Match file columns to canonical names (case/space/underscore-insensitive;
    the '_INR' suffix is optional)."""
    lookup = {}
    for col in df.columns:
        key = _norm(col)
        if key in lookup:
            raise DataValidationError(
                f"Columns '{lookup[key]}' and '{col}' are duplicates after normalising names."
            )
        lookup[key] = col
    mapping = {}
    for canon in list(REQUIRED_COLUMNS) + list(OPTIONAL_COLUMNS):
        keys = [_norm(canon)]
        if keys[0].endswith("inr"):
            keys.append(keys[0][:-3])
        for k in keys:
            if k in lookup:
                mapping[lookup[k]] = canon
                break
    missing = [c for c in REQUIRED_COLUMNS if c not in mapping.values()]
    if missing:
        lines = "\n".join(f"- **{c}**: {REQUIRED_COLUMNS[c]}" for c in missing)
        raise DataValidationError(
            "The file is missing required column(s):\n" + lines +
            "\n\nColumn names are matched ignoring case, spaces and underscores."
        )
    ignored = [c for c in df.columns if c not in mapping]
    return mapping, ignored


def _clean_text(s: pd.Series, merge_case: bool = True) -> pd.Series:
    s = s.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    s = s.mask(s.isna() | (s == ""), "Unknown")
    if not merge_case:
        return s
    # Merge spellings that differ only by case: use the most frequent spelling.
    vc = s.value_counts().rename_axis("value").reset_index(name="n")
    vc["key"] = vc["value"].str.lower()
    canon = vc.sort_values("n", ascending=False).drop_duplicates("key").set_index("key")["value"]
    return s.str.lower().map(canon).astype("string")


def clean_data(raw: pd.DataFrame) -> CleanResult:
    mapping, ignored = map_columns(raw)
    df = raw[list(mapping)].rename(columns=mapping).copy()
    res = CleanResult(data=df, raw_rows=len(raw), column_map=mapping, ignored_columns=ignored)
    log = res.issues

    def note(check, rows, action):
        if rows:
            log.append({"Check": check, "Rows affected": int(rows), "Action taken": action})

    # Exact duplicate rows
    dup = df.duplicated()
    note("Exact duplicate rows", dup.sum(), "Removed (kept first occurrence)")
    df = df.loc[~dup].copy()

    # Text dimensions
    for col in list(DIMENSIONS) + ["Order_ID"]:
        if col in df.columns:
            before = df[col].astype("string").str.strip()
            df[col] = _clean_text(df[col], merge_case=(col != "Order_ID"))
            changed = (before.fillna("Unknown").replace("", "Unknown") != df[col]).sum()
            note(f"{col}: inconsistent spacing/capitalisation or blanks", changed,
                 "Standardised (blanks set to 'Unknown')")

    # Returned flag
    r = df["Returned"].astype("string").str.strip().str.lower()
    is_true, is_false = r.isin(TRUE_VALUES), r.isin(FALSE_VALUES)
    bad = ~(is_true | is_false)
    note("Returned: value not recognised as Yes/No", bad.sum(), "Rows removed")
    df = df.loc[~bad].copy()
    df["Returned"] = is_true[~bad].astype(bool)

    # Numeric columns
    for col in NUMERIC_REQUIRED + [c for c in NUMERIC_OPTIONAL if c in df.columns]:
        orig = df[col]
        df[col] = pd.to_numeric(orig, errors="coerce")
        nonnum = df[col].isna() & orig.notna() & (orig.astype("string").str.strip() != "")
        if col in NUMERIC_OPTIONAL:
            note(f"{col}: non-numeric values", nonnum.sum(), "Treated as missing")
    miss = df[NUMERIC_REQUIRED].isna().any(axis=1)
    note("Missing/non-numeric value in a required financial column", miss.sum(), "Rows removed")
    df = df.loc[~miss].copy()
    bad = (df["Units"] <= 0) | (df[["Gross_Sales_INR", "Net_Sales_INR", "Unit_Cost_INR",
                                    "Delivery_Cost_INR", "Return_Handling_Cost_INR"]] < 0).any(axis=1)
    note("Zero/negative units or negative amounts", bad.sum(), "Rows removed")
    df = df.loc[~bad].copy()
    bad = df["Net_Sales_INR"] > df["Gross_Sales_INR"] * 1.001 + 1
    note("Net sales greater than gross sales", bad.sum(), "Rows removed (inconsistent)")
    df = df.loc[~bad].copy()
    if len(df) == 0:
        raise DataValidationError(
            "No valid rows remain after validation. Check that financial columns are numeric "
            "and 'Returned' contains Yes/No values."
        )

    # Discount
    implied = np.where(df["Gross_Sales_INR"] > 0,
                       100 * (1 - df["Net_Sales_INR"] / df["Gross_Sales_INR"].where(df["Gross_Sales_INR"] > 0)),
                       0.0)
    if "Discount_Pct" in df.columns:
        bad = df["Discount_Pct"].isna() | (df["Discount_Pct"] < 0) | (df["Discount_Pct"] > 100)
        note("Discount_Pct missing or outside 0-100%", bad.sum(), "Replaced by discount implied by gross vs net sales")
        df.loc[bad, "Discount_Pct"] = implied[bad.to_numpy()]
        gap = (df["Discount_Pct"] - implied).abs() > 0.5
        note("Discount_Pct differs from gross-vs-net implied discount by >0.5 pp", gap.sum(),
             "Kept; Net_Sales_INR is treated as the authoritative sale value")
    else:
        df["Discount_Pct"] = implied
        log.append({"Check": "Discount_Pct column absent", "Rows affected": len(df),
                    "Action taken": "Derived as 1 - Net/Gross sales"})
    df["Discount_Pct"] = df["Discount_Pct"].clip(lower=0)

    if {"List_Price_INR"} <= set(df.columns):
        gap = (df["Units"] * df["List_Price_INR"] - df["Gross_Sales_INR"]).abs() > 1
        note("Gross sales differ from Units x List price", gap.sum(), "Kept; Gross_Sales_INR used")

    # Dates
    if "Order_Date" in df.columns:
        d = pd.to_datetime(df["Order_Date"], errors="coerce", format="ISO8601")
        if d.isna().mean() > 0.05:
            d = pd.to_datetime(df["Order_Date"], errors="coerce", format="mixed", dayfirst=True)
        note("Order_Date missing or unreadable", d.isna().sum(), "Rows kept; excluded only when a date range is applied")
        df["Order_Date"] = d.dt.normalize()
        if df["Order_Date"].isna().all():
            df = df.drop(columns="Order_Date")

    # Ratings
    if "Customer_Rating" in df.columns:
        out = df["Customer_Rating"].notna() & ~df["Customer_Rating"].between(1, 5)
        note("Customer_Rating outside 1-5", out.sum(), "Treated as missing")
        df.loc[out, "Customer_Rating"] = np.nan
        miss_r = df["Customer_Rating"].isna().sum()
        note("Customer_Rating missing (customer did not rate)", miss_r,
             "Kept; satisfaction measures use rated orders only")

    if "Order_Hour" in df.columns:
        bad_h = df["Order_Hour"].notna() & ~df["Order_Hour"].between(0, 23)
        note("Order_Hour outside 0-23", bad_h.sum(), "Treated as missing")
        df.loc[bad_h, "Order_Hour"] = np.nan

    # Delivery times
    for col in ("Promised_Delivery_Hours", "Actual_Delivery_Hours", "Delivery_Distance_km"):
        if col in df.columns:
            neg = df[col] < 0
            note(f"{col}: negative values", neg.sum(), "Treated as missing")
            df.loc[neg, col] = np.nan

    # Return consistency
    if "Return_Reason" in df.columns:
        rr = df["Return_Reason"].astype("string").str.strip()
        rr = rr.mask(rr == "", pd.NA)
        no_reason = df["Returned"] & rr.isna()
        note("Returned order without a return reason", no_reason.sum(), "Reason set to 'Unspecified'")
        reason_not_ret = ~df["Returned"] & rr.notna()
        note("Return reason given for a non-returned order", reason_not_ret.sum(), "Reason ignored")
        rr = rr.mask(no_reason, "Unspecified").mask(~df["Returned"], pd.NA)
        df["Return_Reason"] = _clean_text(rr).mask(~df["Returned"], pd.NA)
    rh_kept = (~df["Returned"]) & (df["Return_Handling_Cost_INR"] > 0)
    note("Return handling cost on a non-returned order", rh_kept.sum(), "Kept as a cost (not double-counted)")

    if "Order_ID" in df.columns:
        dupid = df["Order_ID"].duplicated(keep=False) & (df["Order_ID"] != "Unknown")
        note("Order_ID appears on more than one row", dupid.sum(), "Kept (rows treated as separate order lines)")
    else:
        df["Order_ID"] = pd.Series(np.arange(1, len(df) + 1), index=df.index).map(lambda i: f"ROW{i:06d}")

    df = add_derived(df)

    # Reconciliation against the file's own profit column
    rec = {"rows": len(df), "has_reported": "Contribution_Profit_INR" in df.columns}
    if rec["has_reported"]:
        rep = df["Contribution_Profit_INR"]
        diff = (df["profit"] - rep).abs()
        rec.update({
            "reported_total": float(rep.sum(skipna=True)),
            "computed_total": float(df["profit"].sum()),
            "mismatch_rows": int((diff > 0.05).sum()),
            "missing_reported": int(rep.isna().sum()),
            "max_abs_diff": float(diff.max(skipna=True)) if diff.notna().any() else 0.0,
        })
    res.reconciliation = rec
    res.data = df.reset_index(drop=True)
    return res


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add the order-level financial bridge. See DEFINITIONS for the logic."""
    df = df.copy()
    ret = df["Returned"].to_numpy(bool)
    df["product_cost"] = df["Units"] * df["Unit_Cost_INR"]
    df["discount_amt"] = df["Gross_Sales_INR"] - df["Net_Sales_INR"]
    df["refund"] = np.where(ret, df["Net_Sales_INR"], 0.0)
    df["retained_revenue"] = df["Net_Sales_INR"] - df["refund"]
    df["profit"] = (df["retained_revenue"] - df["product_cost"]
                    - df["Delivery_Cost_INR"] - df["Return_Handling_Cost_INR"])
    df["loss_order"] = df["profit"] < 0
    if {"Promised_Delivery_Hours", "Actual_Delivery_Hours"} <= set(df.columns):
        df["delay_hours"] = df["Actual_Delivery_Hours"] - df["Promised_Delivery_Hours"]
        df["late"] = (df["delay_hours"] > 0).astype("boolean").mask(df["delay_hours"].isna(), pd.NA)
    return df


def load_and_clean(data: bytes) -> CleanResult:
    return clean_data(read_csv_bytes(data))


def suggest_merges(df: pd.DataFrame, cols=None, threshold: float = 0.6,
                   max_minority_share: float = 0.25) -> list[dict]:
    """Flag pairs of values in the same column whose names look alike (possible
    alternative spellings, e.g. an old and a new city name). Purely data-driven:
    no names are built in. Suggestions are only applied if the user confirms."""
    import difflib
    out = []
    for col in cols or [c for c in DIMENSIONS if c in df.columns]:
        counts = df[col].value_counts()
        names = [v for v in counts.index if v != "Unknown"]
        if len(names) > 300:
            continue
        keys = {v: _norm(v) for v in names}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                ka, kb = keys[a], keys[b]
                if min(len(ka), len(kb)) < 4:
                    continue
                r = difflib.SequenceMatcher(None, ka, kb).ratio()
                keep, merge = (a, b) if counts[a] >= counts[b] else (b, a)
                # An alternative spelling is normally a minority variant of the main name;
                # two large similar-looking values (e.g. sharing a suffix) are usually distinct.
                if r >= threshold and counts[merge] <= max_minority_share * counts[keep]:
                    out.append({"column": col, "keep": str(keep), "merge": str(merge),
                                "keep_rows": int(counts[keep]), "merge_rows": int(counts[merge]),
                                "similarity": round(r, 2)})
    return out


def apply_merges(df: pd.DataFrame, merges: list[tuple]) -> tuple[pd.DataFrame, int]:
    """Apply user-confirmed (column, value_to_merge, keep_value) merges. Returns a new frame."""
    if not merges:
        return df, 0
    df = df.copy()
    n = 0
    for col, src, dst in merges:
        m = df[col] == src
        n += int(m.sum())
        df.loc[m, col] = dst
    return df, n


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------

DEFINITIONS = [
    ("Gross sales", "Σ Gross_Sales_INR", "Units × list price, before any discount."),
    ("Discounts", "Gross sales − Net sales", "Value given away through price reductions."),
    ("Net sales", "Σ Net_Sales_INR", "Value of all orders after discount, before returns. "
                                       "This is the 'sales' figure and the profit-margin denominator."),
    ("Refunds (returns)", "Σ Net sales of returned orders", "Returned orders are assumed fully refunded."),
    ("Retained revenue", "Net sales − Refunds", "Revenue actually kept."),
    ("Product cost", "Σ Units × Unit_Cost_INR (all orders)",
     "Charged on every order, including returns: as in the source data, returned goods are assumed "
     "not to be resold (no recovery value) unless a recovery rate is set in a scenario."),
    ("Delivery cost", "Σ Delivery_Cost_INR (all orders)", "Outbound delivery is incurred whether or not the order is returned."),
    ("Return handling cost", "Σ Return_Handling_Cost_INR", "Reverse logistics/processing for returns."),
    ("Contribution profit", "Retained revenue − Product cost − Delivery cost − Return handling cost",
     "Each cost is counted once. Discounts and refunds are already excluded from retained revenue, "
     "so they are not deducted again. Fixed overheads (salaries, rent, marketing fees) are not in the data "
     "and are excluded."),
    ("Profit margin", "Contribution profit ÷ Net sales",
     "Denominator = net sales after discount and before returns."),
    ("Return rate", "Returned orders ÷ Orders", "Order-count basis. 'Value return rate' = Refunds ÷ Net sales."),
    ("Average discount", "Discounts ÷ Gross sales", "Value-weighted, not a simple average of percentages."),
    ("On-time delivery rate", "Orders with actual ≤ promised hours ÷ orders with both times recorded", ""),
    ("Average rating", "Mean Customer_Rating of rated orders", "Unrated orders are excluded, not treated as zero."),
    ("Loss-making orders", "Orders with contribution profit < 0 ÷ Orders", ""),
]


def _safe_div(a, b):
    return float(a) / float(b) if b not in (0, 0.0) and not pd.isna(b) else float("nan")


def totals(df: pd.DataFrame) -> dict:
    n = len(df)
    t = {
        "orders": n,
        "units": float(df["Units"].sum()),
        "gross": float(df["Gross_Sales_INR"].sum()),
        "discounts": float(df["discount_amt"].sum()),
        "net": float(df["Net_Sales_INR"].sum()),
        "refunds": float(df["refund"].sum()),
        "retained": float(df["retained_revenue"].sum()),
        "product_cost": float(df["product_cost"].sum()),
        "recovery": 0.0,
        "delivery": float(df["Delivery_Cost_INR"].sum()),
        "return_handling": float(df["Return_Handling_Cost_INR"].sum()),
        "fixed_cost": 0.0,
        "profit": float(df["profit"].sum()),
        "returns": float(df["Returned"].sum()),
        "loss_orders": float(df["loss_order"].sum()) if n else 0.0,
    }
    t["margin"] = _safe_div(t["profit"], t["net"])
    t["return_rate"] = _safe_div(t["returns"], n)
    t["value_return_rate"] = _safe_div(t["refunds"], t["net"])
    t["avg_discount"] = _safe_div(t["discounts"], t["gross"])
    t["loss_order_share"] = _safe_div(t["loss_orders"], n)
    t["aov"] = _safe_div(t["net"], n)
    if "late" in df.columns:
        known = df["late"].dropna()
        t["on_time_rate"] = _safe_div((~known.astype(bool)).sum(), len(known))
        t["avg_delay"] = float(df["delay_hours"].mean()) if known.size else float("nan")
    if "Customer_Rating" in df.columns:
        t["rating"] = float(df["Customer_Rating"].mean()) if df["Customer_Rating"].notna().any() else float("nan")
        t["rating_n"] = int(df["Customer_Rating"].notna().sum())
    return t


def segment_table(df: pd.DataFrame, by, min_orders: int = 1) -> pd.DataFrame:
    by = [by] if isinstance(by, str) else list(by)
    agg = dict(
        Orders=("Order_ID", "size"),
        Gross_sales=("Gross_Sales_INR", "sum"),
        Discounts=("discount_amt", "sum"),
        Net_sales=("Net_Sales_INR", "sum"),
        Refunds=("refund", "sum"),
        Product_cost=("product_cost", "sum"),
        Delivery_cost=("Delivery_Cost_INR", "sum"),
        Return_handling=("Return_Handling_Cost_INR", "sum"),
        Profit=("profit", "sum"),
        Returns=("Returned", "sum"),
        Loss_orders=("loss_order", "sum"),
    )
    if "late" in df.columns:
        agg["Late"] = ("late", lambda s: s.dropna().astype(bool).mean() if s.notna().any() else np.nan)
    if "Customer_Rating" in df.columns:
        agg["Avg_rating"] = ("Customer_Rating", "mean")
    g = df.groupby(by, observed=True, dropna=False).agg(**agg)
    g = g[g["Orders"] >= min_orders]
    g["Margin"] = g["Profit"] / g["Net_sales"].where(g["Net_sales"] != 0)
    g["Return_rate"] = g["Returns"] / g["Orders"]
    g["Avg_discount"] = g["Discounts"] / g["Gross_sales"].where(g["Gross_sales"] != 0)
    g["Share_of_net_sales"] = g["Net_sales"] / g["Net_sales"].sum() if g["Net_sales"].sum() else np.nan
    g["Share_of_profit"] = g["Profit"] / df["profit"].sum() if df["profit"].sum() else np.nan
    g["Loss_order_share"] = g["Loss_orders"] / g["Orders"]
    if "Late" in g.columns:
        g["On_time_rate"] = 1 - g["Late"]
    return g.reset_index()


def discount_bands(df: pd.DataFrame, width: int = 10) -> pd.Series:
    top = max(width, int(math.ceil(df["Discount_Pct"].max() / width) * width))
    edges = list(range(0, top + width, width))
    labels = [f"{a}–{b}%" for a, b in zip(edges[:-1], edges[1:])]
    return pd.cut(df["Discount_Pct"], edges, labels=labels, include_lowest=True)


DELAY_LABELS = ["Early by >6h", "Early/on time (≤6h early)", "Late by ≤6h", "Late by 6–12h", "Late by >12h"]


def delay_bands(df: pd.DataFrame) -> pd.Series:
    return pd.cut(df["delay_hours"], [-np.inf, -6, 0, 6, 12, np.inf], labels=DELAY_LABELS)


HOUR_LABELS = ["Night (0–5h)", "Morning (6–11h)", "Afternoon (12–17h)", "Evening (18–23h)"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def price_bands(df: pd.DataFrame, q: int = 4) -> pd.Series | None:
    """Unit list-price bands from the data's own quartiles."""
    s = df["List_Price_INR"]
    if s.notna().sum() < q or s.nunique() < 2:
        return None
    edges = np.unique(np.nanquantile(s, np.linspace(0, 1, q + 1)))
    if len(edges) < 3:
        return None
    labels = [f"₹{a:,.0f}–{b:,.0f}" for a, b in zip(edges[:-1], edges[1:])]
    return pd.cut(s, edges, labels=labels, include_lowest=True)


def with_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Add analytical groupings derived from the data (never hard-coded values)."""
    out = df.copy()
    out["Discount band"] = discount_bands(out)
    if "delay_hours" in out.columns:
        out["Delivery timeliness"] = delay_bands(out)
    if "Order_Hour" in out.columns and out["Order_Hour"].notna().any():
        out["Time of day"] = pd.cut(out["Order_Hour"], [-0.5, 5.5, 11.5, 17.5, 23.5], labels=HOUR_LABELS)
    if "Order_Date" in out.columns and out["Order_Date"].notna().any():
        out["Day of week"] = pd.Categorical(out["Order_Date"].dt.day_name(), categories=WEEKDAYS, ordered=True)
    if "List_Price_INR" in out.columns:
        pb = price_bands(out)
        if pb is not None:
            out["Price band"] = pb
    return out


BAND_DIMENSIONS = ["Discount band", "Delivery timeliness", "Time of day", "Day of week", "Price band"]


def driver_strength(df: pd.DataFrame, min_share: float = 0.02) -> pd.DataFrame:
    """For each candidate driver, how far segment margins spread and how much
    profit would change if every segment earned the overall margin (a measure of
    how much of the profit pattern the driver separates)."""
    bdf = with_bands(df)
    cands = [c for c in DIMENSIONS if c in bdf.columns] + [b for b in BAND_DIMENSIONS if b in bdf.columns]
    overall = _safe_div(bdf["profit"].sum(), bdf["Net_Sales_INR"].sum())
    rows = []
    for c in cands:
        seg = segment_table(bdf, c)
        seg = seg[seg["Orders"] >= max(1, min_share * len(bdf))]
        if len(seg) < 2:
            continue
        gap = float((seg["Profit"] - overall * seg["Net_sales"]).abs().sum()) / 2
        worst = seg.loc[seg["Margin"].idxmin()]
        best = seg.loc[seg["Margin"].idxmax()]
        rows.append({
            "Driver": DIMENSIONS.get(c, c),
            "column": c,
            "Segments": len(seg),
            "Lowest margin segment": str(worst[c]),
            "Lowest margin": worst["Margin"],
            "Highest margin segment": str(best[c]),
            "Highest margin": best["Margin"],
            "Margin spread (pp)": 100 * (best["Margin"] - worst["Margin"]),
            "Profit reallocation (₹)": gap,
        })
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values("Profit reallocation (₹)", ascending=False).reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Levers:
    """Hypothetical interventions. Default values reproduce the actual results."""
    discount_cap: float = 100.0              # maximum discount % allowed
    cap_scope_dim: str | None = None         # None = all orders
    cap_scope_values: tuple = ()
    volume_loss_per_10pp: float = 0.0        # ASSUMPTION: % of affected orders lost per 10 pp discount removed
    return_reduction: float = 0.0            # % of (in-scope) returns avoided
    return_reasons: tuple | None = None      # None = all reasons
    recovery_pct: float = 0.0                # % of product cost recovered on goods still returned
    product_cost_reduction: float = 0.0      # %
    delivery_cost_reduction: float = 0.0     # %
    return_handling_reduction: float = 0.0   # %
    fixed_cost: float = 0.0                  # ₹ one-off cost of implementing the interventions


LEVER_INFO = {
    # key: (label, unit, direction of more intervention, hard bounds)
    "discount_cap": ("Maximum discount allowed", "%", -1, (0.0, 100.0)),
    "return_reduction": ("Returns avoided", "%", +1, (0.0, 100.0)),
    "recovery_pct": ("Product cost recovered on returned goods", "%", +1, (0.0, 100.0)),
    "product_cost_reduction": ("Product cost reduction", "%", +1, (0.0, 100.0)),
    "delivery_cost_reduction": ("Delivery cost reduction", "%", +1, (0.0, 100.0)),
    "return_handling_reduction": ("Return handling cost reduction", "%", +1, (0.0, 100.0)),
}

STEP_ORDER = [
    ("Discount cap", ("discount_cap", "cap_scope_dim", "cap_scope_values", "volume_loss_per_10pp")),
    ("Fewer returns", ("return_reduction", "return_reasons")),
    ("Recovery of returned goods", ("recovery_pct",)),
    ("Product cost", ("product_cost_reduction",)),
    ("Delivery cost", ("delivery_cost_reduction",)),
    ("Return handling cost", ("return_handling_reduction",)),
    ("Implementation cost", ("fixed_cost",)),
]


def _order_arrays(df: pd.DataFrame, lv: Levers, cap_override=None, rr_override=None):
    """Order-level expected values under a scenario (vectorised)."""
    cap = lv.discount_cap if cap_override is None else cap_override
    rr = lv.return_reduction if rr_override is None else rr_override
    d = df["Discount_Pct"].to_numpy(float)
    gross = df["Gross_Sales_INR"].to_numpy(float)
    net0 = df["Net_Sales_INR"].to_numpy(float)
    ret = df["Returned"].to_numpy(bool)
    scope = cap_scope_mask(df, lv)
    capped = scope & (d > cap)
    net = np.where(capped, gross * (1 - cap / 100.0), net0)
    removed_pp = np.where(capped, d - cap, 0.0)
    w = np.clip(1 - (lv.volume_loss_per_10pp / 100.0) * removed_pp / 10.0, 0.0, 1.0)
    ret_scope = ret & return_scope_mask(df, lv)
    p = np.where(ret_scope, 1 - rr / 100.0, ret.astype(float))
    return dict(gross=gross, net=net, w=w, p=p, ret=ret, capped=capped)


def cap_scope_mask(df: pd.DataFrame, lv: Levers) -> np.ndarray:
    if lv.cap_scope_dim and lv.cap_scope_dim in df.columns:
        return df[lv.cap_scope_dim].isin(list(lv.cap_scope_values)).to_numpy()
    return np.ones(len(df), bool)


def return_scope_mask(df: pd.DataFrame, lv: Levers) -> np.ndarray:
    if lv.return_reasons is not None and "Return_Reason" in df.columns:
        return df["Return_Reason"].isin(list(lv.return_reasons)).fillna(False).to_numpy(bool)
    return np.ones(len(df), bool)


def simulate(df: pd.DataFrame, lv: Levers, per_order: bool = False):
    """Expected results under a scenario.

    For each order i (w = probability the order still happens, p = probability it is returned):
      profit_i = w * [ (1-p)*net - cost*(1 - p*q) - delivery - handling_i ]
    where handling_i = p*handling for returned orders (an avoided return incurs no handling).
    With default Levers this reproduces the actual (historical) figures exactly.
    """
    a = _order_arrays(df, lv)
    w, p, net, gross, ret = a["w"], a["p"], a["net"], a["gross"], a["ret"]
    cost = df["product_cost"].to_numpy(float) * (1 - lv.product_cost_reduction / 100.0)
    deliv = df["Delivery_Cost_INR"].to_numpy(float) * (1 - lv.delivery_cost_reduction / 100.0)
    rh0 = df["Return_Handling_Cost_INR"].to_numpy(float) * (1 - lv.return_handling_reduction / 100.0)
    rh = np.where(ret, p * rh0, rh0)
    q = lv.recovery_pct / 100.0
    recovery = p * q * cost
    profit_i = w * ((1 - p) * net - cost + recovery - deliv - rh)
    t = {
        "orders": float(w.sum()),
        "gross": float((w * gross).sum()),
        "net": float((w * net).sum()),
        "refunds": float((w * p * net).sum()),
        "product_cost": float((w * cost).sum()),
        "recovery": float((w * recovery).sum()),
        "delivery": float((w * deliv).sum()),
        "return_handling": float((w * rh).sum()),
        "fixed_cost": float(lv.fixed_cost),
        "returns": float((w * p).sum()),
    }
    t["discounts"] = t["gross"] - t["net"]
    t["retained"] = t["net"] - t["refunds"]
    t["profit"] = float(profit_i.sum()) - lv.fixed_cost
    t["margin"] = _safe_div(t["profit"], t["net"])
    t["return_rate"] = _safe_div(t["returns"], t["orders"])
    t["avg_discount"] = _safe_div(t["discounts"], t["gross"])
    t["capped_orders"] = int(a["capped"].sum())
    if per_order:
        return t, profit_i
    return t


def step_attribution(df: pd.DataFrame, lv: Levers) -> list[tuple[str, float]]:
    """Profit change from adding each lever in turn (fixed order). Each step is
    measured on top of the previous ones, so interactions are not double-counted
    and the steps sum exactly to the total change."""
    cur = Levers(volume_loss_per_10pp=lv.volume_loss_per_10pp)
    prev = simulate(df, cur)["profit"]
    out = []
    for label, names in STEP_ORDER:
        cur = replace(cur, **{n: getattr(lv, n) for n in names})
        val = simulate(df, cur)["profit"]
        out.append((label, val - prev))
        prev = val
    return out


def lever_value(lv: Levers, key: str) -> float:
    return float(getattr(lv, key))


# ---------------------------------------------------------------------------
# Goal seeking
# ---------------------------------------------------------------------------

@dataclass
class GoalSeekResult:
    status: str            # "already_met" | "found" | "proven_unattainable" | "not_found"
    message: str
    values: dict           # lever -> value at solution (or at limits)
    result: dict | None    # simulate() totals at solution / best point
    best: dict | None      # best point found by the search
    bound: float | None    # optimistic upper bound used for proof
    curve: pd.DataFrame | None = None


def _metric(t: dict, kind: str) -> float:
    return t["profit"] if kind == "profit" else t["margin"]


def _levers_at(base: Levers, moves: dict, t: float) -> Levers:
    return replace(base, **{k: lever_value(base, k) + t * (lim - lever_value(base, k)) for k, lim in moves.items()})


def upper_bound(df: pd.DataFrame, base: Levers, moves: dict, kind: str, target: float) -> float:
    """Optimistic bound on what any combination of lever values inside the limits
    can achieve. Each order is allowed to take its own most favourable lever
    values (a relaxation of the real problem, where levers apply to all orders
    at once). The per-order expression is multilinear in (net sale, return
    probability, cost factors, recovery), so its maximum lies at a corner of the
    lever box. Orders that a discount cap could cause to be lost (volume weight
    in [0, 1]) have negative contributions floored at 0; all other orders
    always occur (weight 1) and contribute their maximum as is.

    kind == "profit": returns an upper bound on profit.
    kind == "margin": returns an upper bound on Σ w_i(profit_i - target*net_i) - fixed_cost;
                      the margin target is attainable only if this is >= 0.
    """
    lo_lv = base
    hi_lv = replace(base, **moves)
    def rng(key):
        a, b = lever_value(lo_lv, key), lever_value(hi_lv, key)
        return (a, b)
    M = target if kind == "margin" else 0.0
    caps = rng("discount_cap")
    rrs = rng("return_reduction")
    nets = [_order_arrays(df, base, cap_override=c)["net"] for c in caps]
    ps = [_order_arrays(df, base, rr_override=r)["p"] for r in rrs]
    ret = df["Returned"].to_numpy(bool)
    pc0 = df["product_cost"].to_numpy(float)
    dl0 = df["Delivery_Cost_INR"].to_numpy(float)
    rh0 = df["Return_Handling_Cost_INR"].to_numpy(float)
    best = np.full(len(df), -np.inf)
    for net in nets:
        for p in ps:
            for cr in rng("product_cost_reduction"):
                cost = pc0 * (1 - cr / 100)
                for dr in rng("delivery_cost_reduction"):
                    deliv = dl0 * (1 - dr / 100)
                    for hr in rng("return_handling_reduction"):
                        rh = np.where(ret, p * rh0 * (1 - hr / 100), rh0 * (1 - hr / 100))
                        for q in rng("recovery_pct"):
                            val = (1 - p) * net - cost + p * (q / 100) * cost - deliv - rh - M * net
                            best = np.maximum(best, val)
    # Weight is monotone in the cap, so it is < 1 somewhere in range iff it is < 1 at the tightest cap.
    tight = min(caps)
    w_min = _order_arrays(df, replace(base, discount_cap=tight))["w"]
    may_be_lost = w_min < 1
    best = np.where(may_be_lost, np.maximum(best, 0), best)
    fixed = min(lo_lv.fixed_cost, hi_lv.fixed_cost)
    return float(best.sum()) - fixed


def goal_seek(df: pd.DataFrame, base: Levers, moves: dict, kind: str, target: float,
              n_grid: int = 101) -> GoalSeekResult:
    """Find the smallest proportional move from the current settings towards the
    limits (all moving levers advance together) that meets the target.

    moves: lever key -> limit value (the most intensive value management accepts).
    kind: "profit" (target in ₹) or "margin" (target as a fraction, e.g. 0.20).
    """
    def f(t):
        return simulate(df, _levers_at(base, moves, t))

    start = f(0.0)
    if _metric(start, kind) >= target:
        return GoalSeekResult("already_met", "The target is already met with the current settings.",
                              {k: lever_value(base, k) for k in moves}, start, start, None)
    ts = np.linspace(0, 1, n_grid)
    vals = []
    hit = None
    for t in ts:
        r = f(float(t))
        m = _metric(r, kind)
        vals.append(m)
        if hit is None and m >= target:
            hit = float(t)
    curve = pd.DataFrame({"intensity": ts, "metric": vals})
    for k, lim in moves.items():
        b = lever_value(base, k)
        curve[k] = b + ts * (lim - b)
    if hit is not None:
        lo, hi = max(0.0, hit - 1.0 / (n_grid - 1)), hit
        for _ in range(30):
            mid = (lo + hi) / 2
            if _metric(f(mid), kind) >= target:
                hi = mid
            else:
                lo = mid
        lv = _levers_at(base, moves, hi)
        res = simulate(df, lv)
        return GoalSeekResult("found", "A combination within the limits meets the target.",
                              {k: lever_value(lv, k) for k in moves}, res, res, None, curve)
    i_best = int(np.nanargmax(np.array(vals, dtype=float)))
    best = f(float(ts[i_best]))
    ub = upper_bound(df, base, moves, kind, target)
    if (kind == "profit" and ub < target) or (kind == "margin" and ub < 0):
        msg = ("Proven unattainable within these limits: even an optimistic upper bound, which lets every "
               "order take its most favourable allowed lever values, falls short of the target.")
        status = "proven_unattainable"
    else:
        msg = ("No solution found by the search, but unattainability is not proven: the optimistic upper "
               "bound exceeds the target, so a different (non-proportional) mix of lever values might "
               "reach it. Try the single-lever mode, other limits, or different lever combinations.")
        status = "not_found"
    return GoalSeekResult(status, msg, {k: lever_value(_levers_at(base, moves, float(ts[i_best])), k)
                                        for k in moves}, None, best, ub, curve)


# ---------------------------------------------------------------------------
# Insights (computed from the data)
# ---------------------------------------------------------------------------

def _pct(x, d=1):
    return "n/a" if x is None or pd.isna(x) else f"{100 * x:.{d}f}%"


def inr(x: float, d: int = 1) -> str:
    """Indian-style compact currency: ₹ crore / lakh."""
    if x is None or pd.isna(x):
        return "n/a"
    s = "−" if x < 0 else ""
    a = abs(x)
    if a >= 1e7:
        return f"{s}₹{a / 1e7:.{d + 1}f} Cr"
    if a >= 1e5:
        return f"{s}₹{a / 1e5:.{d}f} L"
    return f"{s}₹{a:,.0f}"


def generate_insights(df: pd.DataFrame) -> list[dict]:
    """Plain-language findings, each computed from the data supplied."""
    out = []
    T = totals(df)
    if T["orders"] == 0:
        return out
    out.append({"title": "Overall profitability",
                "text": f"Net sales of {inr(T['net'])} produced contribution profit of {inr(T['profit'])}, "
                        f"a margin of {_pct(T['margin'])} of net sales. {_pct(T['loss_order_share'])} of orders "
                        f"lost money. Discounts gave away {_pct(T['avg_discount'])} of gross sales value and "
                        f"returns reversed {_pct(T['value_return_rate'])} of net sales.",
                "kind": "info"})

    ret = df[df["Returned"]]
    if len(ret):
        ret_loss = float(ret["profit"].sum())
        kept_profit = float(df.loc[~df["Returned"], "profit"].sum())
        out.append({"title": "Returns are a major profit leak",
                    "text": f"{len(ret):,} returned orders ({_pct(T['return_rate'])} of orders) produced a combined "
                            f"loss of {inr(ret_loss)}: their product cost, delivery and handling were incurred "
                            f"without revenue. Kept orders earned {inr(kept_profit)}, so returns erased "
                            f"{_pct(-ret_loss / kept_profit if kept_profit > 0 else float('nan'))} of it.",
                    "kind": "warning" if ret_loss < -0.1 * max(kept_profit, 1) else "info"})

    bdf = with_bands(df)
    db = segment_table(bdf, "Discount band")
    db = db[db["Orders"] >= max(10, 0.005 * len(df))]
    if len(db) >= 2:
        neg = db[db["Margin"] < 0]
        if len(neg):
            first_neg = neg.index.min()
            tail = db.loc[first_neg:]
            thr = str(db.loc[first_neg, "Discount band"]).split("–")[0]
            low = bdf[bdf["Discount_Pct"] <= float(thr)]
            high = bdf[bdf["Discount_Pct"] > float(thr)]
            out.append({"title": "Deep discounts destroy profit",
                        "text": f"Orders discounted above {thr}% ({_pct(high['Net_Sales_INR'].sum() / T['net'])} of net "
                                f"sales) made a combined profit of {inr(tail['Profit'].sum())} at a margin of "
                                f"{_pct(high['profit'].sum() / high['Net_Sales_INR'].sum())}, versus "
                                f"{_pct(low['profit'].sum() / low['Net_Sales_INR'].sum())} for orders at or below {thr}%. "
                                f"Their return rate was {_pct(high['Returned'].mean())} vs {_pct(low['Returned'].mean())}.",
                        "kind": "error"})
        else:
            lo, hi = db.iloc[0], db.iloc[-1]
            out.append({"title": "Discount depth and margin",
                        "text": f"Margin falls from {_pct(lo['Margin'])} in the {lo['Discount band']} band to "
                                f"{_pct(hi['Margin'])} in the {hi['Discount band']} band.",
                        "kind": "warning"})

    for dim in ("Campaign", "Category", "Sales_Channel"):
        if dim not in df.columns or df[dim].nunique() < 2:
            continue
        s = segment_table(df, dim)
        s = s[s["Orders"] >= max(10, 0.01 * len(df))]
        if len(s) < 2:
            continue
        w, b = s.loc[s["Margin"].idxmin()], s.loc[s["Margin"].idxmax()]
        reasons = []
        if w["Avg_discount"] > T["avg_discount"] * 1.15:
            reasons.append(f"average discount {_pct(w['Avg_discount'])} vs {_pct(T['avg_discount'])} overall")
        if w["Return_rate"] > T["return_rate"] * 1.15:
            reasons.append(f"return rate {_pct(w['Return_rate'])} vs {_pct(T['return_rate'])} overall")
        cost_ratio = w["Product_cost"] / w["Net_sales"] if w["Net_sales"] else np.nan
        overall_cr = T["product_cost"] / T["net"]
        if cost_ratio > overall_cr * 1.1:
            reasons.append(f"product cost at {_pct(cost_ratio)} of net sales vs {_pct(overall_cr)} overall")
        why = (" Associated with: " + "; ".join(reasons) + ".") if reasons else ""
        out.append({"title": f"{DIMENSIONS[dim]}: widest profit gap",
                    "text": f"'{w[dim]}' has the lowest margin ({_pct(w['Margin'])}; {_pct(w['Share_of_net_sales'])} of net sales "
                            f"but {_pct(w['Share_of_profit'])} of profit), while '{b[dim]}' earns {_pct(b['Margin'])}.{why}",
                    "kind": "warning" if w["Margin"] < T["margin"] else "info"})

    if "Product" in df.columns and df["Product"].nunique() >= 3:
        s = segment_table(df, "Product")
        s = s[s["Orders"] >= max(10, 0.005 * len(df))].sort_values("Margin")
        if len(s) >= 3:
            low3 = ", ".join(f"{r.Product} ({_pct(r.Margin)})" for r in s.head(3).itertuples())
            out.append({"title": "Weakest products",
                        "text": f"Lowest-margin products: {low3}. Highest: {s.iloc[-1]['Product']} ({_pct(s.iloc[-1]['Margin'])}).",
                        "kind": "info"})

    pairs = [(a, b) for a, b in (("Campaign", "Category"), ("Campaign", "Product"), ("Category", "Sales_Channel"))
             if a in df.columns and b in df.columns]
    worst_cells = []
    for a, b in pairs:
        s = segment_table(df, [a, b])
        s = s[s["Orders"] >= max(20, 0.002 * len(df))]
        for r in s.itertuples(index=False):
            worst_cells.append((r.Profit, f"{getattr(r, a)} × {getattr(r, b)}", r.Margin, r.Orders))
    if worst_cells:
        worst_cells.sort(key=lambda x: x[0])
        losers = [c for c in worst_cells if c[0] < 0][:3]
        if losers:
            txt = "; ".join(f"{name}: {inr(p)} ({_pct(m)} margin, {int(n):,} orders)" for p, name, m, n in losers)
            out.append({"title": "Largest loss-making combinations", "text": txt, "kind": "error"})

    if "Return_Reason" in df.columns and len(ret):
        rr = ret.groupby("Return_Reason", observed=True)["profit"].agg(["size", "sum"]).sort_values("sum")
        top = rr.iloc[0]
        out.append({"title": "Costliest return reason",
                    "text": f"'{rr.index[0]}' accounts for {int(top['size']):,} returns and {inr(top['sum'])} of losses "
                            f"({_pct(top['sum'] / rr['sum'].sum())} of all return losses).",
                    "kind": "info"})
        if "Category" in df.columns:
            cr = segment_table(df, "Category").sort_values("Return_rate", ascending=False)
            if len(cr) >= 2:
                out.append({"title": "Return rates differ by category",
                            "text": f"'{cr.iloc[0]['Category']}' has a return rate of {_pct(cr.iloc[0]['Return_rate'])} "
                                    f"vs {_pct(cr.iloc[-1]['Return_rate'])} for '{cr.iloc[-1]['Category']}'.",
                            "kind": "warning" if cr.iloc[0]["Return_rate"] > 1.5 * T["return_rate"] else "info"})

    if "late" in df.columns and df["late"].notna().any():
        k = df[df["late"].notna()]
        late, ontime = k[k["late"].astype(bool)], k[~k["late"].astype(bool)]
        if len(late) and len(ontime):
            txt = (f"{_pct(T['on_time_rate'])} of orders arrived on time. Late orders had a return rate of "
                   f"{_pct(late['Returned'].mean())} vs {_pct(ontime['Returned'].mean())} for on-time orders")
            if "Customer_Rating" in df.columns and late["Customer_Rating"].notna().any():
                txt += (f", and an average rating of {late['Customer_Rating'].mean():.2f} vs "
                        f"{ontime['Customer_Rating'].mean():.2f}")
            txt += ". This is an association, not proof that lateness causes returns."
            out.append({"title": "Delivery performance and satisfaction", "text": txt, "kind": "info"})

    ds = driver_strength(df)
    if len(ds) >= 2:
        top = ds.iloc[0]
        bottom = ds.iloc[-1]
        out.append({"title": "What separates profitable from unprofitable orders",
                    "text": f"Of the factors examined, '{top['Driver']}' separates profit most strongly "
                            f"(margins range {_pct(top['Lowest margin'])} to {_pct(top['Highest margin'])}); "
                            f"'{bottom['Driver']}' matters least (spread {bottom['Margin spread (pp)']:.1f} pp). "
                            f"Focus interventions on the strongest drivers.",
                    "kind": "success"})
    return out
