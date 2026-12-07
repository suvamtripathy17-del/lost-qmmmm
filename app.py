"""Profitability Decision Support — Streamlit app.

Upload an e-commerce orders CSV to diagnose what drives contribution profit,
test what-if scenarios, goal-seek towards a profit target and prioritise
interventions. Uploaded data is held only in this browser session's server
memory: it is never written to disk, cached across sessions, logged or sent
to external services.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import analytics as A

st.set_page_config(page_title="Profitability Decision Support", page_icon="📊", layout="wide")

GREEN, RED, BLUE, GREY, AMBER = "#2E7D32", "#C62828", "#1F5FA8", "#9E9E9E", "#EF8F00"
TEMPLATE = "plotly_white"
STATE_PREFIXES = ("f_", "wi_", "gs_", "ap_", "pd_", "cd_", "mg_")
DATA_KEYS = ("data_file_id", "clean", "load_error", "scenarios")
inr = A.inr


def pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{d}f}%"


def pp(x, d=1):
    return f"{100 * x:+.{d}f} pp"


def chart(fig, height=None):
    fig.update_layout(template=TEMPLATE, margin=dict(l=10, r=10, t=50, b=10))
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# Session state (per browser session; nothing shared, nothing on disk)
# ---------------------------------------------------------------------------

def reset_data_state():
    for k in list(st.session_state.keys()):
        if k in DATA_KEYS or str(k).startswith(STATE_PREFIXES):
            del st.session_state[k]


def clear_filters():
    for k in list(st.session_state.keys()):
        if str(k).startswith("f_"):
            del st.session_state[k]


PRIVACY = ("**Public classroom application.** Do not upload confidential or personal data. "
           "Your file is processed in server memory for your session only; it is not saved, "
           "shared with other users or sent to any external service.")


def landing():
    st.title("📊 Profitability Decision Support")
    st.markdown("Diagnose what drives contribution profit, test management interventions and "
                "find realistic routes to a profit target.")
    st.info("⬅️ **To begin, upload an orders CSV file using the uploader in the sidebar.** "
            "Any file name is accepted as long as it contains the required columns below.")
    st.warning(PRIVACY)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Required columns")
        st.table(pd.DataFrame({"Column": list(A.REQUIRED_COLUMNS), "Meaning": list(A.REQUIRED_COLUMNS.values())}))
    with c2:
        st.subheader("Optional columns (unlock more analysis)")
        st.table(pd.DataFrame({"Column": list(A.OPTIONAL_COLUMNS), "Meaning": list(A.OPTIONAL_COLUMNS.values())}))
    st.caption("Column names are matched ignoring upper/lower case, spaces and underscores; the '_INR' suffix is optional.")


# ---------------------------------------------------------------------------
# Sidebar: upload and filters
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("1 · Data")
    upload = st.file_uploader("Upload orders CSV", type=["csv"], key="upload",
                              help="Maximum 50 MB. Processed in memory for this session only.")
    st.caption("⚠️ Do not upload confidential or personal data — this is a public classroom app.")

if upload is None:
    if any(k in st.session_state for k in DATA_KEYS):
        reset_data_state()
    landing()
    st.stop()

if st.session_state.get("data_file_id") != upload.file_id:
    reset_data_state()          # new or replaced file: discard everything derived from the old one
    st.session_state["data_file_id"] = upload.file_id
    try:
        with st.spinner("Validating and preparing data…"):
            st.session_state["clean"] = A.load_and_clean(upload.getvalue())
    except A.DataValidationError as e:
        st.session_state["load_error"] = str(e)
    except Exception as e:  # never echo file contents; report only the error type
        st.session_state["load_error"] = (f"The file could not be processed ({type(e).__name__}). "
                                          "Please check that it is a valid CSV export of order data.")

if "load_error" in st.session_state:
    st.title("📊 Profitability Decision Support")
    st.error(f"**'{upload.name}' could not be analysed.**\n\n{st.session_state['load_error']}")
    st.info("Upload a different file, or remove this one to see the list of required columns.")
    st.stop()

clean: A.CleanResult = st.session_state["clean"]
if "mg_sugg" not in st.session_state:
    st.session_state["mg_sugg"] = A.suggest_merges(clean.data)
merges = []

with st.sidebar:
    st.success(f"Loaded **{upload.name}** · {len(clean.data):,} valid orders")
    if st.session_state["mg_sugg"]:
        st.header("2 · Possible duplicate names")
        st.caption("These values look like alternative spellings of the same thing (detected from the data). "
                   "Tick a box to treat them as one. Nothing is merged unless you tick it.")
        for i, s in enumerate(st.session_state["mg_sugg"]):
            lab = (f"{A.DIMENSIONS[s['column']]}: merge '{s['merge']}' ({s['merge_rows']:,} orders) "
                   f"into '{s['keep']}' ({s['keep_rows']:,})")
            if st.checkbox(lab, key=f"mg_{i}"):
                merges.append((s["column"], s["merge"], s["keep"]))
    # A change in merges changes the filter options, so reset filters to avoid stale selections.
    if st.session_state.get("mg_sig") != merges:
        if "mg_sig" in st.session_state:
            clear_filters()
        st.session_state["mg_sig"] = merges
data, n_merged = A.apply_merges(clean.data, merges)

with st.sidebar:
    st.header(("3" if st.session_state["mg_sugg"] else "2") + " · Filters")
    st.caption("Leave a filter empty to include everything. All tabs, scenarios and goal-seeking use the filtered orders.")
    mask = np.ones(len(data), bool)
    active = []
    if "Order_Date" in data.columns:
        dmin, dmax = data["Order_Date"].min().date(), data["Order_Date"].max().date()
        rng = st.date_input("Order date range", value=(dmin, dmax), min_value=dmin, max_value=dmax, key="f_date")
        rng = tuple(rng) if isinstance(rng, (tuple, list)) else (rng,)
        start, end = (rng[0], rng[-1]) if rng else (dmin, dmax)
        if (start, end) != (dmin, dmax):
            mask &= data["Order_Date"].between(pd.Timestamp(start), pd.Timestamp(end)).fillna(False).to_numpy(bool)
            active.append(f"{start:%d %b %Y} – {end:%d %b %Y}")
    for col, label in A.DIMENSIONS.items():
        if col in data.columns:
            opts = sorted(data[col].dropna().unique().tolist())
            sel = st.multiselect(label, opts, key=f"f_{col}", placeholder="All")
            if sel:
                mask &= data[col].isin(sel).to_numpy(bool)
                active.append(f"{label}: {', '.join(map(str, sel[:3]))}{'…' if len(sel) > 3 else ''}")
    st.button("Clear all filters", on_click=clear_filters, width="stretch")

df = data.loc[mask].reset_index(drop=True)

st.title("📊 Profitability Decision Support")
st.caption(PRIVACY)
scope_txt = ("All orders" if not active else "Filtered: " + " · ".join(active)) + f" — **{len(df):,} orders**"
st.markdown(scope_txt)

if len(df) == 0:
    st.warning("No orders match the selected filters. Widen or clear the filters in the sidebar.")
    st.stop()

T = A.totals(df)
dims = [c for c in A.DIMENSIONS if c in df.columns]
bdf = A.with_bands(df)
analysis_dims = {A.DIMENSIONS[c]: c for c in dims}
for _b in A.BAND_DIMENSIONS:
    if _b in bdf.columns:
        analysis_dims[_b] = _b


def display_segments(seg: pd.DataFrame, label_cols: list[str]) -> pd.DataFrame:
    out = seg[label_cols].copy()
    for c in label_cols:
        out[c] = out[c].astype(str)
    out["Orders"] = seg["Orders"]
    out["Net sales (₹ L)"] = seg["Net_sales"] / 1e5
    out["Profit (₹ L)"] = seg["Profit"] / 1e5
    out["Margin %"] = 100 * seg["Margin"]
    out["Avg discount %"] = 100 * seg["Avg_discount"]
    out["Return rate %"] = 100 * seg["Return_rate"]
    out["Loss-making orders %"] = 100 * seg["Loss_order_share"]
    if "On_time_rate" in seg.columns:
        out["On-time %"] = 100 * seg["On_time_rate"]
    if "Avg_rating" in seg.columns:
        out["Avg rating"] = seg["Avg_rating"]
    out["Share of sales %"] = 100 * seg["Share_of_net_sales"]
    out["Share of profit %"] = 100 * seg["Share_of_profit"]
    return out


TABLE_FMT = {c: st.column_config.NumberColumn(format="%.1f") for c in
             ["Net sales (₹ L)", "Profit (₹ L)", "Margin %", "Avg discount %", "Return rate %",
              "Loss-making orders %", "On-time %", "Share of sales %", "Share of profit %"]}
TABLE_FMT["Avg rating"] = st.column_config.NumberColumn(format="%.2f")
TABLE_FMT["Orders"] = st.column_config.NumberColumn(format="%d")

tabs = st.tabs(["🏠 Overview", "🔍 Profit drivers", "🚚 Customers & delivery", "💡 Management insights",
                "🧪 What-if scenarios", "🎯 Goal seek", "🧭 Action plan", "📘 Definitions & data"])

# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Actual performance (historical)")
    c = st.columns(5)
    c[0].metric("Gross sales", inr(T["gross"]), help="Units × list price, before discounts")
    c[1].metric("Net sales", inr(T["net"]), help="After discounts, before returns")
    c[2].metric("Contribution profit", inr(T["profit"]),
                help="Retained revenue − product cost − delivery − return handling")
    c[3].metric("Profit margin", pct(T["margin"]), help="Contribution profit ÷ net sales")
    c[4].metric("Orders", f"{T['orders']:,}", help=f"Average order value (net) {inr(T['aov'])}")
    c = st.columns(5)
    c[0].metric("Average discount", pct(T["avg_discount"]), help="Discounts ÷ gross sales")
    c[1].metric("Return rate", pct(T["return_rate"]), help=f"Orders returned. Value return rate {pct(T['value_return_rate'])}")
    c[2].metric("Loss-making orders", pct(T["loss_order_share"]))
    c[3].metric("On-time delivery", pct(T.get("on_time_rate")) if "on_time_rate" in T else "n/a")
    c[4].metric("Avg customer rating", f"{T['rating']:.2f} / 5" if not pd.isna(T.get("rating", np.nan)) else "n/a",
                help=f"Based on {T.get('rating_n', 0):,} rated orders")

    left, right = st.columns([3, 2])
    with left:
        steps = [("Gross sales", T["gross"], "absolute"), ("Discounts", -T["discounts"], "relative"),
                 ("Net sales", 0, "total"), ("Refunds (returns)", -T["refunds"], "relative"),
                 ("Retained revenue", 0, "total"), ("Product cost", -T["product_cost"], "relative"),
                 ("Delivery cost", -T["delivery"], "relative"), ("Return handling", -T["return_handling"], "relative"),
                 ("Contribution profit", 0, "total")]
        vals = [T["gross"], -T["discounts"], T["net"], -T["refunds"], T["retained"], -T["product_cost"],
                -T["delivery"], -T["return_handling"], T["profit"]]
        fig = go.Figure(go.Waterfall(
            x=[s[0] for s in steps], y=[s[1] for s in steps], measure=[s[2] for s in steps],
            text=[inr(v) for v in vals], textposition="outside",
            increasing=dict(marker_color=GREEN), decreasing=dict(marker_color=RED), totals=dict(marker_color=BLUE)))
        fig.update_layout(title="Profit bridge: where gross sales value goes", showlegend=False, yaxis_title="₹")
        chart(fig, 430)
        st.caption("The bridge reconciles exactly: each cost is deducted once; refunds remove returned orders' revenue.")
    with right:
        g = T["gross"] or float("nan")
        share = pd.DataFrame({"Item": ["Discounts", "Refunds", "Product cost", "Delivery", "Return handling",
                                       "Contribution profit"],
                              "Per100": [100 * v / g for v in (T["discounts"], T["refunds"], T["product_cost"],
                                                               T["delivery"], T["return_handling"], T["profit"])]})
        colors = [AMBER, RED, GREY, "#7E57C2", "#8D6E63", GREEN if T["profit"] >= 0 else RED]
        fig = go.Figure(go.Bar(x=share["Per100"], y=share["Item"], orientation="h", marker_color=colors,
                               text=[f"₹{v:.1f}" for v in share["Per100"]], textposition="outside"))
        fig.add_vline(x=0, line_color="black", line_width=1)
        fig.update_layout(title="Where each ₹100 of gross sales goes", xaxis_title="₹ per ₹100 of gross sales",
                          yaxis=dict(autorange="reversed"))
        chart(fig, 430)
        st.caption("The bars add up to ₹100. A loss shows as a negative (red) profit bar.")

    if "Order_Date" in df.columns and df["Order_Date"].notna().any():
        span = (df["Order_Date"].max() - df["Order_Date"].min()).days
        freq, flabel = ("D", "Daily") if span <= 45 else (("W-MON", "Weekly") if span <= 270 else ("MS", "Monthly"))
        tr = (df.dropna(subset=["Order_Date"]).groupby(pd.Grouper(key="Order_Date", freq=freq))
              .agg(net=("Net_Sales_INR", "sum"), profit=("profit", "sum"), orders=("Order_ID", "size")))
        tr = tr[tr["orders"] > 0]
        tr["margin"] = tr["profit"] / tr["net"]
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=tr.index, y=tr["net"], name="Net sales", marker_color=BLUE, opacity=0.6)
        fig.add_bar(x=tr.index, y=tr["profit"], name="Contribution profit",
                    marker_color=[GREEN if v >= 0 else RED for v in tr["profit"]])
        fig.add_scatter(x=tr.index, y=100 * tr["margin"], name="Margin %", mode="lines+markers",
                        line=dict(color=AMBER, width=3), secondary_y=True)
        fig.update_layout(title=f"{flabel} trend: sales, profit and margin", barmode="overlay",
                          legend=dict(orientation="h", y=1.1))
        fig.update_yaxes(title_text="₹", secondary_y=False)
        fig.update_yaxes(title_text="Margin %", secondary_y=True)
        chart(fig, 380)

# ---------------------------------------------------------------------------
# Profit drivers
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Which factors separate profitable from unprofitable business?")
    ds = A.driver_strength(df)
    if len(ds):
        st.caption("**Profit reallocation** = how much profit would move between segments if every segment earned "
                   "the overall margin. Larger = the factor matters more. Segments with <2% of orders are excluded.")
        show = ds.drop(columns="column").copy()
        show["Lowest margin"] = 100 * show["Lowest margin"]
        show["Highest margin"] = 100 * show["Highest margin"]
        show["Profit reallocation (₹ L)"] = show.pop("Profit reallocation (₹)") / 1e5
        st.dataframe(show, hide_index=True, width="stretch", column_config={
            "Lowest margin": st.column_config.NumberColumn("Lowest margin %", format="%.1f"),
            "Highest margin": st.column_config.NumberColumn("Highest margin %", format="%.1f"),
            "Margin spread (pp)": st.column_config.NumberColumn(format="%.1f"),
            "Profit reallocation (₹ L)": st.column_config.NumberColumn(format="%.1f")})

    st.divider()
    dim_label = st.selectbox("Analyse profitability by", list(analysis_dims), key="pd_dim")
    dim = analysis_dims[dim_label]
    seg = A.segment_table(bdf, dim)
    sort_seg = seg if dim in A.BAND_DIMENSIONS else seg.sort_values("Margin")
    l, r = st.columns(2)
    with l:
        fig = px.bar(sort_seg, x="Margin", y=sort_seg[dim].astype(str), orientation="h",
                     color=np.where(sort_seg["Margin"] < 0, "Loss", "Profit"),
                     color_discrete_map={"Loss": RED, "Profit": GREEN},
                     text=[pct(v) for v in sort_seg["Margin"]], title=f"Profit margin by {dim_label.lower()}")
        fig.add_vline(x=T["margin"], line_dash="dash", line_color=GREY, annotation_text=f"Overall {pct(T['margin'])}")
        fig.update_layout(xaxis_tickformat=".0%", yaxis_title=None, showlegend=False)
        chart(fig, max(320, 32 * len(seg) + 120))
    with r:
        fig = px.scatter(seg, x="Net_sales", y="Margin", size="Orders", color="Return_rate",
                         hover_name=seg[dim].astype(str), color_continuous_scale="Reds",
                         labels={"Net_sales": "Net sales (₹)", "Return_rate": "Return rate"},
                         title=f"Size vs profitability ({dim_label.lower()}) — colour = return rate")
        fig.add_hline(y=0, line_color=RED, line_dash="dot")
        fig.update_layout(yaxis_tickformat=".0%")
        chart(fig, max(320, 32 * len(seg) + 120))
    st.dataframe(display_segments(sort_seg, [dim]), hide_index=True, width="stretch", column_config=TABLE_FMT)

    st.divider()
    st.subheader("Discount depth: margin and returns")
    dband = A.segment_table(bdf, "Discount band")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=dband["Discount band"].astype(str), y=dband["Profit"], name="Contribution profit (₹)",
                marker_color=[GREEN if v >= 0 else RED for v in dband["Profit"]])
    fig.add_scatter(x=dband["Discount band"].astype(str), y=100 * dband["Margin"], name="Margin %",
                    mode="lines+markers", line=dict(color=BLUE, width=3), secondary_y=True)
    fig.add_scatter(x=dband["Discount band"].astype(str), y=100 * dband["Return_rate"], name="Return rate %",
                    mode="lines+markers", line=dict(color=AMBER, width=3, dash="dash"), secondary_y=True)
    fig.update_layout(title="Profit, margin and return rate by discount band", legend=dict(orientation="h", y=1.12))
    fig.update_yaxes(title_text="₹", secondary_y=False)
    fig.update_yaxes(title_text="%", secondary_y=True)
    chart(fig, 400)

    if "Order_Hour" in df.columns and df["Order_Hour"].notna().any():
        st.divider()
        st.subheader("Timing: when are orders placed, and are they profitable?")
        hr = (df.dropna(subset=["Order_Hour"]).assign(Hour=lambda x: x["Order_Hour"].astype(int))
              .groupby("Hour").agg(Orders=("Order_ID", "size"), Net=("Net_Sales_INR", "sum"),
                                   Profit=("profit", "sum"), Returns=("Returned", "mean")).reset_index())
        hr["Margin"] = hr["Profit"] / hr["Net"]
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=hr["Hour"], y=hr["Orders"], name="Orders", marker_color=BLUE, opacity=0.6)
        fig.add_scatter(x=hr["Hour"], y=100 * hr["Margin"], name="Margin %", mode="lines+markers",
                        line=dict(color=GREEN, width=3), secondary_y=True)
        fig.add_scatter(x=hr["Hour"], y=100 * hr["Returns"], name="Return rate %", mode="lines",
                        line=dict(color=AMBER, dash="dash"), secondary_y=True)
        fig.update_layout(title="Orders, margin and return rate by hour of day", legend=dict(orientation="h", y=1.12),
                          xaxis=dict(title="Hour of day", dtick=1))
        fig.update_yaxes(title_text="Orders", secondary_y=False)
        fig.update_yaxes(title_text="%", secondary_y=True)
        chart(fig, 360)
        st.caption("Use the 'Time of day', 'Day of week' and 'Price band' options above to compare margins in detail.")

    if len(dims) >= 2:
        st.divider()
        st.subheader("Where exactly is money lost? (two-way view)")
        cc = st.columns(3)
        rlab = cc[0].selectbox("Rows", [A.DIMENSIONS[d] for d in dims], index=dims.index("Campaign") if "Campaign" in dims else 0, key="pd_row")
        col_opts = [A.DIMENSIONS[d] for d in dims if A.DIMENSIONS[d] != rlab]
        clab = cc[1].selectbox("Columns", col_opts, index=col_opts.index("Category") if "Category" in col_opts else 0, key="pd_col")
        metric = cc[2].radio("Show", ["Margin %", "Profit (₹ L)"], horizontal=True, key="pd_metric")
        rd, cd = analysis_dims[rlab], analysis_dims[clab]
        two = A.segment_table(df, [rd, cd])
        val = 100 * two["Margin"] if metric == "Margin %" else two["Profit"] / 1e5
        piv = two.assign(v=val).pivot(index=rd, columns=cd, values="v")
        fig = px.imshow(piv, text_auto=".1f", aspect="auto", color_continuous_scale="RdYlGn",
                        color_continuous_midpoint=0, title=f"{metric} by {rlab.lower()} × {clab.lower()}")
        chart(fig, max(350, 40 * len(piv) + 150))
        worst = two[two["Profit"] < 0].sort_values("Profit").head(10)
        if len(worst):
            st.markdown("**Loss-making combinations (largest losses first)**")
            st.dataframe(display_segments(worst, [rd, cd]), hide_index=True, width="stretch", column_config=TABLE_FMT)
        else:
            st.success("No loss-making combinations for this view.")

# ---------------------------------------------------------------------------
# Customers & delivery
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Customer satisfaction, returns and delivery performance")
    c = st.columns(4)
    c[0].metric("Return rate", pct(T["return_rate"]))
    c[1].metric("Value of refunds", inr(T["refunds"]))
    if "on_time_rate" in T:
        c[2].metric("On-time delivery", pct(T["on_time_rate"]))
        c[3].metric("Average delay vs promise", f"{T['avg_delay']:+.1f} h", help="Negative = earlier than promised")
    ret = df[df["Returned"]]
    l, r = st.columns(2)
    if "Return_Reason" in df.columns and len(ret):
        with l:
            rr = ret.groupby("Return_Reason", observed=True).agg(Returns=("Order_ID", "size"), Loss=("profit", "sum")).reset_index()
            rr = rr.sort_values("Loss")
            fig = px.bar(rr, x=-rr["Loss"], y="Return_Reason", orientation="h", text=[inr(-v) for v in rr["Loss"]],
                         hover_data={"Returns": True}, color_discrete_sequence=[RED],
                         title="Profit lost on returned orders, by return reason")
            fig.update_layout(xaxis_title="Loss (₹)", yaxis_title=None)
            chart(fig, 380)
    with r:
        rdim_label = st.selectbox("Return rate by", [A.DIMENSIONS[d] for d in dims] or ["—"], key="cd_rdim")
        if dims:
            sr = A.segment_table(df, analysis_dims[rdim_label]).sort_values("Return_rate")
            fig = px.bar(sr, x="Return_rate", y=sr[analysis_dims[rdim_label]].astype(str), orientation="h",
                         text=[pct(v) for v in sr["Return_rate"]], color_discrete_sequence=[AMBER],
                         title=f"Return rate by {rdim_label.lower()}")
            fig.add_vline(x=T["return_rate"], line_dash="dash", line_color=GREY)
            fig.update_layout(xaxis_tickformat=".0%", yaxis_title=None)
            chart(fig, max(320, 30 * len(sr) + 120))

    if "Delivery timeliness" in bdf.columns:
        tb = A.segment_table(bdf, "Delivery timeliness")
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=tb["Delivery timeliness"].astype(str), y=100 * tb["Return_rate"], name="Return rate %",
                    marker_color=AMBER)
        if "Avg_rating" in tb.columns:
            fig.add_scatter(x=tb["Delivery timeliness"].astype(str), y=tb["Avg_rating"], name="Avg rating (1–5)",
                            mode="lines+markers", line=dict(color=BLUE, width=3), secondary_y=True)
        fig.update_layout(title="Delivery timeliness vs returns and ratings (association, not causation)",
                          legend=dict(orientation="h", y=1.12))
        fig.update_yaxes(title_text="Return rate %", secondary_y=False)
        fig.update_yaxes(title_text="Avg rating", secondary_y=True)
        chart(fig, 380)
        l, r = st.columns(2)
        with l:
            if dims:
                odim = st.selectbox("On-time delivery by", [A.DIMENSIONS[d] for d in dims],
                                    index=[A.DIMENSIONS[d] for d in dims].index("City") if "City" in dims else 0, key="cd_odim")
                so = A.segment_table(df, analysis_dims[odim]).sort_values("On_time_rate")
                fig = px.bar(so, x="On_time_rate", y=so[analysis_dims[odim]].astype(str), orientation="h",
                             text=[pct(v) for v in so["On_time_rate"]], color_discrete_sequence=[BLUE],
                             title=f"On-time delivery rate by {odim.lower()}")
                fig.update_layout(xaxis_tickformat=".0%", yaxis_title=None)
                chart(fig, max(320, 30 * len(so) + 120))
        with r:
            if "Delivery_Distance_km" in df.columns:
                dd = df.dropna(subset=["Delivery_Distance_km", "delay_hours"]).copy()
                if len(dd):
                    dd["Distance band"] = pd.qcut(dd["Delivery_Distance_km"], q=min(5, dd["Delivery_Distance_km"].nunique()),
                                                  duplicates="drop").astype(str)
                    ds2 = dd.groupby("Distance band", observed=True).agg(
                        late=("late", lambda s: s.astype(bool).mean()),
                        cost=("Delivery_Cost_INR", "mean")).reset_index()
                    fig = make_subplots(specs=[[{"secondary_y": True}]])
                    fig.add_bar(x=ds2["Distance band"], y=100 * ds2["late"], name="Late %", marker_color=AMBER)
                    fig.add_scatter(x=ds2["Distance band"], y=ds2["cost"], name="Avg delivery cost ₹",
                                    mode="lines+markers", line=dict(color=BLUE), secondary_y=True)
                    fig.update_layout(title="Distance band (km): lateness and delivery cost", legend=dict(orientation="h", y=1.15))
                    chart(fig, 340)
    if "Customer_Rating" in df.columns and df["Customer_Rating"].notna().any():
        rt = df.dropna(subset=["Customer_Rating"]).copy()
        rt["Outcome"] = np.where(rt["Returned"], "Returned", "Kept")
        fig = px.histogram(rt, x="Customer_Rating", color="Outcome", barmode="group", nbins=9,
                           color_discrete_map={"Returned": RED, "Kept": GREEN},
                           title=f"Rating distribution ({len(rt):,} rated orders; {len(df) - len(rt):,} unrated)")
        chart(fig, 330)

# ---------------------------------------------------------------------------
# Management insights
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Management Insights")
    st.caption("Generated automatically from the currently filtered data. Relationships are historical "
               "associations; they show where to look, not proof of cause and effect.")
    box = {"error": st.error, "warning": st.warning, "info": st.info, "success": st.success}
    for ins in A.generate_insights(df):
        box[ins["kind"]](f"**{ins['title']}.** {ins['text']}")
    st.markdown("#### Where management could intervene")
    st.markdown(
        "- **Discount policy** — cap or target discounts where margins turn negative → test in *What-if* / *Goal seek*.\n"
        "- **Return prevention** — address the costliest return reasons and highest-return segments.\n"
        "- **Returned-goods recovery** — resell/refurbish returned stock instead of writing off its cost.\n"
        "- **Cost levers** — product sourcing, delivery and return-handling costs.\n"
        "- The **Action plan** tab estimates and ranks each of these on the current data.")

# ---------------------------------------------------------------------------
# What-if
# ---------------------------------------------------------------------------
max_disc = float(math.ceil(df["Discount_Pct"].max()))


def lever_controls() -> A.Levers:
    st.markdown("##### Discount policy")
    cap = st.slider("Maximum discount allowed (%)", 0.0, max(max_disc, 1.0), max(max_disc, 1.0), 1.0, key="wi_cap",
                    help="Orders with a larger discount are re-priced at this cap. At the right-hand end no order is affected.")
    scope_opts = ["All orders"] + [f"Selected {A.DIMENSIONS[d].lower()}s" for d in ("Campaign", "Category") if d in df.columns]
    scope = st.radio("Apply the cap to", scope_opts, key="wi_scope", horizontal=True)
    scope_dim, scope_vals = None, ()
    if scope != "All orders":
        scope_dim = "Campaign" if "campaign" in scope else "Category"
        scope_vals = tuple(st.multiselect(f"{A.DIMENSIONS[scope_dim]}s affected", sorted(df[scope_dim].unique()),
                                          key=f"wi_scope_vals_{scope_dim}"))
        if not scope_vals:
            st.caption("Select at least one value — until then the cap affects no orders.")
    vol = st.slider("Assumed orders lost per 10 pp of discount removed (%)", 0.0, 50.0, 10.0, 1.0, key="wi_vol",
                    help="ASSUMPTION, not estimated from the data. E.g. 10 means cutting an order's discount from 45% "
                         "to 35% makes it 10% less likely to happen. Lost orders lose their revenue and costs.")
    st.markdown("##### Returns")
    rr = st.slider("Returns avoided (%)", 0.0, 80.0, 0.0, 1.0, key="wi_rr",
                   help="Share of in-scope returns prevented (e.g. better size guides, quality checks, faster delivery). "
                        "An avoided return keeps its revenue and saves return handling.")
    reasons = None
    if "Return_Reason" in df.columns and df["Returned"].any():
        all_r = sorted(df.loc[df["Returned"], "Return_Reason"].dropna().unique())
        sel = st.multiselect("Only returns with these reasons (empty = all)", all_r, key="wi_reasons")
        reasons = tuple(sel) if sel else None
    rec = st.slider("Product cost recovered on goods still returned (%)", 0.0, 90.0, 0.0, 1.0, key="wi_rec",
                    help="Resale/refurbishment value. The data assumes 0% (cost fully written off).")
    st.markdown("##### Costs")
    pc = st.slider("Product cost reduction (%)", 0.0, 30.0, 0.0, 0.5, key="wi_pc")
    dc = st.slider("Delivery cost reduction (%)", 0.0, 50.0, 0.0, 1.0, key="wi_dc")
    hc = st.slider("Return handling cost reduction (%)", 0.0, 80.0, 0.0, 1.0, key="wi_hc")
    fc = st.number_input("One-off cost of implementing these changes (₹)", 0.0, 1e10, 0.0, 10000.0, key="wi_fc")
    return A.Levers(discount_cap=cap if cap < max_disc else 100.0, cap_scope_dim=scope_dim, cap_scope_values=scope_vals,
                    volume_loss_per_10pp=vol, return_reduction=rr, return_reasons=reasons, recovery_pct=rec,
                    product_cost_reduction=pc, delivery_cost_reduction=dc, return_handling_reduction=hc, fixed_cost=fc)


COMPARE_ROWS = [("Orders (expected)", "orders", "n"), ("Gross sales", "gross", "₹"), ("Discounts", "discounts", "₹"),
                ("Net sales", "net", "₹"), ("Refunds", "refunds", "₹"), ("Retained revenue", "retained", "₹"),
                ("Product cost", "product_cost", "₹"), ("Recovery on returned goods", "recovery", "₹"),
                ("Delivery cost", "delivery", "₹"), ("Return handling", "return_handling", "₹"),
                ("Implementation cost", "fixed_cost", "₹"), ("Contribution profit", "profit", "₹"),
                ("Profit margin", "margin", "%"), ("Return rate", "return_rate", "%"), ("Average discount", "avg_discount", "%")]


def fmt_val(v, kind):
    if kind == "₹":
        return inr(v)
    if kind == "%":
        return pct(v)
    return f"{v:,.0f}"


def compare_table(results: dict) -> pd.DataFrame:
    rows = []
    for label, key, kind in COMPARE_ROWS:
        rows.append({"Measure": label, **{name: fmt_val(r.get(key, 0.0), kind) for name, r in results.items()}})
    return pd.DataFrame(rows)


with tabs[4]:
    st.subheader("What-if scenarios")
    st.info("**Hypothetical estimates.** Scenario results apply the chosen changes to the historical orders in the "
            "current filter. They are not forecasts or guarantees: customer behaviour may differ, and historical "
            "associations are not assumed to be causal. Baseline = actual results.")
    lc, rc = st.columns([1, 2], gap="large")
    with lc:
        lv = lever_controls()
    base = A.simulate(df, A.Levers())
    scen, scen_orders = A.simulate(df, lv, per_order=True)
    with rc:
        c = st.columns(4)
        c[0].metric("Contribution profit (scenario)", inr(scen["profit"]), inr(scen["profit"] - base["profit"]) + " vs actual")
        c[1].metric("Profit margin (scenario)", pct(scen["margin"]), pp(scen["margin"] - base["margin"]))
        c[2].metric("Net sales (scenario)", inr(scen["net"]), inr(scen["net"] - base["net"]))
        c[3].metric("Return rate (scenario)", pct(scen["return_rate"]), pp(scen["return_rate"] - base["return_rate"]),
                    delta_color="inverse")
        if scen["capped_orders"]:
            st.caption(f"Discount cap re-prices {scen['capped_orders']:,} orders; expected orders after volume loss: "
                       f"{scen['orders']:,.0f} of {base['orders']:,.0f}.")
        att = A.step_attribution(df, lv)
        fig = go.Figure(go.Waterfall(
            x=["Actual profit"] + [a[0] for a in att] + ["Scenario profit"],
            y=[base["profit"]] + [a[1] for a in att] + [0],
            measure=["absolute"] + ["relative"] * len(att) + ["total"],
            text=[inr(base["profit"])] + [inr(a[1]) if abs(a[1]) > 0.5 else "" for a in att] + [inr(scen["profit"])],
            textposition="outside", increasing=dict(marker_color=GREEN), decreasing=dict(marker_color=RED),
            totals=dict(marker_color=BLUE)))
        fig.update_layout(title="From actual to scenario profit (each step measured on top of the previous ones)",
                          showlegend=False)
        chart(fig, 400)
        st.caption("Steps are applied in the order shown, so interactions are counted once (e.g. avoided returns "
                   "are valued at the capped price) and the steps add up exactly to the total change.")
        st.dataframe(compare_table({"Actual (historical)": base, "Scenario (estimate)": scen}),
                     hide_index=True, width="stretch")

        if dims:
            bdim = st.selectbox("Where does the profit change come from?", [A.DIMENSIONS[d] for d in dims], key="wi_bdim")
            dd = analysis_dims[bdim]
            gain = pd.DataFrame({dd: df[dd].astype(str), "Change": scen_orders - df["profit"].to_numpy()})
            gain = gain.groupby(dd)["Change"].sum().sort_values().reset_index()
            fig = px.bar(gain, x="Change", y=dd, orientation="h", text=[inr(v) for v in gain["Change"]],
                         color=np.where(gain["Change"] < 0, "Lower", "Higher"),
                         color_discrete_map={"Lower": RED, "Higher": GREEN},
                         title=f"Estimated profit change by {bdim.lower()} (before implementation cost)")
            fig.update_layout(showlegend=False, yaxis_title=None)
            chart(fig, max(300, 30 * len(gain) + 120))

    st.divider()
    st.subheader("Sensitivity analysis")
    s1, s2 = st.columns(2)
    with s1:
        caps = np.linspace(0, max_disc, 41)
        rows = []
        for v in sorted({0.0, 10.0, 20.0, 30.0, float(lv.volume_loss_per_10pp)}):
            for cval in caps:
                rows.append({"Maximum discount %": cval, "Volume-loss assumption": f"{v:.0f}% per 10 pp",
                             "Profit": A.simulate(df, replace(lv, discount_cap=float(cval), volume_loss_per_10pp=v))["profit"]})
        fig = px.line(pd.DataFrame(rows), x="Maximum discount %", y="Profit", color="Volume-loss assumption",
                      title="Profit vs discount cap under different customer-response assumptions")
        fig.add_hline(y=base["profit"], line_dash="dot", line_color=GREY, annotation_text="Actual")
        chart(fig, 380)
        st.caption("Other levers held at the settings on the left. Shows how much the conclusion depends on the "
                   "uncertain customer response to lower discounts.")
    with s2:
        steps = {"return_reduction": 5.0, "recovery_pct": 5.0, "product_cost_reduction": 1.0,
                 "delivery_cost_reduction": 5.0, "return_handling_reduction": 5.0}
        rows = []
        for k, stp in steps.items():
            lab, unit, _, (lo_b, hi_b) = A.LEVER_INFO[k]
            v = A.lever_value(lv, k)
            up = A.simulate(df, replace(lv, **{k: min(hi_b, v + stp)}))["profit"] - scen["profit"]
            rows.append({"Lever": f"{lab} +{stp:g} pp", "Profit change": up})
        if lv.discount_cap > 0:
            newcap = max(0.0, min(lv.discount_cap, max_disc) - 5)
            rows.append({"Lever": "Maximum discount −5 pp",
                         "Profit change": A.simulate(df, replace(lv, discount_cap=newcap))["profit"] - scen["profit"]})
        sens = pd.DataFrame(rows).sort_values("Profit change")
        fig = px.bar(sens, x="Profit change", y="Lever", orientation="h", text=[inr(v) for v in sens["Profit change"]],
                     color=np.where(sens["Profit change"] < 0, "neg", "pos"),
                     color_discrete_map={"neg": RED, "pos": GREEN},
                     title="Marginal effect of a small further change to each lever")
        fig.update_layout(showlegend=False, yaxis_title=None)
        chart(fig, 380)

    st.divider()
    st.subheader("Compare scenarios")
    scen_store = st.session_state.setdefault("scenarios", {})
    c1, c2, c3 = st.columns([2, 1, 1])
    name = c1.text_input("Scenario name", value=f"Scenario {len(scen_store) + 1}", key="wi_name", max_chars=40)
    if c2.button("💾 Save current settings", width="stretch"):
        nm = name.strip() or f"Scenario {len(scen_store) + 1}"
        if len(scen_store) >= 8 and nm not in scen_store:
            st.warning("Up to 8 saved scenarios. Clear some first.")
        else:
            scen_store[nm] = lv
            st.toast(f"Saved '{nm}'")
    if c3.button("🗑️ Clear saved scenarios", width="stretch"):
        scen_store.clear()
    if scen_store:
        results = {"Actual (historical)": base}
        results.update({f"{k} (estimate)": A.simulate(df, v) for k, v in scen_store.items()})
        st.dataframe(compare_table(results), hide_index=True, width="stretch")
        cmp = pd.DataFrame({"Scenario": list(results), "Profit": [r["profit"] for r in results.values()],
                            "Margin": [r["margin"] for r in results.values()]})
        fig = px.bar(cmp, x="Scenario", y="Profit", text=[f"{inr(p)} · {pct(m)}" for p, m in zip(cmp["Profit"], cmp["Margin"])],
                     color=["Actual" if i == 0 else "Scenario" for i in range(len(cmp))],
                     color_discrete_map={"Actual": GREY, "Scenario": BLUE}, title="Contribution profit by scenario")
        fig.update_layout(showlegend=False)
        chart(fig, 360)
        with st.expander("Settings of saved scenarios"):
            st.dataframe(pd.DataFrame([{"Scenario": k, **{f.name: getattr(v, f.name) for f in A.fields(v)}}
                                       for k, v in scen_store.items()]).astype(str), hide_index=True)
        st.caption("Saved scenarios are re-evaluated on the current filter and kept only for this browser session.")
    else:
        st.caption("Save the current settings to compare several scenarios side by side with the actual results.")

# ---------------------------------------------------------------------------
# Goal seek
# ---------------------------------------------------------------------------
DEFAULT_LIMITS = {"discount_cap": 25.0, "return_reduction": 30.0, "recovery_pct": 30.0,
                  "product_cost_reduction": 5.0, "delivery_cost_reduction": 10.0, "return_handling_reduction": 20.0}

with tabs[5]:
    st.subheader("Goal seek: what would it take to reach a target?")
    st.info("Starts from the current **What-if** settings (including the volume-loss assumption) and searches for the "
            "smallest change towards the limits you allow. Results are hypothetical and depend on the stated assumptions.")
    start_lv = replace(lv, discount_cap=min(lv.discount_cap, max_disc))  # identical results, tidier search path
    start = A.simulate(df, start_lv)
    c1, c2 = st.columns(2)
    kind_lbl = c1.radio("Target type", ["Profit margin (%)", "Contribution profit (₹)"], horizontal=True, key="gs_kind")
    kind = "margin" if kind_lbl.startswith("Profit margin") else "profit"
    if kind == "margin":
        tgt_in = c2.number_input("Target profit margin (%)", -100.0, 99.0,
                                 float(round(100 * base["margin"] + 5, 0)), 0.5, key="gs_tm")
        target = tgt_in / 100
    else:
        tgt_in = c2.number_input("Target contribution profit (₹ lakh)", -1e6, 1e6,
                                 float(round(base["profit"] * 1.25 / 1e5, 0)), 1.0, key="gs_tp")
        target = tgt_in * 1e5
    mode = st.radio("Method", ["One lever at a time", "Several levers together (move proportionally)"],
                    horizontal=True, key="gs_mode")
    keys = list(A.LEVER_INFO)
    if mode.startswith("One"):
        chosen = [st.selectbox("Lever to change", keys, format_func=lambda k: A.LEVER_INFO[k][0], key="gs_one")]
    else:
        chosen = st.multiselect("Levers to change", keys, default=["discount_cap", "return_reduction"],
                                format_func=lambda k: A.LEVER_INFO[k][0], key="gs_multi")
    moves, errors = {}, []
    if chosen:
        st.markdown("**Intervention limits** — the most management is willing or able to do:")
        cols = st.columns(len(chosen))
        for col, k in zip(cols, chosen):
            lab, unit, direction, (lo_b, hi_b) = A.LEVER_INFO[k]
            cur = A.lever_value(start_lv, k)
            if k == "discount_cap":
                cur = min(cur, max_disc)
                lim = col.number_input(f"{lab}: lowest allowed (%)", 0.0, 100.0, min(DEFAULT_LIMITS[k], cur), 1.0,
                                       key=f"gs_lim_{k}", help=f"Current setting {cur:.0f}%")
                if lim > cur:
                    errors.append(f"{lab}: the limit ({lim:.0f}%) must not exceed the current maximum discount ({cur:.0f}%).")
            else:
                lim = col.number_input(f"{lab}: highest allowed (%)", 0.0, hi_b, max(DEFAULT_LIMITS[k], cur), 1.0,
                                       key=f"gs_lim_{k}", help=f"Current setting {cur:.0f}%")
                if lim < cur:
                    errors.append(f"{lab}: the limit ({lim:.0f}%) is below the current setting ({cur:.0f}%).")
            moves[k] = float(lim)
    if not chosen:
        st.warning("Select at least one lever.")
    elif errors:
        for e in errors:
            st.error(e)
    else:
        res = A.goal_seek(df, start_lv, moves, kind, target)
        tgt_txt = pct(target) if kind == "margin" else inr(target)
        status_box = {"already_met": st.success, "found": st.success,
                      "proven_unattainable": st.error, "not_found": st.warning}[res.status]
        headline = {"already_met": f"Target {tgt_txt} is already met.",
                    "found": f"Target {tgt_txt} is reachable within your limits (estimate).",
                    "proven_unattainable": f"Target {tgt_txt} cannot be reached within these limits.",
                    "not_found": f"No solution found for {tgt_txt} by this search."}[res.status]
        status_box(f"**{headline}** {res.message}")
        rows = []
        for k in moves:
            lab, unit, direction, _ = A.LEVER_INFO[k]
            cur = A.lever_value(start_lv, k)
            if k == "discount_cap":
                cur = min(cur, max_disc)
            rows.append({"Lever": lab, "Current setting": f"{cur:.1f}%",
                         ("Required setting" if res.status in ("found", "already_met") else "Best setting tried"): f"{res.values[k]:.1f}%",
                         "Limit": f"{moves[k]:.1f}%"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        shown = res.result or res.best
        cmp = {"Actual (historical)": base, "Starting point (What-if)": start,
               ("Goal-seek solution (estimate)" if res.result else "Best found (estimate)"): shown}
        st.dataframe(compare_table(cmp), hide_index=True, width="stretch")
        if res.bound is not None:
            btxt = inr(res.bound) if kind == "profit" else inr(res.bound) + " surplus over the target margin"
            st.caption(f"Optimistic upper bound used for the feasibility check: {btxt}. "
                       f"{'Below the target, so the target is mathematically out of reach under this model and these limits.' if res.status == 'proven_unattainable' else 'Above the target, so infeasibility cannot be proven.'}")
        if res.curve is not None and len(moves):
            cv = res.curve.copy()
            first = list(moves)[0]
            cv["y"] = 100 * cv["metric"] if kind == "margin" else cv["metric"]
            fig = px.line(cv, x="intensity", y="y", hover_data=list(moves),
                          labels={"intensity": "Share of the way from current settings to limits", "y": kind_lbl},
                          title="Search path: result as levers move from current settings towards the limits")
            fig.add_hline(y=100 * target if kind == "margin" else target, line_dash="dash", line_color=RED,
                          annotation_text="Target")
            fig.update_layout(xaxis_tickformat=".0%")
            chart(fig, 350)
        with st.expander("How the goal seek works"):
            st.markdown(
                "- **Model**: the same order-level scenario model as the What-if tab.\n"
                "- **Search**: all selected levers move together in proportion from their current settings to your limits; "
                "101 evenly spaced points are evaluated, then the first point meeting the target is refined by bisection.\n"
                "- **Reachable**: the smallest proportional move found that meets the target.\n"
                "- **Proven unattainable**: an optimistic upper bound lets *every order independently* take its most "
                "favourable lever values within the limits. If even this bound misses the target, no combination of lever "
                "values within the limits can reach it under the model.\n"
                "- **Not found**: the search missed the target but the bound does not rule it out (e.g. because lost "
                "orders under a discount cap make the response non-linear). A different mix might work.")

# ---------------------------------------------------------------------------
# Action plan
# ---------------------------------------------------------------------------
with tabs[6]:
    st.subheader("Action plan: evaluate and prioritise interventions")
    st.caption("Set a realistic level for each intervention and your judgement of ease and confidence. Profit impacts "
               "are model estimates on the current filter; ease and confidence are management judgements.")
    db = A.segment_table(bdf, "Discount band")
    neg = db[(db["Margin"] < 0) & (db["Orders"] >= 10)]
    sugg_cap = float(str(neg.iloc[0]["Discount band"]).split("–")[0]) if len(neg) else float(max(5.0, round(max_disc * 0.6 / 5) * 5))
    vol_ap = lv.volume_loss_per_10pp
    st.info(f"Customer-response assumption: **{vol_ap:g}% of orders lost per 10 pp of discount removed** — "
            "the same setting as the What-if tab (change it there).")
    INTERVENTIONS = [
        ("Cap discounts", "discount_cap", sugg_cap, "Maximum discount %", "Remove discounts above the level where margins turn negative."),
        ("Prevent returns", "return_reduction", 20.0, "% of returns avoided", "Size guides, better product content, QC, delivery reliability."),
        ("Recover returned goods", "recovery_pct", 30.0, "% of cost recovered", "Restock, refurbish or liquidate returned items."),
        ("Lower product cost", "product_cost_reduction", 3.0, "% reduction", "Supplier negotiation, sourcing, pack sizes."),
        ("Lower delivery cost", "delivery_cost_reduction", 10.0, "% reduction", "Carrier rates, route density, consolidation."),
        ("Lower return handling cost", "return_handling_reduction", 20.0, "% reduction", "Streamlined reverse logistics."),
    ]
    hdr = st.columns([2.2, 1.3, 1, 1])
    hdr[0].markdown("**Intervention**")
    hdr[1].markdown("**Level**")
    hdr[2].markdown("**Ease (1–5)**")
    hdr[3].markdown("**Confidence (1–5)**")
    plan = []
    for title, key, default, unit, desc in INTERVENTIONS:
        r = st.columns([2.2, 1.3, 1, 1])
        r[0].markdown(f"**{title}**  \n<small>{desc}</small>", unsafe_allow_html=True)
        lim_hi = max_disc if key == "discount_cap" else 100.0
        lvl = r[1].number_input(unit, 0.0, lim_hi, min(default, lim_hi), 1.0, key=f"ap_lvl_{key}")
        ease = r[2].number_input("Ease", 1, 5, 3, key=f"ap_ease_{key}", label_visibility="collapsed")
        conf = r[3].number_input("Confidence", 1, 5, 3, key=f"ap_conf_{key}", label_visibility="collapsed")
        plan.append((title, key, lvl, unit, ease, conf))

    base_ap = A.Levers(volume_loss_per_10pp=vol_ap)
    rows = []
    combo = base_ap
    for title, key, lvl, unit, ease, conf in plan:
        one = replace(base_ap, **{key: lvl})
        r_ = A.simulate(df, one)
        gain = r_["profit"] - base["profit"]
        combo = replace(combo, **{key: lvl})
        rows.append({"Intervention": title, "Setting": f"{lvl:g} ({unit})", "Est. profit change": gain,
                     "Est. margin": r_["margin"], "Ease": ease, "Confidence": conf,
                     "Priority score": max(gain, 0) / 1e5 * (ease / 5) * (conf / 5)})
    tab_ap = pd.DataFrame(rows).sort_values("Priority score", ascending=False).reset_index(drop=True)
    tab_ap.insert(0, "Rank", range(1, len(tab_ap) + 1))
    allr = A.simulate(df, combo)
    total_gain = allr["profit"] - base["profit"]
    sum_individual = tab_ap["Est. profit change"].sum()
    c = st.columns(4)
    c[0].metric("Actual profit", inr(base["profit"]), pct(base["margin"]) + " margin", delta_color="off")
    c[1].metric("All interventions together (estimate)", inr(allr["profit"]), inr(total_gain))
    c[2].metric("Margin with all (estimate)", pct(allr["margin"]), pp(allr["margin"] - base["margin"]))
    c[3].metric("Interaction effect", inr(total_gain - sum_individual),
                help="Combined effect minus the sum of individual effects. Negative = interventions overlap "
                     "(e.g. fewer returns are worth less once discounts are capped); counting them separately would overstate the benefit.")
    show = tab_ap.copy()
    show["Est. profit change"] = show["Est. profit change"].map(inr)
    show["Est. margin"] = show["Est. margin"].map(pct)
    show["Priority score"] = show["Priority score"].round(2)
    st.dataframe(show, hide_index=True, width="stretch")
    st.caption("Priority score = estimated profit gain (₹ lakh, ≥0) × ease/5 × confidence/5. Each individual estimate "
               "is measured against actual results alone; the combined figure accounts for overlaps.")
    fig = px.bar(tab_ap.sort_values("Est. profit change"), x="Est. profit change", y="Intervention", orientation="h",
                 text=[inr(v) for v in tab_ap.sort_values("Est. profit change")["Est. profit change"]],
                 color_discrete_sequence=[BLUE], title="Estimated profit change of each intervention on its own")
    fig.update_layout(yaxis_title=None)
    chart(fig, 340)
    if dims:
        cc = st.columns(2)
        pick = cc[0].selectbox("Show where an intervention's benefit arises", [p[0] for p in plan], key="ap_pick")
        pdim = cc[1].selectbox("by", [A.DIMENSIONS[d] for d in dims], key="ap_dim")
        pk = next(p for p in plan if p[0] == pick)
        _, per = A.simulate(df, replace(base_ap, **{pk[1]: pk[2]}), per_order=True)
        dd = analysis_dims[pdim]
        g = (pd.DataFrame({dd: df[dd].astype(str), "Change": per - df["profit"].to_numpy()})
             .groupby(dd)["Change"].sum().sort_values().reset_index())
        fig = px.bar(g, x="Change", y=dd, orientation="h", text=[inr(v) for v in g["Change"]],
                     color_discrete_sequence=[GREEN], title=f"'{pick}': estimated profit change by {pdim.lower()}")
        fig.update_layout(yaxis_title=None)
        chart(fig, max(300, 30 * len(g) + 120))
    top = tab_ap[tab_ap["Est. profit change"] > 0].head(3)
    if len(top):
        st.markdown("#### Suggested sequence (based on your inputs)")
        for i, (_, r_) in enumerate(top.iterrows(), 1):
            st.markdown(f"{i}. **{r_['Intervention']}** at {r_['Setting']}: estimated "
                        f"{inr(r_['Est. profit change'])} profit change on its own.")
        st.caption("Pilot each change in a limited segment first and measure the actual effect before scaling up.")

# ---------------------------------------------------------------------------
# Definitions & data
# ---------------------------------------------------------------------------
with tabs[7]:
    st.subheader("Financial measures and calculation logic")
    st.table(pd.DataFrame(A.DEFINITIONS, columns=["Measure", "Calculation", "Notes"]))
    st.markdown(
        "**Key assumptions**\n"
        "- Returned orders are fully refunded; their product cost, delivery and handling are still incurred "
        "(no resale value), consistent with the profit figures in the source data.\n"
        "- `Net_Sales_INR` is the authoritative sale value; the discount amount is gross − net sales "
        "(the discount % column is rounded, so it is not used to recompute sales).\n"
        "- Contribution profit excludes fixed overheads and marketing costs not present in the data.\n"
        "- What-if results apply hypothetical changes to historical orders as *expected values*; the "
        "volume-loss response to lower discounts is a user assumption, not estimated from the data.")
    st.subheader("Reconciliation")
    rec = clean.reconciliation
    if rec.get("has_reported"):
        ok = rec["mismatch_rows"] == 0
        (st.success if ok else st.warning)(
            f"The file's own Contribution_Profit_INR totals {inr(rec['reported_total'])}; the recomputed figure is "
            f"{inr(rec['computed_total'])}. Rows differing by more than ₹0.05: {rec['mismatch_rows']:,} "
            f"(max difference ₹{rec['max_abs_diff']:,.2f}). "
            + ("The definitions above reproduce the reported profit exactly." if ok else
               "The app uses the recomputed figure so that every total reconciles with the bridge."))
    else:
        st.info("The file has no reported profit column; profit is computed with the definitions above.")
    st.markdown(f"Bridge check (current filter): retained revenue {inr(T['retained'])} − product cost "
                f"{inr(T['product_cost'])} − delivery {inr(T['delivery'])} − return handling "
                f"{inr(T['return_handling'])} = **{inr(T['retained'] - T['product_cost'] - T['delivery'] - T['return_handling'])}** "
                f"(reported profit {inr(T['profit'])}).")
    st.subheader("Data quality")
    st.markdown(f"Rows in file: **{clean.raw_rows:,}** · valid rows analysed: **{len(data):,}**")
    issues = list(clean.issues)
    for col, src, dst in merges:
        issues.append({"Check": f"{A.DIMENSIONS[col]}: '{src}' looks like an alternative name for '{dst}'",
                       "Rows affected": int((clean.data[col] == src).sum()), "Action taken": "Merged (confirmed by you)"})
    if issues:
        st.dataframe(pd.DataFrame(issues), hide_index=True, width="stretch")
    else:
        st.success("No data-quality issues detected.")
    if clean.ignored_columns:
        st.caption("Columns not used: " + ", ".join(map(str, clean.ignored_columns)))
    with st.expander("Column mapping"):
        st.dataframe(pd.DataFrame({"Column in file": list(clean.column_map), "Interpreted as": list(clean.column_map.values())}),
                     hide_index=True)
