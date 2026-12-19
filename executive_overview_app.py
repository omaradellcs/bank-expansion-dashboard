import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# -----------------------------------------------------------------------------
# Page Config & Executive Navy/Gold Theme (Matches Excel Overview Layout)
# -----------------------------------------------------------------------------
DATA_PATH = "executive_accounts.csv"

st.set_page_config(
    page_title="Czech Bank – Executive Overview (CZK)",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#0F2942"
NAVY_MID = "#1E3A5F"
GOLD = "#D99B26"
TEAL = "#2A9D8F"
RED = "#B91C1C"
GREEN = "#15803D"
SLATE = "#64748B"

CARD_COLORS = {
    "No Card": "#CBD5E1",
    "Classic": NAVY_MID,
    "Junior": TEAL,
    "Gold": GOLD,
}

st.markdown(
    """
    <style>
        .stApp { background-color: #F4F6F9; }
        .block-container { padding-top: 1rem; padding-bottom: 2rem; }
        .exec-banner {
            background: linear-gradient(120deg, #0F2942 0%, #1E3A5F 70%, #24476E 100%);
            color: #FFFFFF;
            padding: 18px 26px;
            border-radius: 12px;
            margin-bottom: 16px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: 0 4px 12px rgba(15, 41, 66, 0.16);
        }
        .exec-title { font-size: 1.65rem; font-weight: 800; margin: 0; }
        .exec-sub { font-size: 0.90rem; color: #CBD5E1; margin-top: 4px; }
        .kpi-box {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #1E3A5F;
            border-radius: 10px;
            padding: 12px 14px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            height: 100%;
        }
        .kpi-box-gold { border-top-color: #D99B26; }
        .kpi-box-red { border-top-color: #B91C1C; }
        .kpi-box-teal { border-top-color: #2A9D8F; }
        .kpi-lbl { font-size: 0.72rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.04em; }
        .kpi-val { font-size: 1.48rem; font-weight: 800; color: #0F2942; margin: 4px 0 2px 0; }
        .kpi-sub { font-size: 0.76rem; color: #475569; }
        .panel-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .alert-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 7px 10px;
            border-radius: 6px;
            margin-bottom: 6px;
            font-size: 0.84rem;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
        }
        .badge-ok { background: #DCFCE7; color: #166534; font-weight: 700; padding: 2px 8px; border-radius: 99px; font-size: 0.73rem; }
        .badge-warn { background: #FEF3C7; color: #92400E; font-weight: 700; padding: 2px 8px; border-radius: 99px; font-size: 0.73rem; }
        .badge-crit { background: #FEE2E2; color: #991B1B; font-weight: 700; padding: 2px 8px; border-radius: 99px; font-size: 0.73rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data(csv_bytes: bytes | None = None) -> pd.DataFrame:
    df = pd.read_csv(pd.io.common.BytesIO(csv_bytes)) if csv_bytes is not None else pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def render_kpi(label: str, value: str, sub: str, accent: str = ""):
    st.markdown(
        f"""
        <div class="kpi-box {accent}">
            <div class="kpi-lbl">{label}</div>
            <div class="kpi-val">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Sidebar Filters (Replaces Broken Excel Slicers)
# -----------------------------------------------------------------------------
st.sidebar.markdown("## 🎛️ Filters")
up = st.sidebar.file_uploader("Upload executive_accounts.csv (optional)", type=["csv"])

try:
    raw = load_data(up.getvalue() if up else None)
except FileNotFoundError:
    st.error(f"`{DATA_PATH}` not found. Place it beside `executive_overview_app.py` or upload it in the sidebar.")
    st.stop()

years = sorted(raw["year"].dropna().astype(int).unique().tolist())
months = sorted(raw["month"].dropna().astype(int).unique().tolist())
regions = sorted(raw["region"].dropna().unique().tolist())
tiers = ["Classic", "Gold", "Junior", "No Card"]
freqs = sorted(raw["frequency"].dropna().unique().tolist())

sel_years = st.sidebar.multiselect("Year", years, default=years)
sel_months = st.sidebar.multiselect("Month (1–12)", months, default=months)
sel_tiers = st.sidebar.multiselect("Card Tier", tiers, default=tiers)
sel_regions = st.sidebar.multiselect("Region", regions, default=regions)
sel_freqs = st.sidebar.multiselect("Statement Frequency", freqs, default=freqs)

df = raw[
    raw["year"].isin(sel_years)
    & raw["month"].isin(sel_months)
    & raw["card_tier"].isin(sel_tiers)
    & raw["region"].isin(sel_regions)
    & raw["frequency"].isin(sel_freqs)
].copy()

if st.sidebar.button("↺ Reset All Filters"):
    st.rerun()

# -----------------------------------------------------------------------------
# Executive Header Banner
# -----------------------------------------------------------------------------
date_min = df["date"].min().strftime("%b %Y") if not df.empty else "-"
date_max = df["date"].max().strftime("%b %Y") if not df.empty else "-"
st.markdown(
    f"""
    <div class="exec-banner">
        <div>
            <div class="exec-title">Czech Bank – Executive Overview (CZK)</div>
            <div class="exec-sub">{date_min} – {date_max} &nbsp;|&nbsp; {len(df):,} Accounts &nbsp;|&nbsp; Audited Python Model (Zero Broken Labels)</div>
        </div>
        <div style="text-align:right; color:#FDE68A; font-weight:700; font-size:0.9rem;">
            Decision Intelligence Suite<br>
            <span style="color:#CBD5E1; font-weight:400; font-size:0.78rem;">Whole-Bank Pulse</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if df.empty:
    st.warning("No accounts match the current filters. Reset or widen sidebar filters.")
    st.stop()

# -----------------------------------------------------------------------------
# Top KPI Row (6 Cards Matching Excel Executive Overview)
# -----------------------------------------------------------------------------
total_accts = len(df)
total_loan_czk = df["loan_amount"].sum()
total_loans = int(df["has_loan"].sum())
defaults = int(df["is_default"].sum())
def_rate = (defaults / total_loans * 100) if total_loans > 0 else 0.0
card_holders = int((df["card_tier"] != "No Card").sum())
avg_salary = df["avg_salary"].mean()
n_freqs = df["frequency"].nunique()

k1, k2, k3, k4, k5, k6 = st.columns(6)
with k1:
    render_kpi("Total Accounts", f"{total_accts:,}", "Filtered bank accounts")
with k2:
    render_kpi("Loan Volume (CZK)", f"{total_loan_czk/1e6:.1f}M", f"{total_loans:,} loans issued", "kpi-box-gold")
with k3:
    render_kpi("Card Holders", f"{card_holders:,}", f"{card_holders/total_accts*100:.1f}% of accounts", "kpi-box-teal")
with k4:
    render_kpi("Avg District Salary", f"{avg_salary:,.0f}", "CZK / month", "")
with k5:
    render_kpi("Default Rate", f"{def_rate:.1f}%", f"{defaults:,} defaulted loans", "kpi-box-red")
with k6:
    render_kpi("Statement Modes", f"{n_freqs}", "Active billing cycles", "kpi-box-gold")

st.markdown("<br>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Row 1: Accounts by Statement Frequency + Trend Over Time
# -----------------------------------------------------------------------------
r1_l, r1_r = st.columns([1, 1.8])

with r1_l:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.subheader("Accounts by Statement Frequency")
    freq_df = df["frequency"].value_counts().reset_index()
    freq_df.columns = ["frequency", "accounts"]
    fig_f = px.bar(
        freq_df, x="accounts", y="frequency", orientation="h",
        text="accounts", color="frequency",
        color_discrete_sequence=[NAVY_MID, GOLD, TEAL],
        height=290,
    )
    fig_f.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig_f.update_layout(
        yaxis={"categoryorder": "total ascending", "title": ""},
        xaxis_title="Accounts", showlegend=False,
        margin={"l": 5, "r": 45, "t": 10, "b": 10},
    )
    st.plotly_chart(fig_f, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with r1_r:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.subheader("New Accounts & Loan Volume Over Time (Quarterly)")
    q_df = df.groupby("quarter", as_index=False).agg(
        accounts=("account_id", "count"),
        loan_m=("loan_amount", lambda s: s.sum() / 1e6),
    ).sort_values("quarter")
    fig_t = go.Figure()
    fig_t.add_trace(go.Bar(name="New Accounts", x=q_df["quarter"], y=q_df["accounts"], marker_color=NAVY_MID, yaxis="y"))
    fig_t.add_trace(go.Scatter(name="Loan Volume (M CZK)", x=q_df["quarter"], y=q_df["loan_m"], mode="lines+markers", line={"color": GOLD, "width": 2.5}, yaxis="y2"))
    fig_t.update_layout(
        height=290,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        yaxis={"title": "Accounts"},
        yaxis2={"title": "Loan Volume (M CZK)", "overlaying": "y", "side": "right", "showgrid": False},
        legend={"orientation": "h", "y": 1.12, "x": 0},
    )
    st.plotly_chart(fig_t, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Row 2: Region Bar + Card Tier Donut + Top 8 Districts
# -----------------------------------------------------------------------------
r2_1, r2_2, r2_3 = st.columns([1.15, 0.95, 1.15])

with r2_1:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.subheader("Accounts by Region")
    reg_df = df.groupby("region", as_index=False).agg(accounts=("account_id", "count")).sort_values("accounts", ascending=False)
    fig_r = px.bar(
        reg_df, x="accounts", y="region", orientation="h",
        text="accounts", color="accounts",
        color_continuous_scale=["#94A3B8", GOLD, NAVY],
        height=310,
    )
    fig_r.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig_r.update_layout(
        yaxis={"categoryorder": "total ascending", "title": ""},
        xaxis_title="Accounts", coloraxis_showscale=False,
        margin={"l": 5, "r": 45, "t": 10, "b": 10},
    )
    st.plotly_chart(fig_r, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with r2_2:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.subheader("Share by Card Tier")
    ct_df = df["card_tier"].value_counts().reset_index()
    ct_df.columns = ["card_tier", "accounts"]
    fig_d = px.pie(
        ct_df, names="card_tier", values="accounts", hole=0.58,
        color="card_tier", color_discrete_map=CARD_COLORS, height=310,
    )
    fig_d.update_traces(textinfo="percent+label")
    fig_d.add_annotation(text=f"<b>{total_accts:,}</b><br>Accounts", showarrow=False, font={"size": 14, "color": NAVY})
    fig_d.update_layout(showlegend=False, margin={"l": 5, "r": 5, "t": 10, "b": 10})
    st.plotly_chart(fig_d, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with r2_3:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.subheader("Top 8 Districts by Accounts")
    dist_df = df.groupby("district_name", as_index=False).agg(accounts=("account_id", "count"))
    top8 = dist_df.sort_values("accounts", ascending=False).head(8)
    fig_top = px.bar(
        top8, x="accounts", y="district_name", orientation="h",
        text="accounts", color_discrete_sequence=[NAVY_MID], height=310,
    )
    fig_top.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig_top.update_layout(
        yaxis={"categoryorder": "total ascending", "title": ""},
        xaxis_title="Accounts",
        margin={"l": 5, "r": 40, "t": 10, "b": 10},
    )
    st.plotly_chart(fig_top, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Row 3: Key Insights + Alerts + Top / Bottom 5 Districts
# -----------------------------------------------------------------------------
r3_1, r3_2, r3_3 = st.columns([1.1, 1.0, 1.1])

top_freq_name = freq_df.iloc[0]["frequency"]
top_freq_pct = freq_df.iloc[0]["accounts"] / total_accts * 100
top_reg_name = reg_df.iloc[0]["region"]
top_reg_pct = reg_df.iloc[0]["accounts"] / total_accts * 100
top_dist_row = dist_df.sort_values("accounts", ascending=False).iloc[0]
top_dist_pct = top_dist_row["accounts"] / total_accts * 100
top2_pct = reg_df.head(2)["accounts"].sum() / total_accts * 100

with r3_1:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.subheader("Key Insights")
    st.markdown(
        f"""
- **Dominant billing mode:** `{top_freq_name}` accounts for **{top_freq_pct:.1f}%** of filtered accounts.
- **Leading region:** **{top_reg_name}** holds **{top_reg_pct:.1f}%** of total account volume.
- **Largest district:** **{top_dist_row['district_name']}** ({top_dist_row['accounts']:,} accounts, **{top_dist_pct:.1f}%**).
- **Card penetration:** **{card_holders/total_accts*100:.1f}%** of accounts currently hold a payment card (`{card_holders:,}` cards).
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)

with r3_2:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.subheader("Portfolio Alerts")
    def alert_row(text: str, status: str, cls: str):
        st.markdown(f'<div class="alert-row"><span>{text}</span><span class="{cls}">{status}</span></div>', unsafe_allow_html=True)

    alert_row(f"Top 2 regions hold {top2_pct:.0f}% of accounts", "CHECK" if top2_pct > 35 else "OK", "badge-warn" if top2_pct > 35 else "badge-ok")
    alert_row(f"Loan default rate: {def_rate:.1f}%", "CRITICAL" if def_rate >= 10 else "OK", "badge-crit" if def_rate >= 10 else "badge-ok")
    alert_row(f"Card adoption: {card_holders/total_accts*100:.1f}%", "OPPORTUNITY" if (card_holders / total_accts) < 0.25 else "OK", "badge-warn" if (card_holders / total_accts) < 0.25 else "badge-ok")
    alert_row("Jesenik 1995 history nulls documented", "OK", "badge-ok")
    st.markdown("</div>", unsafe_allow_html=True)

with r3_3:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.subheader("Top 5 / Bottom 5 Districts")
    tb = pd.concat([
        dist_df.sort_values("accounts", ascending=False).head(5).assign(Group="Highest"),
        dist_df.sort_values("accounts", ascending=True).head(5).assign(Group="Lowest"),
    ])
    st.dataframe(tb[["Group", "district_name", "accounts"]], use_container_width=True, hide_index=True, height=230)
    st.markdown("</div>", unsafe_allow_html=True)