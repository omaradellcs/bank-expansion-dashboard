import unicodedata
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

# -----------------------------------------------------------------------------
# Configuration & Palette
# -----------------------------------------------------------------------------
DISTRICT_DATA_PATH = "master_district_scored.csv"
LOAN_DATA_PATH = "loan_risk_dataset.csv"

st.set_page_config(
    page_title="Bank Decision Intelligence Suite",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
BORDER = "#E2E8F0"
GREEN = "#15803D"
BLUE = "#1D4ED8"
AMBER = "#D97706"
RED = "#B91C1C"

ACTION_COLORS = {
    "Open Branch": GREEN,
    "Deploy ATM": BLUE,
    "Targeted Marketing": AMBER,
    "Hold / Monitor": "#64748B",
}
ACTION_ORDER = ["Open Branch", "Deploy ATM", "Targeted Marketing", "Hold / Monitor"]

st.markdown(
    """
    <style>
        .stApp { background-color: #F8FAFC; }
        .block-container { padding-top: 1.2rem; padding-bottom: 2.5rem; }
        .hero-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 65%, #1E3A5F 100%);
            color: #FFFFFF;
            padding: 22px 28px;
            border-radius: 14px;
            margin-bottom: 18px;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.14);
        }
        .hero-kicker {
            font-size: 0.78rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #93C5FD;
            font-weight: 700;
            margin-bottom: 4px;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 800;
            margin: 0;
            line-height: 1.18;
        }
        .hero-sub {
            font-size: 0.96rem;
            color: #CBD5E1;
            margin-top: 6px;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #1E3A5F;
            border-radius: 10px;
            padding: 15px 18px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            height: 100%;
        }
        .kpi-red { border-top-color: #B91C1C; }
        .kpi-green { border-top-color: #15803D; }
        .kpi-amber { border-top-color: #D97706; }
        .kpi-blue { border-top-color: #1D4ED8; }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 700;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 5px;
        }
        .kpi-value {
            font-size: 1.72rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.15;
        }
        .kpi-sub {
            font-size: 0.80rem;
            color: #475569;
            margin-top: 5px;
        }
        .decision-box {
            background: #FFFFFF;
            border-left: 5px solid #15803D;
            border-top: 1px solid #E2E8F0;
            border-right: 1px solid #E2E8F0;
            border-bottom: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 14px 18px;
            margin-bottom: 12px;
        }
        .decision-risk { border-left-color: #B91C1C; }
        .decision-warn { border-left-color: #D97706; }
        .decision-blue { border-left-color: #1D4ED8; }
        .verdict-card {
            border-radius: 12px;
            padding: 20px 24px;
            color: #FFFFFF;
            margin-top: 8px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Offline Coordinates for All 77 Czech Districts
# -----------------------------------------------------------------------------
CZECH_COORDS = {
    "benesov": (49.7817, 14.6869), "beroun": (49.9638, 14.0720), "blansko": (49.3631, 16.6467),
    "breclav": (48.7589, 16.8820), "brno - mesto": (49.1951, 16.6068), "brno - venkov": (49.1900, 16.4500),
    "bruntal": (49.9884, 17.4647), "ceska lipa": (50.6855, 14.5376), "ceske budejovice": (48.9745, 14.4743),
    "cesky krumlov": (48.8127, 14.3175), "cheb": (50.0796, 12.3739), "chomutov": (50.4605, 13.4178),
    "chrudim": (49.9511, 15.7956), "decin": (50.7821, 14.2148), "domazlice": (49.4406, 12.9296),
    "frydek - mistek": (49.6839, 18.3489), "havlickuv brod": (49.6078, 15.5807), "hodonin": (48.8489, 17.1324),
    "hradec kralove": (50.2104, 15.8252), "hl.m. praha": (50.0755, 14.4378), "praha": (50.0755, 14.4378),
    "jablonec n. nisou": (50.7243, 15.1711), "jablonec nad nisou": (50.7243, 15.1711),
    "jesenik": (50.2286, 17.2056), "jicin": (50.4372, 15.3516), "jihlava": (49.3961, 15.5912),
    "jindrichuv hradec": (49.1444, 15.0031), "karlovy vary": (50.2319, 12.8712), "karvina": (49.8540, 18.5417),
    "kladno": (50.1473, 14.1029), "klatovy": (49.3961, 13.2951), "kolin": (50.0281, 15.2006),
    "kromeriz": (49.2979, 17.3931), "kutna hora": (49.9484, 15.2682), "liberec": (50.7663, 15.0543),
    "litomerice": (50.5335, 14.1318), "louny": (50.3571, 13.7968), "melnik": (50.3504, 14.4742),
    "mlada boleslav": (50.4113, 14.9032), "most": (50.5030, 13.6362), "nachod": (50.4167, 16.1629),
    "novy jicin": (49.5944, 18.0103), "nymburk": (50.1861, 15.0417), "olomouc": (49.5938, 17.2509),
    "opava": (49.9387, 17.9026), "ostrava - mesto": (49.8209, 18.2625), "pardubice": (50.0343, 15.7812),
    "pelhrimov": (49.4314, 15.2233), "pisek": (49.3088, 14.1475), "plzen - jih": (49.5500, 13.4500),
    "plzen - mesto": (49.7384, 13.3736), "plzen - sever": (49.8800, 13.3200), "prachatice": (49.0126, 13.9980),
    "praha - vychod": (50.1100, 14.7200), "praha - zapad": (49.9800, 14.2300), "prerov": (49.4555, 17.4509),
    "pribram": (49.6899, 14.0104), "prostejov": (49.4719, 17.1107), "rakovnik": (50.1038, 13.7336),
    "rokycany": (49.7429, 13.5947), "rychnov nad kneznou": (50.1636, 16.2747), "semily": (50.6033, 15.3353),
    "sokolov": (50.1814, 12.6400), "strakonice": (49.2614, 13.9024), "sumperk": (49.9653, 16.9706),
    "svitavy": (49.7559, 16.4685), "tabor": (49.4144, 14.6578), "tachov": (49.7956, 12.6347),
    "teplice": (50.6404, 13.8245), "trebic": (49.2147, 15.8817), "trutnov": (50.5610, 15.9127),
    "uherske hradiste": (49.0698, 17.4597), "usti nad labem": (50.6607, 14.0323), "usti nad orlici": (49.9743, 16.3935),
    "vsetin": (49.3386, 17.9962), "vyskov": (49.2775, 16.9989), "zdar nad sazavou": (49.5636, 15.9389),
    "zlin": (49.2265, 17.6679), "znojmo": (48.8555, 16.0488),
}


def norm_key(val: str) -> str:
    if not isinstance(val, str):
        return ""
    s = unicodedata.normalize("NFKD", val)
    return " ".join("".join(c for c in s if not unicodedata.combining(c)).lower().strip().split())


def minmax(s: pd.Series, invert: bool = False) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce")
    valid = vals.dropna()
    if valid.empty or valid.max() == valid.min():
        return pd.Series(0.5, index=s.index)
    out = ((vals - valid.min()) / (valid.max() - valid.min())).clip(0, 1).fillna(0.0)
    return 1 - out if invert else out


def hero(kicker: str, title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-kicker">{kicker}</div>
            <div class="hero-title">{title}</div>
            <div class="hero-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi(label: str, value: str, sub: str, tone: str = ""):
    cls = f"kpi-card {tone}".strip()
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Data Loaders (Relative Path for GitHub / Streamlit Cloud + Upload Fallback)
# -----------------------------------------------------------------------------
@st.cache_data
def load_district(csv_bytes: bytes | None = None) -> pd.DataFrame:
    df = pd.read_csv(pd.io.common.BytesIO(csv_bytes)) if csv_bytes is not None else pd.read_csv(DISTRICT_DATA_PATH)
    df["lat"] = [CZECH_COORDS.get(norm_key(n), (np.nan, np.nan))[0] for n in df["district_name"]]
    df["lon"] = [CZECH_COORDS.get(norm_key(n), (np.nan, np.nan))[1] for n in df["district_name"]]
    return df


@st.cache_data
def load_loans(csv_bytes: bytes | None = None) -> pd.DataFrame:
    df = pd.read_csv(pd.io.common.BytesIO(csv_bytes)) if csv_bytes is not None else pd.read_csv(LOAN_DATA_PATH)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["year"] = df["date"].dt.year
    return df


@st.cache_data
def train_credit_risk_model(loans_df: pd.DataFrame):
    features = [
        "amount", "duration", "payments", "instalment_to_salary",
        "account_age_days", "client_age", "avg_salary", "unemployment_96", "urban_ratio",
    ]
    data = loans_df.dropna(subset=features + ["is_default"]).copy()
    X = data[features]
    y = data["is_default"].astype(int).values

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_proba = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    auc = float(roc_auc_score(y, oof_proba))

    clf.fit(X, y)
    imp = pd.DataFrame({"feature": features, "importance": clf.feature_importances_}).sort_values("importance", ascending=False)
    data["pred_default_prob"] = oof_proba
    return clf, features, imp, auc, data


def score_districts(df: pd.DataFrame, wp: float, wg: float, wa: float, wr: float) -> pd.DataFrame:
    out = df.copy()
    w = np.array([wp, wg, wa, wr], dtype=float)
    w = np.array([0.30, 0.30, 0.20, 0.20]) if w.sum() <= 0 else w / w.sum()

    p_power = 0.4 * minmax(out["avg_salary"]) + 0.3 * minmax(out["inhabitants"]) + 0.3 * minmax(out["avg_balance"]) if "avg_balance" in out.columns else 0.5 * minmax(out["avg_salary"]) + 0.5 * minmax(out["inhabitants"])
    u_gap = minmax(out["clients_per_10k"], invert=True)
    e_act = 0.5 * minmax(out["urban_ratio"]) + 0.5 * minmax(out["entrepreneurs_per_1000"])
    l_risk = 1 - (0.6 * minmax(out["unemployment_96"]) + 0.4 * minmax(out["default_rate_pct"]))

    out["expansion_score"] = ((w[0] * p_power + w[1] * u_gap + w[2] * e_act + w[3] * l_risk) * 100).round(1)
    out["rank"] = out["expansion_score"].rank(ascending=False, method="min").astype(int)
    out["priority_tier"] = pd.qcut(out["expansion_score"], q=3, labels=["Low Priority", "Medium Priority", "High Priority"])

    cash_med = out["cash_wd_per_account"].median() if "cash_wd_per_account" in out.columns else 0
    sal_med = out["avg_salary"].median()
    pen_med = out["clients_per_10k"].median()

    def pick_action(r):
        if r["priority_tier"] == "High Priority" and r["default_rate_pct"] < 15:
            return "Open Branch"
        if r.get("cash_wd_per_account", 0) > cash_med and r["priority_tier"] != "Low Priority":
            return "Deploy ATM"
        if r["clients_per_10k"] < pen_med and r["avg_salary"] > sal_med:
            return "Targeted Marketing"
        return "Hold / Monitor"

    out["recommended_action"] = out.apply(pick_action, axis=1)
    return out


# -----------------------------------------------------------------------------
# Sidebar Navigation
# -----------------------------------------------------------------------------
st.sidebar.markdown("## 🏦 Decision Intelligence")
st.sidebar.caption("Czech Banking Portfolio • 1993–1998")

page = st.sidebar.radio(
    "Navigate Suite",
    [
        "1. Executive Overview",
        "2. Credit Risk Early Warning",
        "3. Geographic Expansion Engine",
        "4. ML Strategy & Future Lab",
        "5. Data Governance & Audit",
    ],
)

st.sidebar.markdown("---")
with st.sidebar.expander("Upload CSVs (Optional Override)", expanded=False):
    up_dist = st.file_uploader("master_district_scored.csv", type=["csv"])
    up_loan = st.file_uploader("loan_risk_dataset.csv", type=["csv"])

try:
    district_df = load_district(up_dist.getvalue() if up_dist else None)
    loans_df = load_loans(up_loan.getvalue() if up_loan else None)
except FileNotFoundError as e:
    hero("Setup Required", "Missing Dataset File", "Upload both CSV files in the sidebar or place them beside app.py in your GitHub repo.")
    st.error(f"Could not find required file: `{e.filename}`. Make sure `master_district_scored.csv` and `loan_risk_dataset.csv` are uploaded to your repository root.")
    st.stop()

# Precompute global business figures
total_accounts = int(district_df["total_accounts"].sum()) if "total_accounts" in district_df.columns else 4500
total_clients = int(district_df["total_clients"].sum()) if "total_clients" in district_df.columns else 5369
total_tx = int(district_df["total_transactions"].sum()) if "total_transactions" in district_df.columns else 1056320
total_loans = len(loans_df)
total_defaults = int(loans_df["is_default"].sum())
default_rate = (total_defaults / total_loans) * 100
total_exposure = float(loans_df["amount"].sum())
default_exposure = float(loans_df.loc[loans_df["is_default"] == 1, "amount"].sum())

# =============================================================================
# PAGE 1: EXECUTIVE OVERVIEW (WHERE DOES THE BANK STAND RIGHT NOW?)
# =============================================================================
if page == "1. Executive Overview":
    hero(
        "Executive Command Center • 8 Banking Tables",
        "Where Does the Bank Stand Right Now?",
        "Connecting risk prevention with disciplined geographic growth across 77 Czech districts, 1.05M+ transactions, and 103.3M CZK in loan exposure.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Loan Portfolio Exposure", f"{total_exposure/1e6:.1f}M CZK", f"{total_loans:,} active & finished loans", "kpi-blue")
    with c2:
        kpi("Capital at Default Risk", f"{default_exposure/1e6:.1f}M CZK", f"{total_defaults} defaulted loans ({default_rate:.2f}%)", "kpi-red")
    with c3:
        kpi("Customer Footprint", f"{total_clients:,}", f"{total_accounts:,} accounts • {total_tx:,} transactions", "kpi-green")
    with c4:
        open_b = int((district_df["recommended_action"] == "Open Branch").sum())
        dep_a = int((district_df["recommended_action"] == "Deploy ATM").sum())
        kpi("Expansion Targets", f"{open_b} Branches / {dep_a} ATMs", "From 77 scored Czech districts", "kpi-amber")

    st.markdown("<br>", unsafe_allow_html=True)

    # Risk-vs-Growth Unified Narrative Row
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Regional Footprint: Clients vs. Loan Defaults")
        reg = district_df.groupby("region", as_index=False).agg(
            total_clients=("total_clients", "sum"),
            total_loans=("total_loans", "sum"),
            defaulted_loans=("defaulted_loans", "sum"),
            avg_salary=("avg_salary", "mean"),
        )
        reg["default_rate_pct"] = (reg["defaulted_loans"] / reg["total_loans"] * 100).round(1)
        fig_reg = px.scatter(
            reg,
            x="total_clients",
            y="default_rate_pct",
            size="total_loans",
            color="avg_salary",
            color_continuous_scale="Tealgrn",
            text="region",
            size_max=42,
            labels={"total_clients": "Total Clients", "default_rate_pct": "Loan Default Rate (%)", "avg_salary": "Avg Salary"},
            height=380,
        )
        fig_reg.update_traces(textposition="top center")
        fig_reg.add_hline(y=default_rate, line_dash="dash", line_color=RED, annotation_text=f"Bank Avg: {default_rate:.1f}%")
        fig_reg.update_layout(margin={"l": 10, "r": 10, "t": 15, "b": 10})
        st.plotly_chart(fig_reg, use_container_width=True)

    with col_right:
        st.subheader("Loan Originations & Defaults by Year")
        yr = loans_df.groupby("year", as_index=False).agg(
            loans=("loan_id", "count"),
            defaults=("is_default", "sum"),
            volume=("amount", "sum"),
        )
        yr["healthy"] = yr["loans"] - yr["defaults"]
        fig_yr = go.Figure()
        fig_yr.add_trace(go.Bar(name="Healthy Loans", x=yr["year"], y=yr["healthy"], marker_color="#1E3A5F"))
        fig_yr.add_trace(go.Bar(name="Defaulted (B/D)", x=yr["year"], y=yr["defaults"], marker_color=RED))
        fig_yr.update_layout(barmode="stack", height=380, margin={"l": 10, "r": 10, "t": 15, "b": 10}, xaxis_title="Issue Year", yaxis_title="Number of Loans")
        st.plotly_chart(fig_yr, use_container_width=True)

    st.subheader("Three Core Decisions This Suite Powers")
    d1, d2, d3 = st.columns(3)
    with d1:
        st.markdown(
            """<div class="decision-box decision-blue">
            <strong>1. Executive Pulse</strong><br>
            Replaces fragmented raw spreadsheets with clean, audited KPIs across 4,500 accounts, 5,369 clients, and 1.05M+ transactions.
            </div>""",
            unsafe_allow_html=True,
        )
    with d2:
        st.markdown(
            """<div class="decision-box decision-risk">
            <strong>2. Credit Risk Early Warning</strong><br>
            Flags high-default loan profiles <em>before</em> capital leaves the bank — preventing losses concentrated in loans over 210K CZK (19.8% default).
            </div>""",
            unsafe_allow_html=True,
        )
    with d3:
        st.markdown(
            """<div class="decision-box">
            <strong>3. Smart Expansion Engine</strong><br>
            Directs branch, ATM, and marketing budgets toward high-salary, underpenetrated districts instead of saturated low-yield territories.
            </div>""",
            unsafe_allow_html=True,
        )

# =============================================================================
# PAGE 2: CREDIT RISK EARLY WARNING (WHO TO LEND TO?)
# =============================================================================
elif page == "2. Credit Risk Early Warning":
    hero(
        "Credit Risk Early Warning • 682 Loans Audited",
        "Who Should the Bank Lend To?",
        "Identifying high-risk borrowers before disbursement to protect 15.6M CZK currently exposed to defaulted loans (11.14% portfolio default rate).",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Portfolio Default Rate", f"{default_rate:.2f}%", f"{total_defaults} of {total_loans} loans defaulted", "kpi-red")
    with c2:
        kpi("Defaulted Exposure", f"{default_exposure/1e6:.2f}M CZK", f"of {total_exposure/1e6:.1f}M CZK total", "kpi-red")
    with c3:
        kpi("Negative Balance Signal", "27 Loans (100%)", "Historical finding from Power BI trans audit*", "kpi-amber")
    with c4:
        kpi("All Other Loans", "7.48%", "Baseline default rate without prior overdraft*", "kpi-green")

    st.caption("*Negative pre-loan balance count (27 loans, 100% default vs. 7.48% baseline) comes directly from the audited full 1.05M-row transaction history.")

    tab_analytics, tab_simulator = st.tabs(["📊 Risk Diagnostics (Real Portfolio Data)", "🤖 Live ML Loan Underwriting Simulator"])

    with tab_analytics:
        r1, r2 = st.columns(2)
        with r1:
            st.subheader("Default Rate by Loan Size Band")
            size_agg = loans_df.groupby("loan_size_band", observed=False).agg(
                loans=("loan_id", "count"),
                defaults=("is_default", "sum"),
            ).reset_index()
            size_agg["default_rate_pct"] = (size_agg["defaults"] / size_agg["loans"] * 100).round(2)
            fig_sz = px.bar(
                size_agg,
                x="loan_size_band",
                y="default_rate_pct",
                text="default_rate_pct",
                hover_data=["loans", "defaults"],
                color="default_rate_pct",
                color_continuous_scale=["#64748B", "#D97706", "#B91C1C"],
                labels={"loan_size_band": "Loan Size Band (CZK)", "default_rate_pct": "Default Rate (%)"},
                height=370,
            )
            fig_sz.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_sz.update_layout(coloraxis_showscale=False, margin={"l": 10, "r": 10, "t": 15, "b": 10})
            st.plotly_chart(fig_sz, use_container_width=True)

        with r2:
            st.subheader("Default Rate by Instalment-to-Salary Ratio")
            inst_agg = loans_df.groupby("instalment_band", observed=False).agg(
                loans=("loan_id", "count"),
                defaults=("is_default", "sum"),
            ).reset_index()
            inst_agg["default_rate_pct"] = (inst_agg["defaults"] / inst_agg["loans"] * 100).round(2)
            fig_in = px.bar(
                inst_agg,
                x="instalment_band",
                y="default_rate_pct",
                text="default_rate_pct",
                hover_data=["loans", "defaults"],
                color="default_rate_pct",
                color_continuous_scale=["#15803D", "#D97706", "#B91C1C"],
                labels={"instalment_band": "Monthly Payment / District Avg Salary", "default_rate_pct": "Default Rate (%)"},
                height=370,
            )
            fig_in.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_in.update_layout(coloraxis_showscale=False, margin={"l": 10, "r": 10, "t": 15, "b": 10})
            st.plotly_chart(fig_in, use_container_width=True)

        st.markdown(
            """<div class="decision-box decision-warn">
            <strong>Data Audit Catch Resolved:</strong> Across the full unfiltered 682-loan dataset, Instalment-to-Salary shows a clean monotonic risk climb:
            <strong>4.7%</strong> (Under 25%) → <strong>7.7%</strong> (25–41%) → <strong>13.7%</strong> (41–62%) → <strong>18.3%</strong> (Over 62%).
            This explains why filtered slices in Power BI showed an apparent spike at 41–62% (small sample size effect).
            </div>""",
            unsafe_allow_html=True,
        )

        st.subheader("Loan Status Distribution")
        st_agg = loans_df["status_desc"].value_counts().reset_index()
        st_agg.columns = ["status_desc", "count"]
        fig_donut = px.pie(
            st_agg,
            names="status_desc",
            values="count",
            hole=0.55,
            color="status_desc",
            color_discrete_map={
                "Running - OK": "#1E3A5F",
                "Finished - Paid": GREEN,
                "Running - In Debt": RED,
                "Finished - Default": "#DC2626",
            },
            height=330,
        )
        fig_donut.update_layout(margin={"l": 10, "r": 10, "t": 10, "b": 10})
        st.plotly_chart(fig_donut, use_container_width=True)

    with tab_simulator:
        st.subheader("Real-Time Loan Underwriting & Loss-Prevention Engine")
        st.caption("Test any prospective borrower profile below. The Random Forest model scores default probability alongside the hard overdraft rule.")

        clf, features, imp, auc, _ = train_credit_risk_model(loans_df)

        left_in, right_out = st.columns([1.2, 1])
        with left_in:
            a1, a2 = st.columns(2)
            with a1:
                dist_pick = st.selectbox("Applicant District", sorted(district_df["district_name"].unique().tolist()))
                d_row = district_df[district_df["district_name"] == dist_pick].iloc[0]
                loan_amt = st.slider("Requested Loan Amount (CZK)", 5000, 500000, 180000, step=5000)
                duration = st.selectbox("Loan Duration (Months)", [12, 24, 36, 48, 60], index=2)
            with a2:
                client_age = st.slider("Applicant Age", 18, 75, 36)
                acct_age_days = st.slider("Account Tenure (Days)", 30, 2000, 450, step=15)
                neg_bal = st.toggle("Had Negative Balance Before Application?", value=False)

            monthly_payment = loan_amt / duration
            inst_ratio = (monthly_payment / d_row["avg_salary"]) * 100

            sample = pd.DataFrame([{
                "amount": loan_amt,
                "duration": duration,
                "payments": monthly_payment,
                "instalment_to_salary": inst_ratio,
                "account_age_days": acct_age_days,
                "client_age": client_age,
                "avg_salary": d_row["avg_salary"],
                "unemployment_96": d_row["unemployment_96"],
                "urban_ratio": d_row["urban_ratio"],
            }])

            ml_prob = float(clf.predict_proba(sample)[0, 1]) * 100
            if neg_bal:
                verdict_bg, verdict_title, verdict_note = RED, "AUTO-REJECT / ESCALATE TO CREDIT COMMITTEE", "Hard early-warning trigger: 27 of 27 historical loans with prior negative balance defaulted (100% rate)."
                final_prob = max(ml_prob, 92.0)
            elif ml_prob >= 45 or (loan_amt > 210000 and inst_ratio > 62):
                verdict_bg, verdict_title, verdict_note = AMBER, "MANUAL REVIEW — HIGH RISK", "Require collateral, shorter duration, or lower principal to reduce monthly payment burden."
                final_prob = ml_prob
            else:
                verdict_bg, verdict_title, verdict_note = GREEN, "APPROVE — STANDARD TERMS", "Borrower metrics sit within healthy historical default boundaries."
                final_prob = ml_prob

            st.markdown(
                f"""
                <div class="verdict-card" style="background:{verdict_bg};">
                    <div style="font-size:0.78rem; text-transform:uppercase; letter-spacing:0.06em; opacity:0.85;">Automated Decision</div>
                    <div style="font-size:1.38rem; font-weight:800; margin:4px 0;">{verdict_title}</div>
                    <div style="font-size:0.92rem; opacity:0.95;">{verdict_note}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                st.metric("Monthly Payment", f"{monthly_payment:,.0f} CZK")
            with sc2:
                st.metric("Payment / Salary", f"{inst_ratio:.1f}%")
            with sc3:
                st.metric("Estimated Default Risk", f"{final_prob:.1f}%")

        with right_out:
            st.metric("ML Model ROC-AUC (5-Fold CV)", f"{auc:.2f}")
            fig_imp = px.bar(
                imp,
                x="importance",
                y="feature",
                orientation="h",
                title="Top Default Risk Drivers (Random Forest)",
                color_discrete_sequence=["#1E3A5F"],
                height=340,
            )
            fig_imp.update_layout(yaxis={"categoryorder": "total ascending"}, margin={"l": 10, "r": 15, "t": 40, "b": 10})
            st.plotly_chart(fig_imp, use_container_width=True)

# =============================================================================
# PAGE 3: GEOGRAPHIC EXPANSION ENGINE (WHERE TO EXPAND NEXT?)
# =============================================================================
elif page == "3. Geographic Expansion Engine":
    hero(
        "Geographic Expansion Engine • 77 Czech Districts",
        "Where Should the Bank Expand Next?",
        "Balancing purchasing power, underserved market gaps, economic activity, and credit risk to allocate branches, ATMs, and marketing budgets efficiently.",
    )

    with st.sidebar.expander("Scoring Weight Simulator", expanded=True):
        use_custom = st.checkbox("Adjust Scoring Weights Live", value=False)
        wp = st.slider("Purchasing Power (%)", 0, 100, 30, 5)
        wg = st.slider("Underserved Gap (%)", 0, 100, 30, 5)
        wa = st.slider("Economic Activity (%)", 0, 100, 20, 5)
        wr = st.slider("Low Credit Risk (%)", 0, 100, 20, 5)

    active_df = score_districts(district_df, wp, wg, wa, wr) if use_custom else district_df.copy()

    sel_reg = st.sidebar.multiselect("Filter Regions", sorted(active_df["region"].unique()), default=sorted(active_df["region"].unique()))
    sel_act = st.sidebar.multiselect("Filter Action", ACTION_ORDER, default=ACTION_ORDER)
    fdf = active_df[active_df["region"].isin(sel_reg) & active_df["recommended_action"].isin(sel_act)]

    if fdf.empty:
        st.warning("No districts match the selected filters.")
        st.stop()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi("Open Branch", f"{int((fdf['recommended_action']=='Open Branch').sum())}", "High-score, low-default hubs", "kpi-green")
    with k2:
        kpi("Deploy ATM", f"{int((fdf['recommended_action']=='Deploy ATM').sum())}", "High cash-withdrawal demand", "kpi-blue")
    with k3:
        kpi("Targeted Marketing", f"{int((fdf['recommended_action']=='Targeted Marketing').sum())}", "High salary, guardrailed credit", "kpi-amber")
    with k4:
        kpi("Hold / Monitor", f"{int((fdf['recommended_action']=='Hold / Monitor').sum())}", "Saturated or low-yield markets")

    st.markdown("<br>", unsafe_allow_html=True)

    m1, m2 = st.columns(2)
    with m1:
        st.subheader("Czech Republic Expansion Map")
        mdf = fdf.dropna(subset=["lat", "lon"])
        fig_map = px.scatter_map(
            mdf,
            lat="lat",
            lon="lon",
            color="recommended_action",
            size="inhabitants",
            size_max=28,
            hover_name="district_name",
            hover_data=["expansion_score", "avg_salary", "clients_per_10k", "default_rate_pct"],
            color_discrete_map=ACTION_COLORS,
            category_orders={"recommended_action": ACTION_ORDER},
            zoom=5.7,
            center={"lat": 49.80, "lon": 15.45},
            map_style="open-street-map",
            height=430,
        )
        fig_map.update_layout(margin={"l": 0, "r": 0, "t": 10, "b": 0}, legend_title_text="Action")
        st.plotly_chart(fig_map, use_container_width=True)

    with m2:
        st.subheader("Opportunity Matrix (Golden Zone)")
        fig_mat = px.scatter(
            fdf,
            x="clients_per_10k",
            y="avg_salary",
            color="recommended_action",
            size="inhabitants",
            size_max=26,
            opacity=0.85,
            hover_name="district_name",
            hover_data=["expansion_score", "default_rate_pct", "region"],
            color_discrete_map=ACTION_COLORS,
            category_orders={"recommended_action": ACTION_ORDER},
            labels={"clients_per_10k": "Clients per 10K Inhabitants", "avg_salary": "Avg Salary (CZK)"},
            height=430,
        )
        fig_mat.update_traces(marker={"line": {"width": 1.2, "color": "#FFFFFF"}})
        fig_mat.add_vline(x=float(fdf["clients_per_10k"].mean()), line_dash="dash", line_color=MUTED)
        fig_mat.add_hline(y=float(fdf["avg_salary"].mean()), line_dash="dash", line_color=MUTED)
        ymin, ymax = float(fdf["avg_salary"].min()), float(fdf["avg_salary"].max())
        pad = max((ymax - ymin) * 0.14, 300)
        fig_mat.update_yaxes(range=[ymin - pad, ymax + pad])
        fig_mat.add_annotation(
            x=float(fdf["clients_per_10k"].min()),
            y=ymax + pad * 0.72,
            text="Golden Zone: High Salary / Low Penetration",
            showarrow=False,
            xanchor="left",
            font={"size": 11, "color": GREEN},
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor=GREEN,
            borderwidth=1,
            borderpad=4,
        )
        fig_mat.update_layout(margin={"l": 10, "r": 10, "t": 10, "b": 10}, legend_title_text="Action")
        st.plotly_chart(fig_mat, use_container_width=True)

    b1, b2 = st.columns(2)
    with b1:
        st.subheader("Top 10 Expansion Targets")
        top10 = fdf.sort_values("expansion_score", ascending=False).head(10)
        fig_t10 = px.bar(
            top10, x="expansion_score", y="district_name", orientation="h",
            color="recommended_action", text="expansion_score",
            color_discrete_map=ACTION_COLORS, height=370,
        )
        fig_t10.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        fig_t10.update_layout(yaxis={"categoryorder": "total ascending"}, margin={"l": 10, "r": 45, "t": 10, "b": 10})
        st.plotly_chart(fig_t10, use_container_width=True)

    with b2:
        st.subheader("Action Breakdown")
        ac = fdf["recommended_action"].value_counts().reset_index()
        ac.columns = ["recommended_action", "count"]
        fig_ac = px.bar(
            ac, x="count", y="recommended_action", orientation="h",
            color="recommended_action", text="count",
            color_discrete_map=ACTION_COLORS, height=370,
        )
        fig_ac.update_traces(texttemplate="%{text}", textposition="outside")
        fig_ac.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False, margin={"l": 10, "r": 45, "t": 10, "b": 10})
        st.plotly_chart(fig_ac, use_container_width=True)

    st.dataframe(
        fdf.sort_values("expansion_score", ascending=False)[
            ["rank", "district_name", "region", "expansion_score", "recommended_action", "inhabitants", "avg_salary", "clients_per_10k", "default_rate_pct", "cash_wd_per_account"]
        ],
        use_container_width=True,
        hide_index=True,
    )

# =============================================================================
# PAGE 4: ML STRATEGY & FUTURE LAB (WHAT HAPPENS NEXT?)
# =============================================================================
elif page == "4. ML Strategy & Future Lab":
    hero(
        "Predictive Strategy & ROI Simulator",
        "ML Segmentation, Future Scenarios & Capital Impact",
        "Translate analytics into board-ready numbers: estimate CZK losses prevented and simulate how macro shifts reshape district expansion priorities.",
    )

    tab_roi, tab_seg, tab_sim = st.tabs([
        "💰 Executive ROI & Loss Prevention",
        "🧩 K-Means Market Segmentation",
        "🔮 3–5 Year What-If Scenario",
    ])

    with tab_roi:
        st.subheader("How Much Capital Can Risk Controls Protect?")
        r_col1, r_col2 = st.columns([1, 1.4])
        with r_col1:
            prevent_overdraft = st.slider("Overdraft/Negative-Balance Screening Capture (%)", 0, 100, 90, 5)
            cap_large_loans = st.slider("Risk Reduction on Loans > 210K CZK (%)", 0, 60, 25, 5)
            recovery_rate = st.slider("Expected Recovery on Rejected Capital (%)", 0, 100, 100, 5)

        over_210_default_czk = float(loans_df.loc[(loans_df["amount"] > 210000) & (loans_df["is_default"] == 1), "amount"].sum())
        est_large_savings = over_210_default_czk * (cap_large_loans / 100.0)
        est_overdraft_share = default_exposure * (27 / 76) * (prevent_overdraft / 100.0) * (recovery_rate / 100.0)
        total_est_savings = min(default_exposure, est_large_savings + est_overdraft_share)

        with r_col2:
            k1, k2, k3 = st.columns(3)
            with k1:
                kpi("Current Default Loss", f"{default_exposure/1e6:.2f}M CZK", "76 defaulted loans", "kpi-red")
            with k2:
                kpi("Est. Preventable Loss", f"{total_est_savings/1e6:.2f}M CZK", f"{total_est_savings/default_exposure*100:.1f}% of defaults", "kpi-green")
            with k3:
                kpi("Projected Residual Risk", f"{(default_exposure-total_est_savings)/1e6:.2f}M CZK", "After policy controls", "kpi-blue")

            wf_df = pd.DataFrame({
                "Stage": ["Current Default Exposure", "Overdraft Screening Savings", "Large Loan Guardrail Savings", "Residual Exposure"],
                "Amount": [default_exposure / 1e6, -est_overdraft_share / 1e6, -est_large_savings / 1e6, (default_exposure - total_est_savings) / 1e6],
            })
            fig_wf = go.Figure(go.Waterfall(
                orientation="v",
                measure=["absolute", "relative", "relative", "total"],
                x=wf_df["Stage"],
                y=wf_df["Amount"],
                text=[f"{v:+.2f}M" if i in [1, 2] else f"{v:.2f}M" for i, v in enumerate(wf_df["Amount"])],
                decreasing={"marker": {"color": GREEN}},
                totals={"marker": {"color": BLUE}},
                connector={"line": {"color": "#94A3B8"}},
            ))
            fig_wf.update_layout(height=340, yaxis_title="Million CZK", margin={"l": 10, "r": 10, "t": 20, "b": 10})
            st.plotly_chart(fig_wf, use_container_width=True)

    with tab_seg:
        k = st.slider("Number of Market Segments (K)", 2, 6, 4)
        feats = [c for c in ["avg_salary", "clients_per_10k", "urban_ratio", "unemployment_96", "default_rate_pct", "cash_wd_per_account"] if c in district_df.columns]
        cdf = district_df.copy()
        X_s = StandardScaler().fit_transform(cdf[feats].fillna(cdf[feats].median()))
        cdf["cluster"] = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_s)
        order = cdf.groupby("cluster")["expansion_score"].mean().sort_values(ascending=False).index.tolist()
        names = ["A: Prime Growth Hubs", "B: Emerging Opportunities", "C: Cash-Heavy / Stable", "D: Saturated / Higher Risk", "E: Niche Markets", "F: Rural Hold"]
        cdf["segment"] = cdf["cluster"].map({cid: names[i] for i, cid in enumerate(order)})

        s1, s2 = st.columns([1.3, 1])
        with s1:
            fig_s = px.scatter(
                cdf, x="clients_per_10k", y="avg_salary", color="segment",
                size="inhabitants", hover_name="district_name",
                hover_data=["expansion_score", "default_rate_pct", "recommended_action"],
                height=410,
            )
            fig_s.update_layout(margin={"l": 10, "r": 10, "t": 10, "b": 10})
            st.plotly_chart(fig_s, use_container_width=True)
        with s2:
            prof = cdf.groupby("segment").agg(
                Districts=("district_name", "count"),
                Avg_Score=("expansion_score", "mean"),
                Avg_Salary=("avg_salary", "mean"),
                Clients_10K=("clients_per_10k", "mean"),
                Default_Pct=("default_rate_pct", "mean"),
            ).round(1).sort_values("Avg_Score", ascending=False).reset_index()
            st.dataframe(prof, use_container_width=True, hide_index=True)

    with tab_sim:
        f1, f2, f3 = st.columns(3)
        with f1:
            sal_g = st.slider("Projected Avg Salary Growth (%)", -10, 40, 12, 1)
        with f2:
            unemp_d = st.slider("Unemployment Rate Change (% pts)", -3.0, 5.0, -0.5, 0.25)
        with f3:
            cli_g = st.slider("Projected Client Acquisition Lift (%)", 0, 100, 20, 5)

        sim_df = district_df.copy()
        sim_df["avg_salary"] = sim_df["avg_salary"] * (1 + sal_g / 100)
        sim_df["unemployment_96"] = (sim_df["unemployment_96"] + unemp_d).clip(lower=0.1)
        sim_df["clients_per_10k"] = sim_df["clients_per_10k"] * (1 + cli_g / 100)
        future = score_districts(sim_df, 30, 30, 20, 20)

        comp = district_df[["district_name", "region", "expansion_score", "recommended_action"]].rename(
            columns={"expansion_score": "current_score", "recommended_action": "current_action"}
        ).merge(
            future[["district_name", "expansion_score", "recommended_action"]].rename(
                columns={"expansion_score": "projected_score", "recommended_action": "projected_action"}
            ),
            on="district_name",
        )
        comp["score_delta"] = (comp["projected_score"] - comp["current_score"]).round(1)
        shifts = comp[comp["current_action"] != comp["projected_action"]].sort_values("score_delta", ascending=False)

        fig_d = px.bar(
            comp.sort_values("score_delta", ascending=False).head(15),
            x="score_delta", y="district_name", orientation="h",
            color="projected_action", color_discrete_map=ACTION_COLORS,
            title="Top 15 Districts by Projected Score Shift",
            height=390,
        )
        fig_d.update_layout(yaxis={"categoryorder": "total ascending"}, margin={"l": 10, "r": 20, "t": 40, "b": 10})
        st.plotly_chart(fig_d, use_container_width=True)

        if not shifts.empty:
            st.markdown("#### Strategy Shifts Under This Scenario")
            st.dataframe(shifts, use_container_width=True, hide_index=True)

        st.download_button(
            "Download Future Expansion Forecast (CSV)",
            data=comp.to_csv(index=False).encode("utf-8"),
            file_name="future_expansion_forecast.csv",
            mime="text/csv",
        )

# =============================================================================
# PAGE 5: DATA GOVERNANCE, AUDIT & LIMITATIONS
# =============================================================================
else:
    hero(
        "Transparency & Methodology",
        "Data Governance, Audit Trail & Known Limitations",
        "Built for executive and jury scrutiny — documenting exactly how the 8 relational tables are joined, cleaned, and responsibly interpreted.",
    )

    st.subheader("1. Relational Data Architecture (Aggregate First, Then Merge)")
    st.markdown(
        """
- **Grain Protection:** Every fact table (`account`, `client`, `loan`, `order`, `card`, `trans`) is aggregated to `district_id` *before* merging onto `district` (77 rows), preventing many-to-many double-counting.
- **Bridge Handling:** `card` connects via `disp_id → client_id → district_id`; `account` maps to exactly one `OWNER` in `disp` (4,500 unique owners).
- **Structural Nulls Preserved:** In `trans_clean.csv` (`1,056,320` rows), 760,931 null values in `account` (counterparty account) represent cash/internal operations and are **kept as NULL** rather than replaced with `0` or dropped.
- **Jesenik Missing History:** In `district_clean.csv`, row 69 (`Jesenik`) has `NaN` for `unemployment_95` and `crimes_95` (converted from raw `'?'`); scoring models rely on complete `1996` figures (`unemployment_96`).
        """
    )

    st.subheader("2. Resolved Quality Findings")
    st.markdown(
        """
- **Excel Label Cleanup:** Raw placeholder labels observed in legacy workbook exports (`Total 43`, `Column 15`, `4,410 rows`) are replaced here with audited, business-named fields.
- **Power BI `InstalmentBand` Reconciliation:** Recomputing `payments / district.avg_salary` across all 682 loans yields a clean monotonic risk gradient (**4.7% → 7.7% → 13.7% → 18.3%**), resolving small-sample volatility in filtered views.
        """
    )

    st.subheader("3. Honest Limitations (For Jury & Stakeholder Q&A)")
    st.info(
        "• **Historical & Geographic Scope:** The underlying PKDD'99 banking dataset spans **1993–1998** in the **Czech market**. "
        "It demonstrates end-to-end methodology, governance, and decision-support architecture; production deployment requires recalibrating weights and credit models on current local banking data.\n"
        "• **Sample Size for Credit ML:** With **682 loans (76 defaults)**, Random Forest metrics should be treated as directional risk ranking signals rather than standalone automated underwriting."
    )