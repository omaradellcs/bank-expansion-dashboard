import os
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
EXEC_DATA_PATH = "executive_accounts.csv"
DISTRICT_DATA_PATHS = ["master_district_scored.csv", "district_expansion_score.csv"]
LOAN_DATA_PATH = "loan_risk_dataset.csv"

st.set_page_config(
    page_title="Bank Decision Intelligence Suite",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#0F172A"
NAVY_EXEC = "#0F2942"
NAVY_MID = "#1E3A5F"
GOLD = "#D99B26"
TEAL = "#2A9D8F"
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
        .block-container { padding-top: 1.1rem; padding-bottom: 2.5rem; }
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
        .exec-banner {
            background: linear-gradient(90deg, #0F2942 0%, #1E3A5F 70%, #274C77 100%);
            color: #FFFFFF;
            padding: 18px 26px;
            border-radius: 12px;
            border-bottom: 4px solid #D99B26;
            margin-bottom: 16px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .exec-title { font-size: 1.65rem; font-weight: 800; margin: 0; }
        .exec-sub { font-size: 0.88rem; color: #CBD5E1; margin-top: 4px; }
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
        .kpi-gold { border-top-color: #D99B26; }
        .kpi-teal { border-top-color: #2A9D8F; }
        .kpi-label {
            font-size: 0.74rem;
            font-weight: 700;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 4px;
        }
        .kpi-value {
            font-size: 1.58rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.15;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #475569;
            margin-top: 4px;
        }
        .panel-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: 0 1px 4px rgba(15, 41, 66, 0.05);
            margin-bottom: 12px;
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
        .alert-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 7px 10px;
            border-radius: 7px;
            margin-bottom: 6px;
            font-size: 0.85rem;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
        }
        .badge-ok { background: #DCFCE7; color: #166534; font-weight: 700; padding: 2px 8px; border-radius: 12px; font-size: 0.72rem; }
        .badge-warn { background: #FEF3C7; color: #92400E; font-weight: 700; padding: 2px 8px; border-radius: 12px; font-size: 0.72rem; }
        .badge-crit { background: #FEE2E2; color: #991B1B; font-weight: 700; padding: 2px 8px; border-radius: 12px; font-size: 0.72rem; }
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


def ensure_district_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["lat"] = [CZECH_COORDS.get(norm_key(n), (np.nan, np.nan))[0] for n in out["district_name"]]
    out["lon"] = [CZECH_COORDS.get(norm_key(n), (np.nan, np.nan))[1] for n in out["district_name"]]
    if "default_rate_pct" not in out.columns and {"defaulted_loans", "total_loans"}.issubset(out.columns):
        out["default_rate_pct"] = np.where(out["total_loans"] > 0, (out["defaulted_loans"] / out["total_loans"]) * 100, 0.0).round(1)
    if "cash_wd_per_account" not in out.columns:
        out["cash_wd_per_account"] = 0.0
    if "recommended_action" not in out.columns:
        sal_med = out["avg_salary"].median()
        pen_med = out["clients_per_10k"].median()
        def _pick(r):
            if r.get("priority_tier") == "High Priority" and r.get("default_rate_pct", 0) < 15:
                return "Open Branch"
            if r.get("clients_per_10k", 0) < pen_med and r.get("avg_salary", 0) > sal_med:
                return "Targeted Marketing"
            return "Hold / Monitor"
        out["recommended_action"] = out.apply(_pick, axis=1)
    if "rank" not in out.columns and "expansion_score" in out.columns:
        out["rank"] = out["expansion_score"].rank(ascending=False, method="min").astype(int)
    return out


# -----------------------------------------------------------------------------
# Data Loaders (Relative Paths for Local & Streamlit Cloud + Upload Fallback)
# -----------------------------------------------------------------------------
@st.cache_data
def load_exec(csv_bytes: bytes | None = None) -> pd.DataFrame:
    df = pd.read_csv(pd.io.common.BytesIO(csv_bytes)) if csv_bytes is not None else pd.read_csv(EXEC_DATA_PATH)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


@st.cache_data
def load_district(csv_bytes: bytes | None = None, path: str | None = None) -> pd.DataFrame:
    if csv_bytes is not None:
        df = pd.read_csv(pd.io.common.BytesIO(csv_bytes))
    else:
        df = pd.read_csv(path)
    return ensure_district_columns(df)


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


@st.cache_data
def cluster_districts(df: pd.DataFrame, k: int = 4) -> tuple[pd.DataFrame, list[str], np.ndarray]:
    feats = [c for c in ["avg_salary", "clients_per_10k", "urban_ratio", "unemployment_96", "default_rate_pct", "cash_wd_per_account"] if c in df.columns and df[c].nunique() > 1]
    cdf = df.copy()
    X_s = StandardScaler().fit_transform(cdf[feats].fillna(cdf[feats].median()))
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    cdf["cluster"] = km.fit_predict(X_s)
    order = cdf.groupby("cluster")["expansion_score"].mean().sort_values(ascending=False).index.tolist()
    names = ["A: Prime Growth Hubs", "B: Emerging Opportunities", "C: Cash-Heavy / Stable", "D: Saturated / Higher Risk", "E: Niche Markets", "F: Rural Hold"]
    cdf["segment"] = cdf["cluster"].map({cid: names[i] for i, cid in enumerate(order)})
    return cdf, feats, X_s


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
        "6. District ML Explorer (City Lookup)",
    ],
)

st.sidebar.markdown("---")
with st.sidebar.expander("Upload CSVs (Optional Override)", expanded=False):
    up_exec = st.file_uploader("executive_accounts.csv", type=["csv"])
    up_dist = st.file_uploader("master_district_scored.csv / district_expansion_score.csv", type=["csv"])
    up_loan = st.file_uploader("loan_risk_dataset.csv", type=["csv"])

# Load core district & loan datasets
found_dist_path = next((p for p in DISTRICT_DATA_PATHS if os.path.exists(p)), None)
try:
    if up_dist is not None:
        district_df = load_district(csv_bytes=up_dist.getvalue())
    elif found_dist_path is not None:
        district_df = load_district(path=found_dist_path)
    else:
        raise FileNotFoundError(DISTRICT_DATA_PATHS[0])
    loans_df = load_loans(up_loan.getvalue() if up_loan else None)
except FileNotFoundError as e:
    hero("Setup Required", "Missing Dataset File", "Upload the CSV files in the sidebar or place them beside app.py in your folder / GitHub repo.")
    st.error(f"Could not find required file: `{e.filename}`. Place `master_district_scored.csv` (or `district_expansion_score.csv`) and `loan_risk_dataset.csv` beside `app.py`.")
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
# PAGE 1: EXECUTIVE OVERVIEW (EXCEL-STYLE EXECUTIVE DASHBOARD — CLEAN & AUDITED)
# =============================================================================
if page == "1. Executive Overview":
    try:
        exec_raw = load_exec(up_exec.getvalue() if up_exec else None)
    except FileNotFoundError:
        st.markdown(
            """
            <div class="exec-banner">
                <div>
                    <div class="exec-title">Czech Bank – Executive Overview (CZK)</div>
                    <div class="exec-sub">Upload executive_accounts.csv to unlock the full Excel-style interactive overview</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.error(f"`{EXEC_DATA_PATH}` not found. Place it beside `app.py` or upload it under **Upload CSVs (Optional Override)** in the sidebar.")
        st.stop()

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎛️ Overview Filters")
    years = sorted(exec_raw["year"].dropna().astype(int).unique().tolist())
    months = sorted(exec_raw["month"].dropna().astype(int).unique().tolist())
    regions = sorted(exec_raw["region"].dropna().unique().tolist())
    tiers = ["Classic", "Gold", "Junior", "No Card"]
    freqs = sorted(exec_raw["frequency"].dropna().unique().tolist())

    sel_years = st.sidebar.multiselect("Year", years, default=years)
    sel_months = st.sidebar.multiselect("Month (1–12)", months, default=months)
    sel_tiers = st.sidebar.multiselect("Card Tier", tiers, default=tiers)
    sel_regions = st.sidebar.multiselect("Region", regions, default=regions)
    sel_freqs = st.sidebar.multiselect("Statement Frequency", freqs, default=freqs)

    df = exec_raw[
        exec_raw["year"].isin(sel_years)
        & exec_raw["month"].isin(sel_months)
        & exec_raw["card_tier"].isin(sel_tiers)
        & exec_raw["region"].isin(sel_regions)
        & exec_raw["frequency"].isin(sel_freqs)
    ].copy()

    if st.sidebar.button("↺ Reset All Filters"):
        st.rerun()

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

    total_accts_f = len(df)
    total_loan_czk = df["loan_amount"].sum()
    total_loans_f = int(df["has_loan"].sum())
    defaults_f = int(df["is_default"].sum())
    def_rate_f = (defaults_f / total_loans_f * 100) if total_loans_f > 0 else 0.0
    card_holders = int((df["card_tier"] != "No Card").sum())
    avg_salary_f = df["avg_salary"].mean()
    n_freqs = df["frequency"].nunique()

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        kpi("Total Accounts", f"{total_accts_f:,}", "Filtered bank accounts")
    with k2:
        kpi("Loan Volume (CZK)", f"{total_loan_czk/1e6:.1f}M", f"{total_loans_f:,} loans issued", "kpi-gold")
    with k3:
        kpi("Card Holders", f"{card_holders:,}", f"{card_holders/total_accts_f*100:.1f}% of accounts", "kpi-teal")
    with k4:
        kpi("Avg District Salary", f"{avg_salary_f:,.0f}", "CZK / month")
    with k5:
        kpi("Default Rate", f"{def_rate_f:.1f}%", f"{defaults_f:,} defaulted loans", "kpi-red")
    with k6:
        kpi("Statement Modes", f"{n_freqs}", "Active billing cycles", "kpi-gold")

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 1: Statement Frequency + Quarterly Trend
    r1_l, r1_r = st.columns([1, 1.8])
    with r1_l:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader("Accounts by Statement Frequency")
        freq_df = df["frequency"].value_counts().reset_index()
        freq_df.columns = ["frequency", "accounts"]
        fig_f = px.bar(
            freq_df, x="accounts", y="frequency", orientation="h",
            text="accounts", color="frequency",
            color_discrete_sequence=[NAVY_MID, GOLD, TEAL], height=290,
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

    # Row 2: Accounts by Region + Card Tier Donut + Top 8 Districts
    r2_1, r2_2, r2_3 = st.columns([1.15, 0.95, 1.15])
    with r2_1:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader("Accounts by Region")
        reg_df = df.groupby("region", as_index=False).agg(accounts=("account_id", "count")).sort_values("accounts", ascending=False)
        fig_r = px.bar(
            reg_df, x="accounts", y="region", orientation="h",
            text="accounts", color="accounts",
            color_continuous_scale=["#94A3B8", GOLD, NAVY_EXEC], height=310,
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
        fig_d.add_annotation(text=f"<b>{total_accts_f:,}</b><br>Accounts", showarrow=False, font={"size": 14, "color": NAVY_EXEC})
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
            xaxis_title="Accounts", margin={"l": 5, "r": 40, "t": 10, "b": 10},
        )
        st.plotly_chart(fig_top, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Row 3: Key Insights + Alerts + Top 5 / Bottom 5 Districts
    r3_1, r3_2, r3_3 = st.columns([1.1, 1.0, 1.1])
    top_freq_name = freq_df.iloc[0]["frequency"]
    top_freq_pct = freq_df.iloc[0]["accounts"] / total_accts_f * 100
    top_reg_name = reg_df.iloc[0]["region"]
    top_reg_pct = reg_df.iloc[0]["accounts"] / total_accts_f * 100
    top_dist_row = dist_df.sort_values("accounts", ascending=False).iloc[0]
    top_dist_pct = top_dist_row["accounts"] / total_accts_f * 100
    top2_pct = reg_df.head(2)["accounts"].sum() / total_accts_f * 100

    with r3_1:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader("Key Insights")
        st.markdown(
            f"""
- **Dominant billing mode:** `{top_freq_name}` accounts for **{top_freq_pct:.1f}%** of filtered accounts.
- **Leading region:** **{top_reg_name}** holds **{top_reg_pct:.1f}%** of total account volume.
- **Largest district:** **{top_dist_row['district_name']}** ({top_dist_row['accounts']:,} accounts, **{top_dist_pct:.1f}%**).
- **Card penetration:** **{card_holders/total_accts_f*100:.1f}%** of accounts currently hold a payment card (`{card_holders:,}` cards).
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with r3_2:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader("Portfolio Alerts")
        def alert_row(text: str, status: str, cls: str):
            st.markdown(f'<div class="alert-row"><span>{text}</span><span class="{cls}">{status}</span></div>', unsafe_allow_html=True)

        alert_row(f"Top 2 regions hold {top2_pct:.0f}% of accounts", "CHECK" if top2_pct > 35 else "OK", "badge-warn" if top2_pct > 35 else "badge-ok")
        alert_row(f"Loan default rate: {def_rate_f:.1f}%", "CRITICAL" if def_rate_f >= 10 else "OK", "badge-crit" if def_rate_f >= 10 else "badge-ok")
        alert_row(f"Card adoption: {card_holders/total_accts_f*100:.1f}%", "OPPORTUNITY" if (card_holders / total_accts_f) < 0.25 else "OK", "badge-warn" if (card_holders / total_accts_f) < 0.25 else "badge-ok")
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
                size_agg, x="loan_size_band", y="default_rate_pct", text="default_rate_pct",
                hover_data=["loans", "defaults"], color="default_rate_pct",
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
                inst_agg, x="instalment_band", y="default_rate_pct", text="default_rate_pct",
                hover_data=["loans", "defaults"], color="default_rate_pct",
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
            st_agg, names="status_desc", values="count", hole=0.55,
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
                "amount": loan_amt, "duration": duration, "payments": monthly_payment,
                "instalment_to_salary": inst_ratio, "account_age_days": acct_age_days,
                "client_age": client_age, "avg_salary": d_row["avg_salary"],
                "unemployment_96": d_row["unemployment_96"], "urban_ratio": d_row["urban_ratio"],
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
                imp, x="importance", y="feature", orientation="h",
                title="Top Default Risk Drivers (Random Forest)",
                color_discrete_sequence=["#1E3A5F"], height=340,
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
            mdf, lat="lat", lon="lon", color="recommended_action",
            size="inhabitants", size_max=28, hover_name="district_name",
            hover_data=["expansion_score", "avg_salary", "clients_per_10k", "default_rate_pct"],
            color_discrete_map=ACTION_COLORS,
            category_orders={"recommended_action": ACTION_ORDER},
            zoom=5.7, center={"lat": 49.80, "lon": 15.45},
            map_style="open-street-map", height=430,
        )
        fig_map.update_layout(margin={"l": 0, "r": 0, "t": 10, "b": 0}, legend_title_text="Action")
        st.plotly_chart(fig_map, use_container_width=True)

    with m2:
        st.subheader("Opportunity Matrix (Golden Zone)")
        fig_mat = px.scatter(
            fdf, x="clients_per_10k", y="avg_salary", color="recommended_action",
            size="inhabitants", size_max=26, opacity=0.85, hover_name="district_name",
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
            x=float(fdf["clients_per_10k"].min()), y=ymax + pad * 0.72,
            text="Golden Zone: High Salary / Low Penetration", showarrow=False,
            xanchor="left", font={"size": 11, "color": GREEN},
            bgcolor="rgba(255,255,255,0.9)", bordercolor=GREEN, borderwidth=1, borderpad=4,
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
                x=wf_df["Stage"], y=wf_df["Amount"],
                text=[f"{v:+.2f}M" if i in [1, 2] else f"{v:.2f}M" for i, v in enumerate(wf_df["Amount"])],
                decreasing={"marker": {"color": GREEN}},
                totals={"marker": {"color": BLUE}},
                connector={"line": {"color": "#94A3B8"}},
            ))
            fig_wf.update_layout(height=340, yaxis_title="Million CZK", margin={"l": 10, "r": 10, "t": 20, "b": 10})
            st.plotly_chart(fig_wf, use_container_width=True)

    with tab_seg:
        k = st.slider("Number of Market Segments (K)", 2, 6, 4)
        cdf, _, _ = cluster_districts(district_df, k=k)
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
            title="Top 15 Districts by Projected Score Shift", height=390,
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
elif page == "5. Data Governance & Audit":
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

# =============================================================================
# PAGE 6: DISTRICT ML EXPLORER (CITY-BY-CITY OPPORTUNITIES & LOAN RISK)
# =============================================================================
else:
    hero(
        "AI City & District Intelligence • 77 Czech Markets",
        "District ML Explorer: Opportunities & Loan Risk",
        "Select any district or city to inspect its full expansion potential, ML market segment, credit default risk profile, comparable peer cities, and live loan simulation.",
    )

    # Train ML models once (cached)
    clf, features, imp, auc, scored_loans = train_credit_risk_model(loans_df)
    clustered_df, cluster_feats, X_scaled = cluster_districts(district_df, k=4)

    # District Selector Row
    sel_col1, sel_col2 = st.columns([1.8, 1])
    with sel_col1:
        city_names = sorted(clustered_df["district_name"].unique().tolist())
        selected_city = st.selectbox("🔍 Choose a District / City", city_names, index=city_names.index("Hl.m. Praha") if "Hl.m. Praha" in city_names else 0)
    with sel_col2:
        region_filter_hint = clustered_df.loc[clustered_df["district_name"] == selected_city, "region"].iloc[0]
        st.info(f"**Region:** {region_filter_hint} &nbsp;|&nbsp; **ML Model CV ROC-AUC:** `{auc:.2f}`")

    row = clustered_df[clustered_df["district_name"] == selected_city].iloc[0]
    city_idx = clustered_df.index[clustered_df["district_name"] == selected_city][0]
    city_pos = list(clustered_df.index).index(city_idx)
    city_loans = scored_loans[scored_loans["district_name"] == selected_city].copy()

    # Compute risk tier & verdict banner
    city_def_rate = float(row["default_rate_pct"])
    city_ml_avg = float(city_loans["pred_default_prob"].mean() * 100) if not city_loans.empty else np.nan
    action = row["recommended_action"]
    banner_color = ACTION_COLORS.get(action, NAVY_MID)
    if city_def_rate >= 15:
        risk_badge, risk_color = "HIGH CREDIT RISK", RED
    elif city_def_rate >= 9:
        risk_badge, risk_color = "MODERATE CREDIT RISK", AMBER
    else:
        risk_badge, risk_color = "LOW CREDIT RISK", GREEN

    st.markdown(
        f"""
        <div class="verdict-card" style="background:linear-gradient(120deg, {NAVY_EXEC} 0%, {banner_color} 100%); margin-bottom:16px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                <div>
                    <div style="font-size:0.78rem; text-transform:uppercase; letter-spacing:0.08em; opacity:0.88;">
                        Rank #{int(row['rank'])} of {len(clustered_df)} • {row['segment']}
                    </div>
                    <div style="font-size:1.7rem; font-weight:800; margin:2px 0;">{selected_city} ({row['region']})</div>
                    <div style="font-size:0.95rem; opacity:0.95;">
                        Recommended Bank Strategy: <strong>{action}</strong> &nbsp;|&nbsp; Expansion Score: <strong>{row['expansion_score']:.1f} / 100</strong>
                    </div>
                </div>
                <div style="background:{risk_color}; padding:8px 16px; border-radius:20px; font-weight:800; font-size:0.82rem; letter-spacing:0.05em;">
                    {risk_badge}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 6 City KPIs
    sal_med = float(clustered_df["avg_salary"].median())
    pen_med = float(clustered_df["clients_per_10k"].median())
    sal_diff = (float(row["avg_salary"]) - sal_med) / sal_med * 100
    pen_diff = (float(row["clients_per_10k"]) - pen_med)

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        kpi("Population", f"{int(row['inhabitants']):,}", f"Urban ratio: {row['urban_ratio']:.1f}%")
    with k2:
        kpi("Avg Salary", f"{row['avg_salary']:,.0f}", f"{sal_diff:+.1f}% vs. bank median", "kpi-gold")
    with k3:
        kpi("Market Penetration", f"{row['clients_per_10k']:.1f}", f"{pen_diff:+.1f} clients/10K vs. med", "kpi-teal")
    with k4:
        cards_val = int(row["total_cards"]) if "total_cards" in row and pd.notna(row["total_cards"]) else 0
        gold_val = int(row["gold_cards"]) if "gold_cards" in row and pd.notna(row["gold_cards"]) else 0
        kpi("Bank Footprint", f"{int(row['total_accounts']):,}", f"{int(row['total_clients']):,} clients • {cards_val} cards ({gold_val} Gold)", "kpi-blue")
    with k5:
        loan_amt_m = float(row["total_loan_amount"]) / 1e6 if "total_loan_amount" in row and pd.notna(row["total_loan_amount"]) else 0.0
        kpi("Loan Exposure", f"{loan_amt_m:.2f}M", f"{int(row['total_loans'])} loans issued")
    with k6:
        ml_txt = f"ML est: {city_ml_avg:.1f}%" if pd.notna(city_ml_avg) else "No loans yet"
        kpi("Default Rate", f"{city_def_rate:.1f}%", f"{int(row['defaulted_loans'])} defaults • {ml_txt}", "kpi-red" if city_def_rate >= 15 else ("kpi-amber" if city_def_rate >= 9 else "kpi-green"))

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 1: Radar Opportunity Benchmark vs Bank Median + Map Highlight
    o_col, m_col = st.columns([1.2, 1])
    with o_col:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader("Opportunity Profile vs. Bank Median")
        pp = float(minmax(clustered_df["avg_salary"]).iloc[city_pos] * 100)
        ug = float(minmax(clustered_df["clients_per_10k"], invert=True).iloc[city_pos] * 100)
        ea = float(((minmax(clustered_df["urban_ratio"]) + minmax(clustered_df["entrepreneurs_per_1000"])) / 2).iloc[city_pos] * 100)
        cs = float((1 - (0.6 * minmax(clustered_df["unemployment_96"]) + 0.4 * minmax(clustered_df["default_rate_pct"]))).iloc[city_pos] * 100)

        categories = ["Purchasing Power", "Underserved Gap", "Economic Activity", "Credit Safety"]
        city_vals = [pp, ug, ea, cs]
        med_vals = [50, 50, 50, 50]

        fig_rad = go.Figure()
        fig_rad.add_trace(go.Scatterpolar(r=med_vals + [med_vals[0]], theta=categories + [categories[0]], fill="toself", name="Bank Median (50)", line={"color": "#94A3B8", "dash": "dash"}, fillcolor="rgba(148,163,184,0.18)"))
        fig_rad.add_trace(go.Scatterpolar(r=city_vals + [city_vals[0]], theta=categories + [categories[0]], fill="toself", name=selected_city, line={"color": GOLD, "width": 3}, fillcolor="rgba(217,155,38,0.28)"))
        fig_rad.update_layout(polar={"radialaxis": {"visible": True, "range": [0, 100]}}, height=330, margin={"l": 35, "r": 35, "t": 20, "b": 20}, legend={"orientation": "h", "y": -0.15, "x": 0.2})
        st.plotly_chart(fig_rad, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with m_col:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader(f"Location Map: {selected_city}")
        map_df = clustered_df.dropna(subset=["lat", "lon"]).copy()
        map_df["Highlight"] = np.where(map_df["district_name"] == selected_city, f"Selected: {selected_city}", "Other Districts")
        map_df["dot_size"] = np.where(map_df["district_name"] == selected_city, 24, 9)
        fig_city_map = px.scatter_map(
            map_df, lat="lat", lon="lon", color="Highlight", size="dot_size", size_max=26,
            hover_name="district_name",
            hover_data=["expansion_score", "recommended_action", "default_rate_pct"],
            color_discrete_map={f"Selected: {selected_city}": GOLD, "Other Districts": "#94A3B8"},
            zoom=6.2,
            center={"lat": float(row["lat"]) if pd.notna(row["lat"]) else 49.80, "lon": float(row["lon"]) if pd.notna(row["lon"]) else 15.45},
            map_style="open-street-map", height=330,
        )
        fig_city_map.update_layout(margin={"l": 0, "r": 0, "t": 10, "b": 0}, legend={"orientation": "h", "y": 1.02, "x": 0})
        st.plotly_chart(fig_city_map, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Row 2: Actionable Opportunities + Live Loan Risk Simulator for THIS City
    g_col, r_col = st.columns(2)
    with g_col:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader("🚀 Actionable Opportunities in This City")
        p75_pen = float(clustered_df["clients_per_10k"].quantile(0.75))
        potential_new_clients = max(0, int(((p75_pen - float(row["clients_per_10k"])) / 10000.0) * float(row["inhabitants"])))
        cards_per_100 = float(row["cards_per_100_clients"]) if "cards_per_100_clients" in row and pd.notna(row["cards_per_100_clients"]) else 0.0
        target_card_pct = float(clustered_df["cards_per_100_clients"].quantile(0.75)) if "cards_per_100_clients" in clustered_df.columns else 20.0
        card_gap = max(0, int(((target_card_pct - cards_per_100) / 100.0) * float(row["total_clients"])))
        loan_pen = float(row["loan_penetration_pct"]) if "loan_penetration_pct" in row and pd.notna(row["loan_penetration_pct"]) else 0.0

        st.markdown(
            f"""
- **Client Acquisition Headroom:** Reaching the bank's 75th-percentile penetration (`{p75_pen:.1f}` clients/10K) unlocks approximately **+{potential_new_clients:,} new clients** here.
- **Card Cross-Sell Potential:** Current card density is **{cards_per_100:.1f} per 100 clients** (75th-pct benchmark: `{target_card_pct:.1f}`), representing **~{card_gap:,} potential new cards**.
- **Loan Penetration:** **{loan_pen:.1f}%** of accounts hold a loan (`{int(row['total_loans'])}` loans totaling `{float(row.get('total_loan_amount', 0)):,.0f}` CZK).
- **Local Economy:** Unemployment (1996) is **{row['unemployment_96']:.2f}%** with **{int(row['entrepreneurs_per_1000'])} entrepreneurs / 1,000** residents.
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with r_col:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader(f"🤖 Live Loan Risk Check — {selected_city}")
        sl1, sl2 = st.columns(2)
        with sl1:
            sim_amt = st.slider("Loan Amount (CZK)", 10000, 500000, 150000, step=10000, key="city_loan_amt")
            sim_dur = st.selectbox("Duration (Months)", [12, 24, 36, 48, 60], index=2, key="city_loan_dur")
        with sl2:
            sim_age = st.slider("Client Age", 18, 75, 36, key="city_client_age")
            sim_tenure = st.slider("Account Age (Days)", 30, 1800, 400, step=30, key="city_acct_age")
        sim_neg = st.checkbox("Applicant previously had a negative balance?", value=False, key="city_neg_bal")

        sim_pay = sim_amt / sim_dur
        sim_ratio = (sim_pay / float(row["avg_salary"])) * 100
        sim_sample = pd.DataFrame([{
            "amount": sim_amt, "duration": sim_dur, "payments": sim_pay,
            "instalment_to_salary": sim_ratio, "account_age_days": sim_tenure,
            "client_age": sim_age, "avg_salary": float(row["avg_salary"]),
            "unemployment_96": float(row["unemployment_96"]), "urban_ratio": float(row["urban_ratio"]),
        }])
        sim_prob = float(clf.predict_proba(sim_sample)[0, 1]) * 100
        if sim_neg:
            sim_prob = max(sim_prob, 92.0)
            st.error(f"**AUTO-REJECT (Est. Risk: {sim_prob:.1f}%)** — Historical overdraft signal = 100% default rate (27/27 loans).")
        elif sim_prob >= 45:
            st.warning(f"**MANUAL REVIEW (Est. Risk: {sim_prob:.1f}%)** — Monthly payment (`{sim_pay:,.0f}` CZK) is **{sim_ratio:.1f}%** of local avg salary.")
        else:
            st.success(f"**APPROVE — STANDARD TERMS (Est. Risk: {sim_prob:.1f}%)** — Monthly payment (`{sim_pay:,.0f}` CZK) is **{sim_ratio:.1f}%** of local avg salary.")
        st.markdown("</div>", unsafe_allow_html=True)

    # Row 3: Comparable Peer Cities (ML Nearest Neighbors) + District Loan Records
    p_col, l_col = st.columns([1.05, 1.15])
    with p_col:
        st.subheader("Closest Peer Districts (ML Similarity)")
        dists = np.linalg.norm(X_scaled - X_scaled[city_pos], axis=1)
        peers = clustered_df.copy()
        peers["similarity_dist"] = dists
        peers = peers[peers["district_name"] != selected_city].sort_values("similarity_dist").head(5)
        st.dataframe(
            peers[["district_name", "region", "expansion_score", "recommended_action", "default_rate_pct", "avg_salary"]],
            use_container_width=True, hide_index=True,
        )

    with l_col:
        st.subheader(f"Historical Loans in {selected_city} ({len(city_loans)})")
        if city_loans.empty:
            st.info("No historical loans recorded in this district yet.")
        else:
            show_l = city_loans[["loan_id", "amount", "duration", "payments", "instalment_to_salary", "status_desc", "pred_default_prob"]].copy()
            show_l["pred_default_prob"] = (show_l["pred_default_prob"] * 100).round(1)
            show_l.columns = ["Loan ID", "Amount (CZK)", "Months", "Payment", "Pay/Salary %", "Status", "ML Risk %"]
            st.dataframe(show_l.sort_values("ML Risk %", ascending=False), use_container_width=True, hide_index=True, height=220)

    # Export single-city executive report CSV
    export_cols = [c for c in ["rank", "district_name", "region", "segment", "expansion_score", "recommended_action", "inhabitants", "urban_ratio", "avg_salary", "unemployment_96", "entrepreneurs_per_1000", "total_accounts", "total_clients", "clients_per_10k", "total_loans", "total_loan_amount", "defaulted_loans", "default_rate_pct"] if c in clustered_df.columns]
    st.download_button(
        f"📥 Download {selected_city} ML Profile (CSV)",
        data=clustered_df.loc[clustered_df["district_name"] == selected_city, export_cols].to_csv(index=False).encode("utf-8"),
        file_name=f"{norm_key(selected_city).replace(' ', '_')}_ml_brief.csv",
        mime="text/csv",
    )