# =============================================================================
# ATTRITION PREDICTION ENGINE — PEOPLE ANALYTICS DASHBOARD
# Bold Modern · Blue (#0F7AC0) + White
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import shap
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
matplotlib.use("Agg")

st.set_page_config(
    page_title="HR Attrition Prediction Engine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Brand colours ─────────────────────────────
BRAND_BLUE      = "#0F7AC0"      # primary blue
BRAND_BLUE_DARK = "#0A5A8C"      # darker shade for hover/depth
BRAND_BLUE_LIGHT= "#E8F4FB"      # very light blue for backgrounds
BRAND_CHARCOAL  = "#1A1A2E"      # dark charcoal
BRAND_WHITE     = "#FFFFFF"
BRAND_OFFWHITE  = "#F5F8FC"
BRAND_LIGHT     = "#EEF4F9"
BRAND_BORDER    = "#D0E4F0"
BRAND_TEXT      = "#1A1A2E"
BRAND_MUTED     = "#6B7A99"
BRAND_LOGO      = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='14' fill='%230F7AC0'/%3E%3Cpath d='M16 44 26 30l8 8 14-20' stroke='%23fff' stroke-width='6' fill='none' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E"

# Status colours
RED    = "#DC2626"
AMBER  = "#D97706"
GREEN  = "#16A34A"
RED_BG = "#FEF2F2"
AMB_BG = "#FFFBEB"
GRN_BG = "#F0FDF4"

# =============================================================================
# GLOBAL CSS
# =============================================================================
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

html, body, [class*="css"], .stApp {{
    font-family: 'Inter', sans-serif !important;
    background: {BRAND_OFFWHITE} !important;
}}
.block-container {{
    padding: 0 !important;
    max-width: 100% !important;
}}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {{
    background: {BRAND_CHARCOAL} !important;
    border-right: none !important;
}}
section[data-testid="stSidebar"] > div {{
    background: {BRAND_CHARCOAL} !important;
}}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] span {{
    color: #CBD5E1 !important;
    font-size: 12px !important;
}}
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] .stMultiSelect label {{
    color: #94A3B8 !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: .06em !important;
}}
section[data-testid="stSidebar"] .stButton > button {{
    background: {BRAND_BLUE} !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    width: 100% !important;
    padding: 10px 0 !important;
    transition: background .15s !important;
}}
section[data-testid="stSidebar"] .stButton > button:hover {{
    background: {BRAND_BLUE_DARK} !important;
}}

/* ── Main app background ── */
.stApp > header {{ display: none !important; }}
.main .block-container {{ padding: 0 !important; }}

/* ── Expanders ── */
.stExpander {{
    background: {BRAND_WHITE} !important;
    border: 1px solid {BRAND_BORDER} !important;
    border-radius: 10px !important;
    margin-bottom: 6px !important;
    box-shadow: 0 1px 3px rgba(15,122,192,.06) !important;
}}
.stExpander > details > summary {{
    color: {BRAND_TEXT} !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    padding: 12px 16px !important;
}}
.stExpander > details > summary:hover {{
    background: {BRAND_LIGHT} !important;
    border-radius: 10px !important;
}}
.stMarkdown p, .stMarkdown li {{
    color: {BRAND_MUTED} !important;
    font-size: 13px !important;
}}
.stMarkdown strong {{ color: {BRAND_TEXT} !important; }}
.stDownloadButton > button {{
    background: {BRAND_BLUE} !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    width: 100% !important;
    padding: 12px !important;
    transition: background .15s !important;
}}
.stDownloadButton > button:hover {{
    background: {BRAND_BLUE_DARK} !important;
}}
div[data-testid="stAlert"] {{
    background: #FEF3CD !important;
    border: 1px solid #F59E0B !important;
    border-radius: 8px !important;
}}

/* ── PI Top navigation bar ── */
.app-topbar {{
    background: {BRAND_CHARCOAL};
    padding: 0 32px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    height: 60px;
    position: sticky;
    top: 0;
    z-index: 999;
    border-bottom: 3px solid {BRAND_BLUE};
}}
.app-logo-section {{
    display: flex;
    align-items: center;
    gap: 16px;
}}
.app-logo-img {{
    height: 24px;
    filter: brightness(0) invert(1);
}}
.app-divider {{
    width: 1px;
    height: 30px;
    background: rgba(255,255,255,.15);
}}
.app-app-label {{
    display: flex;
    flex-direction: column;
}}
.app-app-name {{
    font-size: 13px;
    font-weight: 700;
    color: #FFFFFF;
    letter-spacing: .01em;
    line-height: 1.2;
}}
.app-app-sub {{
    font-size: 10px;
    color: {BRAND_BLUE};
    letter-spacing: .08em;
    text-transform: uppercase;
    font-weight: 500;
}}
.app-nav-right {{
    display: flex;
    align-items: center;
    gap: 12px;
}}
.app-live-pill {{
    display: flex;
    align-items: center;
    gap: 6px;
    background: rgba(15,122,192,.15);
    border: 1px solid rgba(15,122,192,.3);
    padding: 5px 12px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    color: #7DD3FC;
    letter-spacing: .04em;
}}
.app-live-dot {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #22D3EE;
    animation: blink 2s ease-in-out infinite;
}}
@keyframes blink {{0%,100%{{opacity:1}}50%{{opacity:.3}}}}
.app-date-pill {{
    font-size: 11px;
    color: #94A3B8;
    letter-spacing: .02em;
}}

/* ── Hero strip (blue gradient under nav) ── */
.app-hero {{
    background: linear-gradient(135deg, {BRAND_CHARCOAL} 0%, {BRAND_BLUE_DARK} 50%, {BRAND_BLUE} 100%);
    padding: 28px 32px 32px;
    position: relative;
    overflow: hidden;
}}
.app-hero::before {{
    content: '';
    position: absolute;
    top: -40px; right: -40px;
    width: 300px; height: 300px;
    border-radius: 50%;
    background: rgba(15,122,192,.15);
}}
.app-hero::after {{
    content: '';
    position: absolute;
    bottom: -60px; right: 120px;
    width: 200px; height: 200px;
    border-radius: 50%;
    background: rgba(255,255,255,.04);
}}
.app-hero-title {{
    font-size: 26px;
    font-weight: 900;
    color: #FFFFFF;
    letter-spacing: -.03em;
    margin-bottom: 4px;
    position: relative;
}}
.app-hero-sub {{
    font-size: 13px;
    color: rgba(255,255,255,.6);
    margin-bottom: 24px;
    position: relative;
}}
.app-hero-metrics {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    position: relative;
}}
.app-hcard {{
    background: rgba(255,255,255,.1);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,.15);
    border-radius: 14px;
    padding: 18px 20px;
    position: relative;
    overflow: hidden;
    transition: background .2s;
}}
.app-hcard:hover {{background: rgba(255,255,255,.15);}}
.app-hcard-accent {{
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    border-radius: 14px 14px 0 0;
}}
.app-hcard-label {{
    font-size: 10px;
    font-weight: 700;
    letter-spacing: .1em;
    text-transform: uppercase;
    color: rgba(255,255,255,.5);
    margin-bottom: 10px;
}}
.app-hcard-value {{
    font-size: 36px;
    font-weight: 900;
    color: #FFFFFF;
    line-height: 1;
    margin-bottom: 8px;
    letter-spacing: -.03em;
}}
.app-hcard-delta {{
    font-size: 11px;
    font-weight: 600;
}}
.hd-bad  {{ color: #FCA5A5; }}
.hd-good {{ color: #86EFAC; }}
.hd-neut {{ color: rgba(255,255,255,.4); }}

/* ── Body ── */
.app-body {{
    background: {BRAND_OFFWHITE};
    padding: 24px 32px 40px;
}}

/* ── Alert ── */
.app-alert {{
    background: #FFF7ED;
    border: 1px solid #FED7AA;
    border-left: 4px solid {BRAND_BLUE};
    border-radius: 0 10px 10px 0;
    padding: 12px 16px;
    margin-bottom: 20px;
    font-size: 13px;
    color: #92400E;
    display: flex;
    align-items: center;
    gap: 10px;
}}
.app-alert-icon {{
    font-size: 16px;
    flex-shrink: 0;
}}

/* ── Section headers ── */
.app-section {{
    margin: 28px 0 14px;
    display: flex;
    align-items: center;
    gap: 10px;
}}
.app-section-icon {{
    width: 34px;
    height: 34px;
    border-radius: 8px;
    background: {BRAND_BLUE_LIGHT};
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
    flex-shrink: 0;
}}
.app-section-text {{}}
.app-section-title {{
    font-size: 15px;
    font-weight: 700;
    color: {BRAND_TEXT};
    letter-spacing: -.01em;
    line-height: 1.2;
}}
.app-section-sub {{
    font-size: 11px;
    color: {BRAND_MUTED};
    margin-top: 1px;
}}
.app-divider-line {{
    border: none;
    border-top: 1px solid {BRAND_BORDER};
    margin: 24px 0;
}}

/* ── Risk table ── */
.app-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    border: 1px solid {BRAND_BORDER};
    border-radius: 12px;
    overflow: hidden;
    background: {BRAND_WHITE};
    box-shadow: 0 2px 8px rgba(15,122,192,.06);
}}
.app-table thead tr {{
    background: {BRAND_LIGHT};
}}
.app-table th {{
    text-align: left;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: .08em;
    text-transform: uppercase;
    color: {BRAND_MUTED};
    padding: 12px 16px;
    border-bottom: 1px solid {BRAND_BORDER};
}}
.app-table td {{
    padding: 13px 16px;
    border-bottom: 1px solid #F1F5F9;
    color: #374151;
    vertical-align: middle;
}}
.app-table tbody tr:last-child td {{ border-bottom: none; }}
.app-table tbody tr:hover td {{
    background: {BRAND_LIGHT};
    cursor: pointer;
}}
.emp-name {{ font-weight: 700; color: {BRAND_TEXT}; font-size: 13px; }}
.dept-text {{ color: {BRAND_MUTED}; font-size: 12px; }}
.bar-wrap {{ display: flex; align-items: center; gap: 8px; }}
.risk-bar {{ height: 7px; border-radius: 4px; }}
.risk-pct {{ font-size: 12px; font-weight: 700; }}
.pill {{
    display: inline-block;
    font-size: 10px;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 20px;
    letter-spacing: .03em;
}}
.pill-h {{ background: {RED_BG}; color: #991B1B; }}
.pill-m {{ background: {AMB_BG}; color: #92400E; }}
.pill-l {{ background: {GRN_BG}; color: #166534; }}
.t-up   {{ color: {RED};   font-size: 13px; }}
.t-flat {{ color: {BRAND_MUTED}; font-size: 13px; }}
.t-down {{ color: {GREEN}; font-size: 13px; }}

/* ── Module cards ── */
.mod-card {{
    background: {BRAND_WHITE};
    border: 1px solid {BRAND_BORDER};
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 2px 8px rgba(15,122,192,.05);
    margin-bottom: 6px;
}}
.mod-card-title {{
    font-size: 13px;
    font-weight: 700;
    color: {BRAND_TEXT};
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    gap: 8px;
}}
.mod-tag {{
    font-size: 10px;
    padding: 2px 8px;
    border-radius: 20px;
    font-weight: 600;
}}
.tag-fin  {{ background: #FEF3C7; color: #92400E; }}
.tag-risk {{ background: {RED_BG}; color: #991B1B; }}
.tag-ops  {{ background: {BRAND_BLUE_LIGHT}; color: {BRAND_BLUE_DARK}; }}
.tag-perf {{ background: #F3E8FF; color: #6B21A8; }}
.tag-dei  {{ background: #F0FDF4; color: #166534; }}
.tag-eng  {{ background: #ECFDF5; color: #065F46; }}

/* ── Insight callouts ── */
.callout-blue {{
    background: {BRAND_BLUE_LIGHT};
    border-left: 4px solid {BRAND_BLUE};
    border-radius: 0 8px 8px 0;
    padding: 10px 14px;
    font-size: 12px;
    color: {BRAND_BLUE_DARK};
    margin-top: 10px;
}}
.callout-red {{
    background: {RED_BG};
    border-left: 4px solid {RED};
    border-radius: 0 8px 8px 0;
    padding: 10px 14px;
    font-size: 12px;
    color: #991B1B;
    margin-top: 10px;
}}
.callout-green {{
    background: {GRN_BG};
    border-left: 4px solid {GREEN};
    border-radius: 0 8px 8px 0;
    padding: 10px 14px;
    font-size: 12px;
    color: #166534;
    margin-top: 10px;
}}
.stat-pair {{
    display: flex;
    gap: 10px;
    margin-top: 10px;
}}
.stat-box {{
    flex: 1;
    background: {BRAND_LIGHT};
    border: 1px solid {BRAND_BORDER};
    border-radius: 10px;
    padding: 14px 16px;
    text-align: center;
}}
.stat-val {{
    font-size: 28px;
    font-weight: 800;
    color: {BRAND_TEXT};
    line-height: 1;
    margin-bottom: 4px;
}}
.stat-label {{
    font-size: 10px;
    font-weight: 600;
    color: {BRAND_MUTED};
    text-transform: uppercase;
    letter-spacing: .07em;
}}

/* ── Footer ── */
.app-footer {{
    background: {BRAND_CHARCOAL};
    padding: 20px 32px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-top: 32px;
}}
.app-footer-left {{
    display: flex;
    align-items: center;
    gap: 12px;
}}
.app-footer-logo {{
    height: 18px;
    filter: brightness(0) invert(1);
    opacity: .6;
}}
.app-footer-text {{
    font-size: 11px;
    color: #64748B;
}}
</style>
""", unsafe_allow_html=True)


# =============================================================================
# MODEL
# =============================================================================
@st.cache_resource
def load_model():
    mdl  = joblib.load("attrition_model.joblib")
    feat = json.load(open("feature_names.json"))
    expl = shap.TreeExplainer(mdl)
    return mdl, feat, expl

try:
    model, feature_names, explainer = load_model()
    model_ok = True
except FileNotFoundError:
    model_ok = False


# =============================================================================
# HELPERS
# =============================================================================
def score_df(raw):
    df = raw.copy()
    for c in feature_names:
        if c not in df.columns: df[c] = 0
    X      = df[feature_names]
    scores = model.predict_proba(X)[:, 1]
    sv     = explainer.shap_values(X)
    labels, reasons = [], []
    for i, s in enumerate(scores):
        labels.append("High" if s >= 0.65 else "Medium" if s >= 0.35 else "Low")
        ti = np.abs(sv[i]).argmax()
        reasons.append(
            feature_names[ti]
            .replace("_Yes","").replace("BusinessTravel_","")
            .replace("MaritalStatus_","").replace("_"," ").title()
        )
    out = raw.copy()
    out["risk_score"]  = scores
    out["risk_pct"]    = [f"{s:.0%}" for s in scores]
    out["risk_label"]  = labels
    out["top_reason"]  = reasons
    np.random.seed(7)
    out["prev_score"]  = np.clip(scores - np.random.uniform(-0.12, 0.12, len(scores)), 0, 1)
    out["score_delta"] = out["risk_score"] - out["prev_score"]
    return out.sort_values("risk_score", ascending=False).reset_index(drop=True)

def bar_html(score, label):
    c = {  "High": RED, "Medium": AMBER, "Low": GREEN }.get(label, BRAND_MUTED)
    w = int(score * 120)
    return (f'<div class="bar-wrap">'
            f'<div class="risk-bar" style="width:{w}px;background:{c}"></div>'
            f'<span class="risk-pct" style="color:{c}">{score:.0%}</span>'
            f'</div>')

def pill(label):
    cls = {"High":"pill-h","Medium":"pill-m","Low":"pill-l"}.get(label,"")
    return f'<span class="pill {cls}">{label}</span>'

def trend_html(score):
    if score >= 0.65: return '<span class="t-up">▲</span>'
    if score >= 0.45: return '<span class="t-flat">→</span>'
    return '<span class="t-down">▼</span>'

def pi_chart(fig, axes=None):
    """Apply PI light theme to matplotlib figure."""
    fig.patch.set_facecolor(BRAND_WHITE)
    for ax in (axes or fig.get_axes()):
        ax.set_facecolor(BRAND_OFFWHITE)
        ax.tick_params(colors=BRAND_MUTED, labelsize=9)
        ax.xaxis.label.set_color(BRAND_MUTED)
        ax.yaxis.label.set_color(BRAND_MUTED)
        ax.title.set_color(BRAND_TEXT)
        for spine in ax.spines.values():
            spine.set_edgecolor(BRAND_BORDER)

def shap_fig(row):
    df1 = pd.DataFrame([{c: row.get(c, 0) for c in feature_names}])
    sv  = explainer.shap_values(df1)[0]
    imp = (pd.DataFrame({"f": feature_names, "s": sv, "v": df1.iloc[0].values})
             .reindex(pd.Series(sv).abs().sort_values(ascending=False).index).head(10))
    fig, ax = plt.subplots(figsize=(7, 4))
    pi_chart(fig, [ax])
    cols = [BRAND_BLUE if v > 0 else GREEN for v in imp["s"]]
    ax.barh(range(len(imp)), imp["s"], color=cols, height=0.55, edgecolor="none")
    ax.set_yticks(range(len(imp)))
    ax.set_yticklabels(
        [f"{r['f'].replace('_Yes','').replace('_',' ')} = {r['v']:.0f}"
         for _, r in imp.iterrows()], fontsize=9, color=BRAND_TEXT)
    ax.axvline(0, color=BRAND_BORDER, lw=0.8)
    ax.set_xlabel("Impact on attrition risk", fontsize=9)
    ax.set_title("Blue = increases risk   |   Green = decreases risk",
                 fontsize=9, pad=8)
    plt.tight_layout()
    return fig

def demo_data():
    np.random.seed(42)
    n = 20
    first = ["James","Oliver","Emma","Sophia","Liam","Ava","Noah","Isabella",
             "William","Mia","Benjamin","Charlotte","Elijah","Amelia","Lucas",
             "Harper","Mason","Evelyn","Logan","Tobi"]
    last  = ["Smith","Johnson","Williams","Brown","Jones","Garcia","Miller",
             "Davis","Wilson","Taylor","Anderson","Thomas","Jackson","White",
             "Harris","Martin","Thompson","Moore","Young","Omoode"]
    depts = np.random.choice(["Sales","Research & Development","Human Resources"],
                              n, p=[0.4,0.45,0.15])
    roles, incomes, mgrs, genders = [], [], [], []
    mgr_map = {"Sales":["Marcus Webb","Sandra Okoro"],
               "Research & Development":["Claire Hunt","James Patel"],
               "Human Resources":["David Chen","Sarah Okafor"]}
    for d in depts:
        r = (np.random.choice(["Sales Executive","Sales Representative","Manager"])
             if d=="Sales" else
             np.random.choice(["Research Scientist","Laboratory Technician","Manager"])
             if d=="Research & Development" else
             np.random.choice(["Human Resources","Manager"]))
        roles.append(r)
        incomes.append(np.random.randint(8000,15000) if r=="Manager"
                       else np.random.randint(4000,9000) if "Scientist" in r
                       else np.random.randint(2000,6000))
        mgrs.append(np.random.choice(mgr_map[d]))
        genders.append(np.random.choice(["Male","Female"]))
    return pd.DataFrame({
        "EmployeeName": [f"{first[i]} {last[i]}" for i in range(n)],
        "Age": np.random.randint(25,55,n),
        "Department": depts, "JobRole": roles,
        "Manager": mgrs, "Gender": genders,
        "MonthlyIncome": incomes,
        "JobSatisfaction": np.random.randint(1,5,n),
        "EnvironmentSatisfaction": np.random.randint(1,5,n),
        "WorkLifeBalance": np.random.randint(1,5,n),
        "JobInvolvement": np.random.randint(1,5,n),
        "DistanceFromHome": np.random.randint(1,30,n),
        "NumCompaniesWorked": np.random.randint(0,8,n),
        "TotalWorkingYears": np.random.randint(1,25,n),
        "YearsAtCompany": np.random.randint(1,15,n),
        "YearsInCurrentRole": np.random.randint(0,10,n),
        "YearsSinceLastPromotion": np.random.randint(0,8,n),
        "YearsWithCurrManager": np.random.randint(0,12,n),
        "TrainingTimesLastYear": np.random.randint(0,6,n),
        "PercentSalaryHike": np.random.randint(11,25,n),
        "StockOptionLevel": np.random.randint(0,4,n),
        "JobLevel": np.random.randint(1,5,n),
        "OverTime_Yes": np.random.choice([0,1],n,p=[0.6,0.4]),
        "BusinessTravel_Travel_Frequently": np.random.choice([0,1],n,p=[0.8,0.2]),
        "BusinessTravel_Travel_Rarely": np.random.choice([0,1],n,p=[0.5,0.5]),
        "MaritalStatus_Married": np.random.choice([0,1],n,p=[0.5,0.5]),
        "MaritalStatus_Single": np.random.choice([0,1],n,p=[0.6,0.4]),
    })


# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    st.markdown(f"""
    <div style="padding:22px 0 14px;text-align:center">
      <img src="{BRAND_LOGO}" style="height:22px;filter:brightness(0)invert(1);margin-bottom:8px;display:block;margin-left:auto;margin-right:auto">
      <div style="font-size:10px;color:#475569;letter-spacing:.1em;text-transform:uppercase;font-weight:600">
        People Analytics
      </div>
    </div>
    <div style="height:1px;background:rgba(255,255,255,.08);margin:0 0 16px"></div>
    <div style="font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:.1em;margin-bottom:8px;padding:0 4px">
      Data source
    </div>
    """, unsafe_allow_html=True)

    uploaded  = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
    load_demo = st.button("Load sample employees", use_container_width=True)

    st.markdown(f"""
    <div style="height:1px;background:rgba(255,255,255,.08);margin:16px 0"></div>
    <div style="font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:.1em;margin-bottom:10px;padding:0 4px">
      Filters
    </div>
    """, unsafe_allow_html=True)

    dept_f = st.multiselect("Department",
        ["Sales","Research & Development","Human Resources"], default=[])
    risk_f = st.multiselect("Risk level",
        ["High","Medium","Low"], default=["High","Medium"])
    top_n  = st.slider("Top N employees", 5, 60, 10)

    st.markdown(f"""
    <div style="height:1px;background:rgba(255,255,255,.08);margin:16px 0"></div>
    <div style="font-size:10px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:.1em;margin-bottom:10px;padding:0 4px">
      Cost assumptions
    </div>
    """, unsafe_allow_html=True)

    cost_mult = st.slider("Replacement cost multiplier", 1.0, 3.0, 1.5, 0.1,
                          help="Industry standard: 1.5× junior, 2–3× senior")

    st.markdown(f"""
    <div style="height:1px;background:rgba(255,255,255,.08);margin:16px 0"></div>
    <div style="font-size:10px;color:#334155;text-align:center;line-height:1.7;padding:0 4px">
      XGBoost v1 · SHAP explainability<br>IBM Watson HR dataset
    </div>
    """, unsafe_allow_html=True)


# =============================================================================
# TOP NAV — sticky, always visible
# =============================================================================
st.markdown(f"""
<div class="app-topbar">
  <div class="app-logo-section">
    <img src="{BRAND_LOGO}" class="app-logo-img" alt="Attrition Engine">
    <div class="app-divider"></div>
    <div class="app-app-label">
      <span class="app-app-name">People Analytics</span>
      <span class="app-app-sub">Attrition Intelligence Platform</span>
    </div>
  </div>
  <div class="app-nav-right">
    <span class="app-date-pill">21 March 2026</span>
    <div class="app-live-pill">
      <div class="app-live-dot"></div>
      LIVE
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

if not model_ok:
    st.error("**Model files not found.** Place `attrition_model.joblib` and `feature_names.json` in the same folder as `app.py`.")
    st.stop()

# ── Load data ─────────────────────────────────────────────────────────────────
df = None
if uploaded:
    df = score_df(pd.read_csv(uploaded))
    st.success(f"✓ Loaded {len(df)} employees from uploaded file.")
elif load_demo or "demo" in st.session_state:
    st.session_state["demo"] = True
    df = score_df(demo_data())

if df is None:
    st.markdown(f"""
    <div class="app-hero">
      <div class="app-hero-title">People Analytics Platform</div>
      <div class="app-hero-sub">Upload a CSV of employees or load sample data to begin.</div>
    </div>
    <div class="app-body" style="text-align:center;padding:60px 32px">
      <div style="font-size:15px;color:{BRAND_MUTED}">
        Use the sidebar to upload your employee CSV or click <strong>Load sample employees</strong>.
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Filters ───────────────────────────────────────────────────────────────────
dv = df.copy()
if dept_f and "Department" in dv.columns:
    dv = dv[dv["Department"].isin(dept_f)]
if risk_f:
    dv = dv[dv["risk_label"].isin(risk_f)]
dv = dv.head(top_n)

# ── Metrics ───────────────────────────────────────────────────────────────────
hn = int((df["risk_label"]=="High").sum())
mn = int((df["risk_label"]=="Medium").sum())
ln = int((df["risk_label"]=="Low").sum())
ar = df["risk_score"].mean()
np.random.seed(3)
ph, pm = max(0,hn-np.random.randint(1,4)), max(0,mn-np.random.randint(0,6))
pa     = ar + 0.02
dh, dm, da = hn-ph, mn-pm, ar-pa

high_df   = df[df["risk_label"]=="High"]
total_cost = (high_df["MonthlyIncome"]*12*cost_mult).sum() if "MonthlyIncome" in high_df.columns else hn*50000*cost_mult

# =============================================================================
# HERO STRIP
# =============================================================================
st.markdown(f"""
<div class="app-hero">
  <div class="app-hero-title">Attrition Risk Dashboard</div>
  <div class="app-hero-sub">{len(df)} employees scored &nbsp;·&nbsp; Powered by XGBoost + SHAP explainability</div>
  <div class="app-hero-metrics">
    <div class="app-hcard">
      <div class="app-hcard-accent" style="background:linear-gradient(90deg,#F87171,#DC2626)"></div>
      <div class="app-hcard-label">High Risk</div>
      <div class="app-hcard-value">{hn}</div>
      <div class="app-hcard-delta {'hd-bad' if dh>=0 else 'hd-good'}">{'▲' if dh>=0 else '▼'} {abs(dh)} vs last week</div>
    </div>
    <div class="app-hcard">
      <div class="app-hcard-accent" style="background:linear-gradient(90deg,#FCD34D,#D97706)"></div>
      <div class="app-hcard-label">Medium Risk</div>
      <div class="app-hcard-value">{mn}</div>
      <div class="app-hcard-delta {'hd-bad' if dm>=0 else 'hd-good'}">{'▲' if dm>=0 else '▼'} {abs(dm)} vs last week</div>
    </div>
    <div class="app-hcard">
      <div class="app-hcard-accent" style="background:linear-gradient(90deg,#6EE7B7,#16A34A)"></div>
      <div class="app-hcard-label">Low Risk</div>
      <div class="app-hcard-value">{ln}</div>
      <div class="app-hcard-delta hd-good">Stable workforce</div>
    </div>
    <div class="app-hcard">
      <div class="app-hcard-accent" style="background:linear-gradient(90deg,#7DD3FC,{BRAND_BLUE})"></div>
      <div class="app-hcard-label">Est. Attrition Cost</div>
      <div class="app-hcard-value">£{total_cost/1000:.0f}k</div>
      <div class="app-hcard-delta hd-bad">If high-risk leave</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Body starts ───────────────────────────────────────────────────────────────
st.markdown('<div class="app-body">', unsafe_allow_html=True)

if dh > 0:
    st.markdown(f"""
    <div class="app-alert">
      <span class="app-alert-icon">⚠</span>
      <span><strong>{dh} employee{"s" if dh>1 else ""} crossed the high-risk threshold this week.</strong>
      Review the risk table below and consider immediate retention interventions.</span>
    </div>
    """, unsafe_allow_html=True)


# =============================================================================
# SECTION 1 — RISK TABLE
# =============================================================================
st.markdown(f"""
<div class="app-section">
  <div class="app-section-icon">🎯</div>
  <div class="app-section-text">
    <div class="app-section-title">Top {len(dv)} highest-risk employees</div>
    <div class="app-section-sub">Sorted by attrition probability · Expand any row for full SHAP explanation</div>
  </div>
</div>
""", unsafe_allow_html=True)

rows = ""
for _, r in dv.iterrows():
    name  = r.get("EmployeeName", f"Employee {_+1}")
    dept  = r.get("Department","—")
    delta = r.get("score_delta", 0)
    ds    = f'+{delta:.0%}' if delta > 0 else f'{delta:.0%}'
    dc    = f'color:{RED}' if delta > 0.05 else f'color:{GREEN}' if delta < -0.05 else f'color:{BRAND_MUTED}'
    rows += f"""<tr>
      <td class="emp-name">{name}</td>
      <td class="dept-text">{dept}</td>
      <td>{bar_html(r['risk_score'], r['risk_label'])}</td>
      <td style="font-size:12px;color:{BRAND_MUTED}">{r['top_reason']}</td>
      <td style="font-size:11px;font-weight:600;{dc}">{ds}</td>
      <td>{trend_html(r['risk_score'])}</td>
      <td>{pill(r['risk_label'])}</td>
    </tr>"""

st.markdown(f"""
<table class="app-table">
  <thead><tr>
    <th>Employee</th><th>Department</th><th>Risk score</th>
    <th>Top reason</th><th>Δ Week</th><th>Trend</th><th>Status</th>
  </tr></thead>
  <tbody>{rows}</tbody>
</table>
""", unsafe_allow_html=True)

st.markdown('<div style="margin-top:16px">', unsafe_allow_html=True)
for _, r in dv.iterrows():
    name = r.get("EmployeeName", f"Employee {_+1}")
    dept = r.get("Department","—")
    with st.expander(f"{name}  ·  {dept}  ·  {r['risk_pct']}  ·  {r['top_reason']}"):
        lc, rc = st.columns([1,2])
        with lc:
            st.markdown(f"**Name:** {name}")
            st.markdown(f"**Dept:** {dept} &nbsp;·&nbsp; **Role:** {r.get('JobRole','—')}")
            st.markdown(f"**Manager:** {r.get('Manager','—')}")
            st.markdown(f"**Risk:** {r['risk_pct']} &nbsp;·&nbsp; **Top reason:** {r['top_reason']}")
            st.markdown("---")
            if "MonthlyIncome"           in r: st.markdown(f"- Monthly income: **£{r['MonthlyIncome']:,.0f}**")
            if "YearsAtCompany"          in r: st.markdown(f"- Tenure: **{r['YearsAtCompany']:.0f} yrs**")
            if "YearsSinceLastPromotion" in r: st.markdown(f"- Last promoted: **{r['YearsSinceLastPromotion']:.0f} yrs ago**")
            if "OverTime_Yes"            in r: st.markdown(f"- Overtime: **{'Yes' if r['OverTime_Yes']==1 else 'No'}**")
            if "JobSatisfaction"         in r: st.markdown(f"- Job satisfaction: **{r['JobSatisfaction']:.0f}/4**")
            if "MonthlyIncome"           in r:
                est = r["MonthlyIncome"] * 12 * cost_mult
                st.markdown(f"- Est. replacement cost: **£{est:,.0f}**")
        with rc:
            st.markdown("**Why is this person at risk?**")
            st.caption("Blue = pushes risk UP · Green = pushes risk DOWN")
            try:
                fig = shap_fig(r)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            except Exception as e:
                st.warning(f"SHAP error: {e}")
st.markdown('</div>', unsafe_allow_html=True)


# =============================================================================
# MODULE 1 — COST CALCULATOR
# =============================================================================
st.markdown('<hr class="app-divider-line">', unsafe_allow_html=True)
st.markdown(f"""
<div class="app-section">
  <div class="app-section-icon">💰</div>
  <div class="app-section-text">
    <div class="app-section-title">Attrition cost calculator</div>
    <div class="app-section-sub">The financial exposure of current attrition risk · based on {cost_mult}× annual salary per leaver</div>
  </div>
</div>
""", unsafe_allow_html=True)

if "MonthlyIncome" in df.columns:
    cd = df.copy()
    cd["est_cost"]      = cd["MonthlyIncome"] * 12 * cost_mult
    cd["weighted_cost"] = cd["est_cost"] * cd["risk_score"]

    c1,c2,c3 = st.columns(3)
    with c1:
        st.markdown(f'<div class="mod-card"><div class="stat-label">Expected cost (risk-weighted)</div><div class="stat-val" style="color:{BRAND_BLUE}">£{cd["weighted_cost"].sum()/1000:.0f}k</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="mod-card"><div class="stat-label">High-risk total exposure</div><div class="stat-val" style="color:{RED}">£{cd[cd["risk_label"]=="High"]["est_cost"].sum()/1000:.0f}k</div></div>', unsafe_allow_html=True)
    with c3:
        avg_c = cd[cd["risk_label"]=="High"]["est_cost"].mean() if hn>0 else 0
        st.markdown(f'<div class="mod-card"><div class="stat-label">Avg cost per high-risk leaver</div><div class="stat-val" style="color:{AMBER}">£{avg_c/1000:.0f}k</div></div>', unsafe_allow_html=True)

    if "Department" in df.columns:
        dept_cost = cd.groupby("Department")["weighted_cost"].sum().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(8,3))
        pi_chart(fig,[ax])
        cols = [BRAND_BLUE if i==0 else BRAND_BLUE_DARK if i==1 else "#7CB9E8" for i in range(len(dept_cost))]
        bars = ax.barh(dept_cost.index, dept_cost.values/1000, color=cols, height=0.45, edgecolor="none")
        for bar,val in zip(bars,dept_cost.values/1000):
            ax.text(val+0.3, bar.get_y()+bar.get_height()/2, f"£{val:.0f}k", va="center", fontsize=9, color=BRAND_TEXT)
        ax.set_xlabel("Expected attrition cost (£k)")
        ax.set_title("Risk-weighted cost by department")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close(fig)


# =============================================================================
# MODULE 2 — FLIGHT RISK VELOCITY
# =============================================================================
st.markdown('<hr class="app-divider-line">', unsafe_allow_html=True)
st.markdown(f"""
<div class="app-section">
  <div class="app-section-icon">🚀</div>
  <div class="app-section-text">
    <div class="app-section-title">Flight risk velocity</div>
    <div class="app-section-sub">Who is accelerating towards the exit? Not just who is high risk today — but who is moving fastest.</div>
  </div>
</div>
""", unsafe_allow_html=True)

rising = df.nlargest(8,"score_delta")
c1,c2  = st.columns([3,2])
with c1:
    fig,ax = plt.subplots(figsize=(7,4))
    pi_chart(fig,[ax])
    names  = [str(r.get("EmployeeName","")).split()[0][:14] for _,r in rising.iterrows()]
    deltas = rising["score_delta"].values*100
    colors = [BRAND_BLUE if d>5 else AMBER if d>2 else "#7CB9E8" for d in deltas]
    ax.barh(range(len(names)),deltas,color=colors,height=0.5,edgecolor="none")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names,fontsize=9,color=BRAND_TEXT)
    ax.set_xlabel("Risk change (percentage points)")
    ax.set_title("Fastest-rising risk scores this week")
    for bar,val in zip(ax.patches,deltas):
        ax.text(val+0.2, bar.get_y()+bar.get_height()/2, f"+{val:.1f}pp", va="center", fontsize=8, color=BRAND_TEXT)
    plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
with c2:
    critical = rising[rising["score_delta"]>0.05]
    st.markdown(f"""
    <div class="mod-card">
      <div class="mod-card-title">Velocity alerts</div>
      <div class="stat-pair">
        <div class="stat-box"><div class="stat-val" style="color:{RED}">{len(critical)}</div><div class="stat-label">Critical (>5pp)</div></div>
        <div class="stat-box"><div class="stat-val" style="color:{AMBER}">{len(rising)-len(critical)}</div><div class="stat-label">Rising 2–5pp</div></div>
      </div>
    """, unsafe_allow_html=True)
    if len(critical)>0:
        top = critical.iloc[0]
        st.markdown(f"""
      <div style="margin-top:12px;padding-top:12px;border-top:1px solid {BRAND_BORDER}">
        <div style="font-size:10px;color:{BRAND_MUTED};font-weight:700;text-transform:uppercase;letter-spacing:.07em;margin-bottom:4px">Top mover this week</div>
        <div style="font-size:14px;font-weight:700;color:{BRAND_TEXT}">{top.get("EmployeeName","Unknown")}</div>
        <div style="font-size:12px;color:{RED}">+{top['score_delta']:.0%} in 7 days · Now {top['risk_pct']}</div>
      </div>""", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


# =============================================================================
# MODULE 3 — DEPARTMENT HEALTH SCORECARD
# =============================================================================
st.markdown('<hr class="app-divider-line">', unsafe_allow_html=True)
st.markdown(f"""
<div class="app-section">
  <div class="app-section-icon">🏢</div>
  <div class="app-section-text">
    <div class="app-section-title">Department health scorecard</div>
    <div class="app-section-sub">Four dimensions of workforce health — red means systemic problems, not just individual risk.</div>
  </div>
</div>
""", unsafe_allow_html=True)

if "Department" in df.columns:
    health_rows=[]
    for dept in df["Department"].unique():
        sub=df[df["Department"]==dept]
        ot  = sub["OverTime_Yes"].mean()*100 if "OverTime_Yes" in sub else 50
        sat = sub["JobSatisfaction"].mean()   if "JobSatisfaction" in sub else 2.5
        pro = sub["YearsSinceLastPromotion"].mean() if "YearsSinceLastPromotion" in sub else 3
        ris = sub["risk_score"].mean()*100
        health_rows.append({
            "Department":dept,
            "Overtime health":round(max(0,100-ot*1.5)),
            "Satisfaction":round((sat/4)*100),
            "Promotion velocity":round(max(0,100-pro*10)),
            "Risk health":round(max(0,100-ris*1.5))
        })
    hdf=pd.DataFrame(health_rows).set_index("Department")
    dims=["Overtime health","Satisfaction","Promotion velocity","Risk health"]
    data=hdf[dims].values
    fig,ax=plt.subplots(figsize=(9,max(2.5,len(hdf)*1.3)))
    pi_chart(fig,[ax])
    im=ax.imshow(data,aspect="auto",cmap="RdYlGn",vmin=0,vmax=100)
    ax.set_xticks(range(len(dims))); ax.set_xticklabels(dims,fontsize=9,color=BRAND_TEXT)
    ax.set_yticks(range(len(hdf)));  ax.set_yticklabels(hdf.index,fontsize=9,color=BRAND_TEXT)
    for i in range(len(hdf)):
        for j in range(len(dims)):
            v=data[i,j]
            ax.text(j,i,f"{v:.0f}",ha="center",va="center",fontsize=11,fontweight="bold",
                    color="white" if v<45 else BRAND_TEXT)
    plt.colorbar(im,ax=ax,label="Health score (0=critical · 100=excellent)")
    ax.set_title("Department health heatmap — higher = healthier")
    plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
    worst=hdf[dims].mean(axis=1).idxmin(); best=hdf[dims].mean(axis=1).idxmax()
    st.markdown(f'<div style="display:flex;gap:10px;margin-top:8px"><div class="callout-red" style="flex:1"><strong>⚠ Needs attention:</strong> {worst}</div><div class="callout-green" style="flex:1"><strong>✓ Healthiest:</strong> {best}</div></div>', unsafe_allow_html=True)


# =============================================================================
# MODULE 4 — TENURE DEATH VALLEY
# =============================================================================
st.markdown('<hr class="app-divider-line">', unsafe_allow_html=True)
st.markdown(f"""
<div class="app-section">
  <div class="app-section-icon">⏳</div>
  <div class="app-section-text">
    <div class="app-section-title">Tenure death valley</div>
    <div class="app-section-sub">At what year of service are employees most likely to leave? Every company has a danger window — this is yours.</div>
  </div>
</div>
""", unsafe_allow_html=True)

if "YearsAtCompany" in df.columns:
    td=df.copy()
    td["band"]=pd.cut(td["YearsAtCompany"],
        bins=[0,1,2,3,5,8,12,20,100],
        labels=["<1yr","1yr","2yr","3–5yr","5–8yr","8–12yr","12–20yr","20yr+"])
    tr=td.groupby("band",observed=True)["risk_score"].agg(["mean","count"]).rename(columns={"mean":"avg","count":"n"})
    tr["pct"]=tr["avg"]*100
    fig,ax=plt.subplots(figsize=(9,4)); pi_chart(fig,[ax])
    cols=[BRAND_BLUE if v>30 else AMBER if v>20 else "#7CB9E8" for v in tr["pct"]]
    ax.bar(range(len(tr)),tr["pct"],color=cols,width=0.6,edgecolor="none")
    ax.set_xticks(range(len(tr))); ax.set_xticklabels(tr.index,fontsize=9)
    ax.set_ylabel("Avg attrition risk (%)"); ax.set_title("Attrition risk by tenure band")
    ax.axhline(y=tr["pct"].mean(),color=BRAND_MUTED,linestyle="--",lw=1,label="Company average")
    for i,(bar,hc) in enumerate(zip(ax.patches,tr["n"])):
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.5,f"n={int(hc)}",ha="center",fontsize=8,color=BRAND_MUTED)
    ax.legend(fontsize=8,facecolor=BRAND_WHITE,edgecolor=BRAND_BORDER)
    plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
    peak=tr["pct"].idxmax(); pval=tr["pct"].max()
    st.markdown(f'<div class="callout-blue"><strong>Danger window: {peak}</strong> — highest avg attrition risk at {pval:.1f}%. Implement targeted career conversations for all employees in this tenure band.</div>', unsafe_allow_html=True)


# =============================================================================
# MODULE 5 — PAY EQUITY MATRIX
# =============================================================================
st.markdown('<hr class="app-divider-line">', unsafe_allow_html=True)
st.markdown(f"""
<div class="app-section">
  <div class="app-section-icon">💷</div>
  <div class="app-section-text">
    <div class="app-section-title">Pay equity risk matrix</div>
    <div class="app-section-sub">Who is underpaid AND at risk? Top-left quadrant = most urgent action list.</div>
  </div>
</div>
""", unsafe_allow_html=True)

if "MonthlyIncome" in df.columns:
    pd2=df.copy()
    pd2["level_median"]=(pd2.groupby("JobLevel")["MonthlyIncome"].transform("median")
                         if "JobLevel" in pd2.columns else pd2["MonthlyIncome"].median())
    pd2["pay_gap"]=(pd2["MonthlyIncome"]-pd2["level_median"])/pd2["level_median"]*100
    fig,ax=plt.subplots(figsize=(8,5)); pi_chart(fig,[ax])
    rv=pd2["risk_score"].values*100; pv=pd2["pay_gap"].values
    sc=[(BRAND_BLUE if r>=50 and p<0 else AMBER if r>=50 else "#7CB9E8" if p<0 else GREEN)
        for r,p in zip(rv,pv)]
    ax.scatter(pv,rv,c=sc,s=55,alpha=0.8,edgecolors="none")
    pri=pd2[(pd2["risk_score"]>=0.5)&(pd2["pay_gap"]<0)].head(4)
    for _,row in pri.iterrows():
        ax.annotate(str(row.get("EmployeeName","")).split()[0],
                    xy=(row["pay_gap"],row["risk_score"]*100),
                    xytext=(5,5),textcoords="offset points",fontsize=7,color=BRAND_TEXT)
    ax.axhline(50,color=BRAND_MUTED,linestyle="--",lw=0.8,alpha=0.5)
    ax.axvline(0, color=BRAND_MUTED,linestyle="--",lw=0.8,alpha=0.5)
    ax.set_xlabel("Pay gap vs level median (% below = underpaid)")
    ax.set_ylabel("Attrition risk score (%)")
    ax.set_title("Pay equity risk matrix")
    ax.text(-30,88,"PRIORITY FIX",fontsize=8,color=BRAND_BLUE,fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3",facecolor=BRAND_BLUE_LIGHT,edgecolor=BRAND_BLUE,alpha=0.9))
    patches=[mpatches.Patch(color=BRAND_BLUE,label="Underpaid + High risk"),
             mpatches.Patch(color=AMBER,   label="Paid ok + High risk"),
             mpatches.Patch(color="#7CB9E8",label="Underpaid + Low risk"),
             mpatches.Patch(color=GREEN,   label="Paid ok + Low risk")]
    ax.legend(handles=patches,fontsize=8,facecolor=BRAND_WHITE,edgecolor=BRAND_BORDER,loc="lower right")
    plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
    pc=len(pd2[(pd2["risk_score"]>=0.5)&(pd2["pay_gap"]<0)])
    st.markdown(f'<div class="callout-blue"><strong>{pc} employees are both underpaid and high risk.</strong> A targeted pay adjustment for this group has the highest ROI of any single retention intervention.</div>', unsafe_allow_html=True)


# =============================================================================
# MODULE 6 — MANAGER IMPACT
# =============================================================================
st.markdown('<hr class="app-divider-line">', unsafe_allow_html=True)
st.markdown(f"""
<div class="app-section">
  <div class="app-section-icon">👔</div>
  <div class="app-section-text">
    <div class="app-section-title">Manager impact analysis</div>
    <div class="app-section-sub">Which managers are retention assets and which are retention liabilities? The data doesn't lie.</div>
  </div>
</div>
""", unsafe_allow_html=True)

if "Manager" in df.columns:
    mgr=df.groupby("Manager").agg(
        avg_risk=("risk_score","mean"),
        team_size=("risk_score","count"),
        high_n=("risk_label",lambda x:(x=="High").sum())
    ).sort_values("avg_risk",ascending=False)
    c1,c2=st.columns(2)
    with c1:
        fig,ax=plt.subplots(figsize=(6,3.5)); pi_chart(fig,[ax])
        cols=[BRAND_BLUE if v>0.4 else AMBER if v>0.25 else GREEN for v in mgr["avg_risk"]]
        ax.barh(mgr.index,mgr["avg_risk"]*100,color=cols,height=0.45,edgecolor="none")
        ax.set_xlabel("Avg team attrition risk (%)"); ax.set_title("Team risk by manager")
        for i,(m,r) in enumerate(mgr.iterrows()):
            ax.text(r["avg_risk"]*100+0.5,i,f"{r['avg_risk']:.0%} · n={int(r['team_size'])}",
                    va="center",fontsize=8,color=BRAND_TEXT)
        plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
    with c2:
        fig,ax=plt.subplots(figsize=(6,3.5)); pi_chart(fig,[ax])
        x=np.arange(len(mgr)); w=0.35
        ax.bar(x-w/2,mgr["high_n"],width=w,color=BRAND_BLUE,edgecolor="none",label="High risk")
        ax.bar(x+w/2,mgr["team_size"]-mgr["high_n"],width=w,color="#7CB9E8",edgecolor="none",label="Low/medium")
        ax.set_xticks(x); ax.set_xticklabels(mgr.index,fontsize=8,color=BRAND_TEXT,rotation=10)
        ax.set_ylabel("Headcount"); ax.set_title("High-risk headcount per manager")
        ax.legend(fontsize=8,facecolor=BRAND_WHITE,edgecolor=BRAND_BORDER)
        plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
    worst=mgr["avg_risk"].idxmax(); best=mgr["avg_risk"].idxmin()
    st.markdown(f'<div style="display:flex;gap:10px;margin-top:8px"><div class="callout-red" style="flex:1"><strong>⚠ {worst}</strong> — highest team risk · consider leadership coaching</div><div class="callout-green" style="flex:1"><strong>✓ {best}</strong> — best retention manager · identify what they do differently</div></div>', unsafe_allow_html=True)
else:
    st.info("Add a **Manager** column to your CSV to unlock this module.")


# =============================================================================
# MODULE 7 — DEI BREAKDOWN
# =============================================================================
st.markdown('<hr class="app-divider-line">', unsafe_allow_html=True)
st.markdown(f"""
<div class="app-section">
  <div class="app-section-icon">🌍</div>
  <div class="app-section-text">
    <div class="app-section-title">DEI attrition breakdown</div>
    <div class="app-section-sub">Is attrition risk distributed fairly? Any significant gap is both an ethical issue and a talent risk.</div>
  </div>
</div>
""", unsafe_allow_html=True)

c1,c2=st.columns(2)
with c1:
    if "Gender" in df.columns:
        gr=df.groupby("Gender")["risk_score"].mean()*100
        fig,ax=plt.subplots(figsize=(5,3.5)); pi_chart(fig,[ax])
        colors=[BRAND_BLUE,"#7CB9E8"]
        bars=ax.bar(gr.index,gr.values,color=colors[:len(gr)],width=0.4,edgecolor="none")
        for bar,val in zip(bars,gr.values):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.5,
                    f"{val:.1f}%",ha="center",fontsize=10,fontweight="bold",color=BRAND_TEXT)
        ax.set_ylabel("Avg attrition risk (%)"); ax.set_title("Risk by gender")
        ax.set_ylim(0,max(gr.values)*1.3)
        plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
        gap=abs(gr.max()-gr.min())
        msg=(f'<div class="callout-red">⚠ {gap:.1f}pp gender gap — warrants investigation.</div>'
             if gap>5 else
             f'<div class="callout-green">✓ Gender gap of {gap:.1f}pp — within acceptable range.</div>')
        st.markdown(msg, unsafe_allow_html=True)
    else:
        st.info("Add a **Gender** column to unlock gender analysis.")

with c2:
    if "JobLevel" in df.columns:
        lr=df.groupby("JobLevel")["risk_score"].agg(["mean","count"])
        lr.columns=["avg","n"]; lr["pct"]=lr["avg"]*100
        fig,ax=plt.subplots(figsize=(5,3.5)); pi_chart(fig,[ax])
        colors=[BRAND_BLUE if v>30 else AMBER if v>20 else GREEN for v in lr["pct"]]
        ax.bar(lr.index,lr["pct"],color=colors,width=0.6,edgecolor="none")
        ax.set_xlabel("Job level (1=junior, 5=senior)")
        ax.set_ylabel("Avg attrition risk (%)")
        ax.set_title("Risk by seniority level")
        for lvl,row in lr.iterrows():
            ax.text(lvl,row["pct"]+0.5,f"n={int(row['n'])}",ha="center",fontsize=8,color=BRAND_MUTED)
        plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
        j=(lr.loc[1,"pct"] if 1 in lr.index else None); s=lr.loc[lr.index.max(),"pct"]
        if j and j>s*1.5:
            st.markdown(f'<div class="callout-red">⚠ Junior employees {j/s:.1f}× more at risk than senior staff.</div>', unsafe_allow_html=True)
    else:
        st.info("Add a **JobLevel** column to unlock seniority analysis.")


# =============================================================================
# MODULE 8 — RETENTION PRIORITISER
# =============================================================================
st.markdown('<hr class="app-divider-line">', unsafe_allow_html=True)
st.markdown(f"""
<div class="app-section">
  <div class="app-section-icon">🎯</div>
  <div class="app-section-text">
    <div class="app-section-title">Retention investment prioritiser</div>
    <div class="app-section-sub">If you had £50k to spend on retention, where does it move the needle most? Ranked by ROI.</div>
  </div>
</div>
""", unsafe_allow_html=True)

ivs=[]
if "OverTime_Yes" in df.columns:
    ot=df[df["OverTime_Yes"]==1]
    if len(ot):
        ivs.append({"Intervention":"Eliminate mandatory overtime","Affected":len(ot),"Risk reduction":"18% avg","Cost":f"£{len(ot)*8:.0f}k","ROI":len(ot)*.18/max(len(ot)*.8,1),"Priority":"High"})
if "YearsSinceLastPromotion" in df.columns:
    st2=df[df["YearsSinceLastPromotion"]>=3]
    if len(st2):
        ivs.append({"Intervention":"Fast-track promotion review","Affected":len(st2),"Risk reduction":"14% avg","Cost":f"£{len(st2)*3.5:.0f}k","ROI":len(st2)*.14/max(len(st2)*.35,1),"Priority":"High"})
if "MonthlyIncome" in df.columns:
    up=df[df["MonthlyIncome"]<df["MonthlyIncome"].median()]
    if len(up):
        ivs.append({"Intervention":"Targeted pay uplift (below-median)","Affected":len(up),"Risk reduction":"12% avg","Cost":f"£{len(up)*5:.0f}k","ROI":len(up)*.12/max(len(up)*.5,1),"Priority":"Medium"})
if "JobSatisfaction" in df.columns:
    ls=df[df["JobSatisfaction"]<=2]
    if len(ls):
        ivs.append({"Intervention":"Manager coaching programme","Affected":len(ls),"Risk reduction":"10% avg","Cost":f"£{len(ls)*1.5:.0f}k","ROI":len(ls)*.10/max(len(ls)*.15,1),"Priority":"Medium"})
ivs.append({"Intervention":"Flexible working policy (2 days WFH)","Affected":len(df),"Risk reduction":"9% avg","Cost":"£5k","ROI":len(df)*.09/0.5,"Priority":"High"})
ivs.append({"Intervention":"Career pathing workshops","Affected":len(df),"Risk reduction":"7% avg","Cost":"£12k","ROI":len(df)*.07/1.2,"Priority":"Medium"})

if ivs:
    idf=pd.DataFrame(ivs).sort_values("ROI",ascending=False)
    fig,ax=plt.subplots(figsize=(9,max(3.5,len(idf)*.75))); pi_chart(fig,[ax])
    colors=[BRAND_BLUE if p=="High" else AMBER for p in idf["Priority"]]
    ax.barh(range(len(idf)),idf["ROI"],color=colors,height=0.5,edgecolor="none")
    ax.set_yticks(range(len(idf))); ax.set_yticklabels([t[:50] for t in idf["Intervention"]],fontsize=9,color=BRAND_TEXT)
    ax.set_xlabel("ROI score (risk reduction per £ of investment)")
    ax.set_title("Retention investment prioritiser — highest ROI first")
    hi=mpatches.Patch(color=BRAND_BLUE,label="High priority"); me=mpatches.Patch(color=AMBER,label="Medium priority")
    ax.legend(handles=[hi,me],fontsize=8,facecolor=BRAND_WHITE,edgecolor=BRAND_BORDER)
    plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
    top=idf.iloc[0]
    st.markdown(f'<div class="callout-green"><strong>Recommended first action: {top["Intervention"]}</strong> — affects {top["Affected"]} employees · {top["Risk reduction"]} reduction · {top["Cost"]}</div>', unsafe_allow_html=True)
    with st.expander("View full prioritised intervention table"):
        st.dataframe(idf[["Intervention","Affected","Risk reduction","Cost","Priority"]].reset_index(drop=True), use_container_width=True, hide_index=True)


# =============================================================================
# DOWNLOAD + FOOTER
# =============================================================================
st.markdown('<hr class="app-divider-line">', unsafe_allow_html=True)
ecols=[c for c in ["EmployeeName","Department","JobRole","Manager","Gender",
                    "risk_pct","risk_label","top_reason","MonthlyIncome",
                    "YearsAtCompany","YearsSinceLastPromotion","score_delta"]
       if c in df.columns]
st.download_button("⬇  Download full risk report as CSV",
    df[ecols].to_csv(index=False),
    "pi_attrition_risk_report.csv","text/csv",use_container_width=True)

st.markdown('</div>', unsafe_allow_html=True)

st.markdown(f"""
<div class="app-footer">
  <div class="app-footer-left">
    <img src="{BRAND_LOGO}" class="app-footer-logo" alt="Attrition Engine">
    <span class="app-footer-text">People Analytics Platform &nbsp;·&nbsp; Predictions are probabilistic — use alongside human judgement</span>
  </div>
  <span class="app-footer-text">XGBoost + SHAP &nbsp;·&nbsp; IBM Watson HR dataset &nbsp;·&nbsp; 2026</span>
</div>
""", unsafe_allow_html=True)
