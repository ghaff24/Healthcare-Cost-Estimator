# ================================================================
#   💊 HEALTHCARE COST ESTIMATOR — STREAMLIT APP
#   "Estimate your yearly healthcare cost and discover the
#    lifestyle factors increasing your medical expenses."
#
#   pip install streamlit scikit-learn pandas numpy joblib plotly
#   Run: streamlit run app.py
# ================================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib, os
import plotly.graph_objects as go

# ── PAGE CONFIG ─────────────────────────────────────────────────
st.set_page_config(
    page_title="Healthcare Cost Estimator",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── GLOBAL CSS ──────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1,h2,h3 { font-family: 'Syne', sans-serif !important; }

.stApp { background: #0d1117; color: #e6edf3; }

section[data-testid="stSidebar"] { background: #161b22 !important; border-right:1px solid #30363d; }
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div { color: #c9d1d9 !important; }

.hero {
    background: linear-gradient(135deg,#1f2d3d 0%,#0d1117 60%,#1a1f2e 100%);
    border:1px solid #30363d; border-radius:20px;
    padding:2.5rem 3rem; margin-bottom:1.5rem; position:relative; overflow:hidden;
}
.hero::before {
    content:""; position:absolute; top:-60px; right:-60px;
    width:220px; height:220px;
    background:radial-gradient(circle,rgba(88,166,255,0.12) 0%,transparent 70%);
    border-radius:50%;
}
.hero-title { font-family:'Syne',sans-serif; font-size:2.1rem; font-weight:800; color:#e6edf3; margin:0 0 0.4rem 0; line-height:1.2; }
.hero-sub   { font-size:1rem; color:#8b949e; margin:0; }

.cost-card { border-radius:16px; padding:2rem 2.5rem; text-align:center; margin-bottom:1rem; }
.cost-card-low  { background:linear-gradient(135deg,#0d2818,#0f3f22); border:1.5px solid #3fb950; }
.cost-card-mid  { background:linear-gradient(135deg,#2a1f00,#3d2d00); border:1.5px solid #d29922; }
.cost-card-high { background:linear-gradient(135deg,#2d0f0f,#3d1515); border:1.5px solid #f85149; }
.cost-amount { font-family:'Syne',sans-serif; font-size:3.2rem; font-weight:800; line-height:1; margin:0.3rem 0; }
.cost-label  { font-size:0.85rem; color:#8b949e; text-transform:uppercase; letter-spacing:0.1em; }
.cost-range  { font-size:0.95rem; color:#8b949e; margin-top:0.4rem; }

.risk-badge { display:inline-block; padding:0.35rem 1.1rem; border-radius:999px; font-weight:600; font-size:0.85rem; letter-spacing:0.05em; }
.risk-low       { background:#0d2818; color:#3fb950; border:1px solid #3fb950; }
.risk-medium    { background:#2a1f00; color:#d29922; border:1px solid #d29922; }
.risk-high      { background:#2d0f0f; color:#f85149; border:1px solid #f85149; }
.risk-very-high { background:#3d0f20; color:#ff7bac; border:1px solid #ff7bac; }

.section-header {
    font-family:'Syne',sans-serif; font-size:1.05rem; font-weight:700;
    color:#58a6ff; text-transform:uppercase; letter-spacing:0.08em;
    margin:1.5rem 0 0.8rem 0; padding-bottom:0.4rem; border-bottom:1px solid #21262d;
}

.info-card { background:#161b22; border:1px solid #30363d; border-radius:12px; padding:1.1rem 1.3rem; margin-bottom:0.7rem; }
.info-card-title { font-weight:600; font-size:0.95rem; margin-bottom:0.3rem; }
.info-card-body  { font-size:0.88rem; color:#8b949e; line-height:1.5; }

.tip-card {
    background:#0d2035; border-left:3px solid #58a6ff;
    border-radius:0 10px 10px 0; padding:0.9rem 1.1rem;
    margin-bottom:0.6rem; font-size:0.9rem; color:#c9d1d9;
}

.metric-grid { display:flex; gap:0.8rem; flex-wrap:wrap; }
.metric-box { background:#161b22; border:1px solid #30363d; border-radius:12px; padding:1rem 1.3rem; flex:1; min-width:120px; }
.metric-box .val { font-family:'Syne',sans-serif; font-size:1.5rem; font-weight:700; color:#58a6ff; }
.metric-box .lbl { font-size:0.78rem; color:#8b949e; margin-top:0.2rem; }

hr { border-color:#21262d !important; }
</style>
""", unsafe_allow_html=True)


# ── MODEL LOADER ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    missing = [f for f in ["insurance_model.pkl","feature_names.pkl"] if not os.path.exists(f)]
    if missing:
        st.error(f"Missing files: {missing}. Run the Colab notebook first and download the .pkl files.")
        st.stop()
    mdl   = joblib.load("insurance_model.pkl")
    feats = joblib.load("feature_names.pkl")
    meta  = joblib.load("model_meta.pkl") if os.path.exists("model_meta.pkl") else {}
    return mdl, feats, meta

model, feature_names, meta = load_model()


# ── HELPERS ─────────────────────────────────────────────────────
def build_input(age, sex, bmi, children, smoker):
    s = 1 if smoker == "yes" else 0
    row = {
        "age": age,
        "sex": 1 if sex == "male" else 0,
        "bmi": bmi,
        "children": children,
        "smoker": s,
        "obese": 1 if bmi >= 30 else 0,
        "age_group": 0 if age <= 30 else (1 if age <= 45 else 2),
        "smoker_obese": s * (1 if bmi >= 30 else 0),
        "smoker_age": s * age,
        "bmi_squared": bmi ** 2,
        "age_squared": age ** 2,
        "has_children": 1 if children > 0 else 0,
    }
    df = pd.DataFrame([row])
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0
    return df[feature_names]

def classify_risk(pred, smoker, bmi, age):
    score = 0
    if smoker == "yes": score += 3
    if bmi >= 35:       score += 2
    elif bmi >= 30:     score += 1
    if age >= 55:       score += 2
    elif age >= 45:     score += 1
    if pred > 30000:    score += 2
    elif pred > 15000:  score += 1
    if score >= 6:   return "Very High", "risk-very-high", "🔴"
    elif score >= 4: return "High",      "risk-high",      "🟠"
    elif score >= 2: return "Medium",    "risk-medium",    "🟡"
    else:            return "Low",       "risk-low",       "🟢"

def cost_breakdown(pred, smoker, bmi, children):
    base         = pred * 0.35
    smoke_cost   = pred * 0.38 if smoker == "yes" else 0
    obesity_cost = pred * 0.15 if bmi >= 30 else (pred * 0.05 if bmi >= 25 else 0)
    age_cost     = pred * 0.10
    family_cost  = children * pred * 0.03
    other        = max(0, pred - base - smoke_cost - obesity_cost - age_cost - family_cost)
    return {
        "Base Health Costs":  round(base),
        "Smoking Surcharge":  round(smoke_cost),
        "Weight-Related":     round(obesity_cost),
        "Age-Related":        round(age_cost),
        "Family Coverage":    round(family_cost),
        "Other Factors":      round(other),
    }


# ── SIDEBAR ─────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 👤 Your Profile")
    st.markdown("---")
    age      = st.slider("🎂 Age", 18, 64, 32)
    sex      = st.radio("⚧ Sex", ["male", "female"], horizontal=True)
    bmi      = st.slider("⚖️ BMI", 10.0, 55.0, 26.0, 0.1, help="Normal: 18.5–24.9")
    children = st.slider("👶 Dependents", 0, 5, 0)
    smoker   = st.radio("🚬 Do you smoke?", ["no", "yes"], horizontal=True)
    st.markdown("---")

    with st.expander("🔄 Compare with another profile"):
        cmp_age    = st.slider("Age (compare)",    18, 64, 45, key="c_age")
        cmp_bmi    = st.slider("BMI (compare)",    10.0, 55.0, 32.0, 0.1, key="c_bmi")
        cmp_smoker = st.radio("Smoker (compare)", ["no","yes"], horizontal=True, key="c_smoke")
        cmp_kids   = st.slider("Children (compare)", 0, 5, 2, key="c_child")

    st.markdown("---")
    go_btn = st.button("💡 Estimate My Costs", use_container_width=True, type="primary")


# ── HERO ────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-title">💊 Healthcare Cost Estimator</div>
  <p class="hero-sub">Estimate your yearly medical expenses and discover the lifestyle factors driving your costs — powered by ML trained on 1,338 insurance records.</p>
</div>
""", unsafe_allow_html=True)


# ── MAIN ────────────────────────────────────────────────────────
if not go_btn:
    c1, c2, c3, c4 = st.columns(4)
    c1.info("💰 **Cost Estimate**\nYearly charge prediction in $")
    c2.info("⚠️ **Risk Category**\nLow → Very High scoring")
    c3.info("📊 **Cost Breakdown**\nWhat's driving your expenses")
    c4.info("🛡️ **Reduction Tips**\nPersonalised cost-saving advice")
    st.markdown("---")
    st.markdown("### 👈 Fill in your profile on the left and click **Estimate My Costs**")

else:
    inp  = build_input(age, sex, bmi, children, smoker)
    pred = max(1000.0, float(model.predict(inp)[0]))

    risk_label, risk_cls, risk_icon = classify_risk(pred, smoker, bmi, age)
    breakdown = cost_breakdown(pred, smoker, bmi, children)

    # ── SECTION 1: COST CARD + GAUGE + RISK ────────────────────
    st.markdown('<div class="section-header">💰 Your Estimated Yearly Healthcare Cost</div>', unsafe_allow_html=True)
    col_main, col_right = st.columns([1.6, 1], gap="large")

    with col_main:
        card_cls = "cost-card-low" if pred < 8000 else ("cost-card-mid" if pred < 20000 else "cost-card-high")
        color    = "#3fb950"       if pred < 8000 else ("#d29922"       if pred < 20000 else "#f85149")
        st.markdown(f"""
        <div class="cost-card {card_cls}">
            <div class="cost-label">Estimated Yearly Healthcare Cost</div>
            <div class="cost-amount" style="color:{color}">${pred:,.0f}</div>
            <div class="cost-range">±${pred*0.15:,.0f} confidence interval &nbsp;|&nbsp; Monthly: ~${pred/12:,.0f}</div>
        </div>""", unsafe_allow_html=True)

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=pred,
            number={"prefix":"$","font":{"size":28,"color":"#e6edf3"}},
            gauge={
                "axis":{"range":[0,65000],"tickcolor":"#8b949e","tickfont":{"color":"#8b949e"}},
                "bar":{"color":color},
                "bgcolor":"#161b22","bordercolor":"#30363d",
                "steps":[
                    {"range":[0,8000],"color":"#0d2818"},
                    {"range":[8000,20000],"color":"#2a1f00"},
                    {"range":[20000,65000],"color":"#2d0f0f"},
                ],
                "threshold":{"line":{"color":"#58a6ff","width":3},"thickness":0.8,"value":pred}
            },
            domain={"x":[0,1],"y":[0,1]}
        ))
        fig_gauge.update_layout(paper_bgcolor="#0d1117",font={"color":"#e6edf3"},
                                height=220,margin=dict(t=20,b=10,l=30,r=30))
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_right:
        st.markdown('<div class="section-header">⚠️ Risk Category</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div style="text-align:center;padding:1.5rem 0;">
            <div style="font-size:3.5rem;">{risk_icon}</div>
            <div style="margin-top:0.8rem;"><span class="risk-badge {risk_cls}">{risk_label} Risk</span></div>
            <div style="font-size:0.85rem;color:#8b949e;margin-top:1rem;line-height:1.6;">
                Based on age, BMI, smoking status, and predicted cost level.
            </div>
        </div>""", unsafe_allow_html=True)

        bmi_cat = "Underweight" if bmi<18.5 else ("Normal" if bmi<25 else ("Overweight" if bmi<30 else "Obese"))
        st.markdown('<div class="section-header">📌 Profile Snapshot</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="metric-grid">
            <div class="metric-box"><div class="val">{age}</div><div class="lbl">Age</div></div>
            <div class="metric-box"><div class="val">{bmi:.1f}</div><div class="lbl">BMI · {bmi_cat}</div></div>
        </div>
        <div class="metric-grid" style="margin-top:0.8rem">
            <div class="metric-box"><div class="val">{'🚬 Yes' if smoker=='yes' else '✅ No'}</div><div class="lbl">Smoker</div></div>
            <div class="metric-box"><div class="val">{children}</div><div class="lbl">Dependents</div></div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── SECTION 2: LIFESTYLE INSIGHTS ──────────────────────────
    st.markdown('<div class="section-header">🔬 Lifestyle Insights — What\'s Driving Your Costs</div>', unsafe_allow_html=True)
    i1, i2, i3 = st.columns(3)

    with i1:
        if smoker == "yes":
            st.markdown("""<div class="info-card"><div class="info-card-title" style="color:#f85149">🚬 Smoking — #1 Cost Driver</div>
            <div class="info-card-body">Smokers pay <b>3–4× more</b> in healthcare costs. This is the model's strongest predictor. Quitting can save you <b>$10,000–$25,000/year</b>.</div></div>""", unsafe_allow_html=True)
        else:
            st.markdown("""<div class="info-card"><div class="info-card-title" style="color:#3fb950">✅ Non-Smoker — Great Advantage</div>
            <div class="info-card-body">Not smoking is the single best thing for your healthcare costs. You're already saving thousands per year compared to smokers.</div></div>""", unsafe_allow_html=True)

    with i2:
        if bmi >= 30:
            st.markdown(f"""<div class="info-card"><div class="info-card-title" style="color:#d29922">⚖️ BMI {bmi:.1f} — Obese Range</div>
            <div class="info-card-body">Obesity raises costs through diabetes, cardiovascular disease, and joint issues. Each BMI point above 30 adds roughly <b>$300–$500/year</b>.</div></div>""", unsafe_allow_html=True)
        elif bmi >= 25:
            st.markdown(f"""<div class="info-card"><div class="info-card-title" style="color:#d29922">⚠️ BMI {bmi:.1f} — Overweight</div>
            <div class="info-card-body">In the overweight range. Reducing BMI below 25 through diet and exercise could meaningfully lower future health costs.</div></div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""<div class="info-card"><div class="info-card-title" style="color:#3fb950">✅ BMI {bmi:.1f} — Healthy Weight</div>
            <div class="info-card-body">Your BMI is in the healthy range. Maintaining this weight keeps weight-related healthcare costs low.</div></div>""", unsafe_allow_html=True)

    with i3:
        if age >= 50:
            st.markdown(f"""<div class="info-card"><div class="info-card-title" style="color:#d29922">🎂 Age {age} — Senior Risk Zone</div>
            <div class="info-card-body">Healthcare costs rise steeply after 50. Preventive screenings and a healthy lifestyle now can significantly slow cost growth.</div></div>""", unsafe_allow_html=True)
        elif age >= 35:
            st.markdown(f"""<div class="info-card"><div class="info-card-title" style="color:#58a6ff">🎂 Age {age} — Mid-Life Stage</div>
            <div class="info-card-body">Costs start to climb in middle age. Lifestyle changes now have the highest long-term ROI — diet and exercise pay dividends for decades.</div></div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""<div class="info-card"><div class="info-card-title" style="color:#3fb950">🎂 Age {age} — Young & Low Risk</div>
            <div class="info-card-body">Age is on your side. Building healthy habits now will compound into major savings later in life.</div></div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── SECTION 3: COST BREAKDOWN DASHBOARD ────────────────────
    st.markdown('<div class="section-header">📊 Cost Breakdown Dashboard</div>', unsafe_allow_html=True)
    bd1, bd2 = st.columns([1.2, 1], gap="large")

    with bd1:
        labels = list(breakdown.keys())
        values = list(breakdown.values())
        pie_colors = ["#58a6ff","#f85149","#d29922","#3fb950","#a371f7","#79c0ff"]
        fig_pie = go.Figure(go.Pie(
            labels=labels, values=values, hole=0.55,
            marker=dict(colors=pie_colors, line=dict(color="#0d1117",width=2)),
            textfont=dict(color="#e6edf3",size=12),
            hovertemplate="<b>%{label}</b><br>$%{value:,.0f} · %{percent}<extra></extra>"
        ))
        fig_pie.add_annotation(text=f"${pred:,.0f}", x=0.5, y=0.5,
                               font=dict(size=18,color="#e6edf3",family="Syne"),showarrow=False)
        fig_pie.update_layout(paper_bgcolor="#0d1117",font=dict(color="#e6edf3"),
                              legend=dict(font=dict(color="#c9d1d9"),bgcolor="#0d1117"),
                              margin=dict(t=10,b=10,l=10,r=10),height=300)
        st.plotly_chart(fig_pie, use_container_width=True)

    with bd2:
        st.markdown('<div style="margin-top:1rem;"></div>', unsafe_allow_html=True)
        for (k, v), c in zip(breakdown.items(), pie_colors):
            pct = v / pred * 100 if pred > 0 else 0
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;align-items:center;
                        padding:0.5rem 0;border-bottom:1px solid #21262d;">
                <span style="color:{c};font-weight:500;font-size:0.9rem;">■ {k}</span>
                <span style="color:#e6edf3;font-weight:600;">${v:,} <span style="color:#8b949e;font-size:0.8rem;">({pct:.0f}%)</span></span>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── SECTION 4: PROFILE COMPARISON ──────────────────────────
    st.markdown('<div class="section-header">🔄 Profile Comparison</div>', unsafe_allow_html=True)

    cmp_inp  = build_input(cmp_age, sex, cmp_bmi, cmp_kids, cmp_smoker)
    cmp_pred = max(1000.0, float(model.predict(cmp_inp)[0]))
    diff     = pred - cmp_pred
    diff_pct = diff / cmp_pred * 100 if cmp_pred else 0

    cc1, cc2, cc3 = st.columns(3)
    cc1.metric("Your Estimated Cost",  f"${pred:,.0f}")
    cc2.metric("Comparison Profile",   f"${cmp_pred:,.0f}")
    cc3.metric("Difference",           f"${abs(diff):,.0f}", delta=f"{diff_pct:+.1f}%", delta_color="inverse")

    fig_bar = go.Figure(go.Bar(
        x=["Your Profile", "Comparison Profile"],
        y=[pred, cmp_pred],
        marker_color=["#58a6ff","#d29922"],
        text=[f"${pred:,.0f}", f"${cmp_pred:,.0f}"],
        textposition="outside", textfont=dict(color="#e6edf3")
    ))
    fig_bar.update_layout(paper_bgcolor="#0d1117",plot_bgcolor="#161b22",
                          font=dict(color="#e6edf3"),
                          yaxis=dict(gridcolor="#21262d",tickprefix="$"),
                          xaxis=dict(gridcolor="#21262d"),
                          margin=dict(t=30,b=10,l=10,r=10),height=260,showlegend=False)
    st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("---")

    # ── SECTION 5: WHAT-IF SIMULATOR ───────────────────────────
    st.markdown('<div class="section-header">🧪 What-If Cost Simulator</div>', unsafe_allow_html=True)
    st.markdown("See how specific lifestyle changes would affect your estimated yearly cost:")

    sims = {"📍 Current estimate": pred}
    if smoker == "yes":
        sims["🚭 If you quit smoking"] = max(1000.0, float(model.predict(build_input(age, sex, bmi, children, "no"))[0]))
    if bmi >= 25:
        nb = max(18.5, bmi - 5)
        sims[f"🏃 If BMI drops to {nb:.1f}"] = max(1000.0, float(model.predict(build_input(age, sex, nb, children, smoker))[0]))
    if age < 55:
        sims[f"⏩ In 10 years (age {min(64,age+10)})"] = max(1000.0, float(model.predict(build_input(min(64,age+10), sex, bmi, children, smoker))[0]))
    if smoker == "yes" and bmi >= 25:
        sims["🌟 Quit smoking + healthy weight"] = max(1000.0, float(model.predict(build_input(age, sex, max(18.5,bmi-5), children, "no"))[0]))

    sims_s = dict(sorted(sims.items(), key=lambda x: x[1]))
    sim_colors = ["#3fb950" if v < pred else ("#f85149" if v > pred else "#58a6ff") for v in sims_s.values()]

    fig_sim = go.Figure(go.Bar(
        x=list(sims_s.values()), y=list(sims_s.keys()),
        orientation="h", marker_color=sim_colors,
        text=[f"${v:,.0f}" for v in sims_s.values()],
        textposition="outside", textfont=dict(color="#e6edf3")
    ))
    fig_sim.update_layout(paper_bgcolor="#0d1117",plot_bgcolor="#161b22",
                          font=dict(color="#e6edf3"),
                          xaxis=dict(gridcolor="#21262d",tickprefix="$"),
                          yaxis=dict(gridcolor="#21262d"),
                          margin=dict(t=10,b=10,l=10,r=100),height=280,showlegend=False)
    st.plotly_chart(fig_sim, use_container_width=True)

    st.markdown("---")

    # ── SECTION 6: HOW TO REDUCE COSTS ─────────────────────────
    st.markdown('<div class="section-header">🛡️ How to Reduce Your Healthcare Costs</div>', unsafe_allow_html=True)

    tips = []
    if smoker == "yes":
        tips.append(("🚭","Quit smoking","The #1 action. Smokers pay 3–4× more. Cessation programs and nicotine replacement can save you $10,000–$25,000/year in healthcare costs."))
    if bmi >= 30:
        tips.append(("🥗","Reduce BMI below 30","Each BMI unit reduction lowers risk for diabetes, hypertension, and cardiovascular disease. Even a 5% weight loss yields measurable savings."))
    elif bmi >= 25:
        tips.append(("🏃","Reach a healthy weight","Moving from overweight to normal BMI reduces costs for preventable conditions. Aim for 30 min moderate exercise 5× per week."))
    if age >= 40:
        tips.append(("🩺","Schedule preventive screenings","Annual physicals and cancer screenings catch issues early — when treatment is cheapest. Many are covered 100% by insurance."))
    if children > 2:
        tips.append(("📋","Use an HSA account","With multiple dependents, a Health Savings Account reduces taxable income while covering medical costs efficiently."))
    tips += [
        ("💊","Use generic medications","Generic drugs are bioequivalent to brand names but cost 80–85% less. Always ask your doctor for generic alternatives."),
        ("🏥","Choose in-network providers","Out-of-network care costs 2–3× more. Use your insurer's provider search before every appointment."),
        ("🧘","Manage stress actively","Chronic stress contributes to heart disease, obesity, and mental health costs. Meditation and exercise both reduce long-term healthcare utilization."),
        ("🛌","Prioritise sleep (7–9 hours)","Sleep deprivation is linked to obesity, diabetes, and cardiovascular disease. Poor sleep can add hundreds to yearly health costs."),
    ]

    t1, t2 = st.columns(2)
    for i, (icon, title, body) in enumerate(tips):
        col = t1 if i % 2 == 0 else t2
        col.markdown(f"""
        <div class="tip-card">
            <div style="font-weight:600;margin-bottom:0.3rem;color:#c9d1d9;">{icon} {title}</div>
            <div style="color:#8b949e;font-size:0.875rem;line-height:1.5;">{body}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── SECTION 7: MODEL INFO ───────────────────────────────────
    with st.expander("ℹ️ About the Model & Data"):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Model",           meta.get("best_model_name","Linear Regression"))
        m2.metric("R² Score",        f"{meta.get('R2',0):.3f}")
        m3.metric("Mean Abs Error",  f"${meta.get('MAE',0):,.0f}")
        m4.metric("Training Records","1,338")
        st.markdown("**Dataset:** Medical Cost Personal Dataset (Kaggle) · **Features:** age, sex, BMI, children, smoker + engineered terms · **Disclaimer:** Educational ML model — not medical or financial advice.")

# ── FOOTER ──────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""<div style="text-align:center;color:#484f58;font-size:0.8rem;padding:0.5rem 0;">
📂 <a href="https://www.kaggle.com/datasets/mirichoi0218/insurance" style="color:#58a6ff;">Medical Cost Personal Dataset — Kaggle</a>
&nbsp;|&nbsp; Built with Streamlit + Plotly &nbsp;|&nbsp; Educational purposes only
</div>""", unsafe_allow_html=True)
