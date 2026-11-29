import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# Set page config
st.set_page_config(
    page_title="Bank Churn & Retention Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for executive cards and sleek UI
st.markdown("""
<style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 16px;
        border-left: 5px solid #1E88E5;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .metric-value {
        font-size: 26px;
        font-weight: 700;
        color: #1a1a1a;
    }
    .metric-label {
        font-size: 13px;
        color: #666;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Data Loading & Caching
# -----------------------------------------------------------------------------
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "bank_customer_churn_cleaned.csv"

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        # Fallback to load pipeline if file not present
        from src.load_data import load_pipeline
        return load_pipeline()
    return pd.read_csv(DATA_PATH)

df_all = load_data()

# -----------------------------------------------------------------------------
# Sidebar: Global Dynamic Filters
# -----------------------------------------------------------------------------
st.sidebar.image("https://img.icons8.com/fluency/96/bank-building.png", width=64)
st.sidebar.title("Portfolio Filters")
st.sidebar.caption("Filter customer segments across both pages")

# Geography filter
selected_geo = st.sidebar.multiselect(
    "Geography",
    options=sorted(df_all["geography"].unique()),
    default=sorted(df_all["geography"].unique())
)

# Activity filter
activity_options = {"All Members": None, "Active Members Only": 1, "Inactive Members Only": 0}
selected_activity_label = st.sidebar.selectbox("Membership Status", list(activity_options.keys()))
selected_activity = activity_options[selected_activity_label]

# Age group filter
selected_age_groups = st.sidebar.multiselect(
    "Age Demographic Cohorts",
    options=sorted(df_all["age_group"].unique()),
    default=sorted(df_all["age_group"].unique())
)

# Credit tier filter
selected_credit_tiers = st.sidebar.multiselect(
    "Credit Score Tier",
    options=sorted(df_all["credit_tier"].unique()),
    default=sorted(df_all["credit_tier"].unique())
)

# Products count filter
selected_products = st.sidebar.multiselect(
    "Number of Bank Products",
    options=sorted(df_all["num_of_products"].unique()),
    default=sorted(df_all["num_of_products"].unique())
)

# Apply filters
df = df_all[
    (df_all["geography"].isin(selected_geo)) &
    (df_all["age_group"].isin(selected_age_groups)) &
    (df_all["credit_tier"].isin(selected_credit_tiers)) &
    (df_all["num_of_products"].isin(selected_products))
]
if selected_activity is not None:
    df = df[df["is_active_member"] == selected_activity]

# -----------------------------------------------------------------------------
# Top Navigation Tabs (Replicating Power BI 2-Page Executive & Drill-Down + ML Engine)
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🏛️ Page 1: Executive Overview & Risk",
    "🔍 Page 2: Drill-Down & Behavioral Drivers",
    "🎯 Page 3: Retention Simulator & Watchlist",
    "🤖 Page 4: ML Inference & SHAP Drivers"
])

# -----------------------------------------------------------------------------
# PAGE 1: EXECUTIVE VIEW & REVENUE AT RISK
# -----------------------------------------------------------------------------
with tab1:
    st.subheader("Executive Portfolio Overview & Revenue at Risk")
    st.caption("High-level KPIs, geographic concentration, and capital leakage")

    # Metrics Row
    total_cust = len(df)
    churn_cust = df["churn"].sum()
    churn_rate = (churn_cust / total_cust * 100) if total_cust > 0 else 0
    total_balance = df["balance"].sum()
    balance_at_risk = df[df["churn"] == 1]["balance"].sum()
    annual_revenue_at_risk = df[df["churn"] == 1]["estimated_annual_revenue"].sum()
    clv_at_risk = df[df["churn"] == 1]["estimated_clv"].sum()

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Customers", f"{total_cust:,}")
    with col2:
        st.metric("Churn Rate", f"{churn_rate:.2f}%", delta=f"{churn_cust:,} churned", delta_color="inverse")
    with col3:
        st.metric("Balance at Risk", f"${balance_at_risk:,.0f}", help="Total deposit base held by churned customers")
    with col4:
        st.metric("Annual Revenue Lost", f"${annual_revenue_at_risk:,.0f}", help="Estimated net interest & fees lost annually")
    with col5:
        st.metric("Cumulative CLV at Risk", f"${clv_at_risk:,.0f}", help="Total Lifetime Value exposure from churners")

    st.markdown("---")

    # Visualizations Row 1: Geography & Demographics
    row1_col1, row1_col2 = st.columns([1, 1])

    with row1_col1:
        st.markdown("##### 🌍 Geographic Churn & Balance Lost")
        geo_agg = df.groupby("geography").agg(
            total_customers=("customer_id", "count"),
            churned=("churn", "sum"),
            churn_rate=("churn", lambda x: round(x.mean() * 100, 2)),
            balance_lost=("balance", lambda x: df.loc[x.index][df.loc[x.index, "churn"] == 1]["balance"].sum())
        ).reset_index()

        fig_geo = px.bar(
            geo_agg,
            x="geography",
            y="churn_rate",
            color="churn_rate",
            text="churn_rate",
            color_continuous_scale="Reds",
            labels={"churn_rate": "Churn Rate (%)", "geography": "Country"},
            title="Churn Rate by Country (%)"
        )
        fig_geo.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig_geo.update_layout(yaxis_range=[0, max(geo_agg["churn_rate"].max() * 1.25, 40)], height=340)
        st.plotly_chart(fig_geo, use_container_width=True)

    with row1_col2:
        st.markdown("##### 👥 Age Cohort Attrition Exposure")
        age_agg = df.groupby("age_group").agg(
            customers=("customer_id", "count"),
            churn_rate=("churn", lambda x: round(x.mean() * 100, 2)),
            balance_lost=("balance", lambda x: df.loc[x.index][df.loc[x.index, "churn"] == 1]["balance"].sum())
        ).reset_index().sort_values(by="churn_rate", ascending=False)

        fig_age = px.bar(
            age_agg,
            x="age_group",
            y="churn_rate",
            color="churn_rate",
            color_continuous_scale="Oranges",
            text="churn_rate",
            labels={"churn_rate": "Churn Rate (%)", "age_group": "Age Demographic"},
            title="Churn Rate by Age Group (%)"
        )
        fig_age.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig_age.update_layout(height=340)
        st.plotly_chart(fig_age, use_container_width=True)

    # Visualizations Row 2: Balance Tiers & Credit Tiers
    row2_col1, row2_col2 = st.columns([1, 1])

    with row2_col1:
        st.markdown("##### 💳 Credit Tier vs. Churn Rate")
        credit_agg = df.groupby("credit_tier").agg(
            customers=("customer_id", "count"),
            churn_rate=("churn", lambda x: round(x.mean() * 100, 2))
        ).reset_index()

        fig_credit = px.bar(
            credit_agg,
            x="credit_tier",
            y="churn_rate",
            color="churn_rate",
            color_continuous_scale="Purples",
            text="churn_rate",
            labels={"credit_tier": "Credit Tier", "churn_rate": "Churn Rate (%)"},
            title="Churn Rate Across Credit Score Tiers"
        )
        fig_credit.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig_credit.update_layout(height=340)
        st.plotly_chart(fig_credit, use_container_width=True)

    with row2_col2:
        st.markdown("##### 💰 Balance Segment Capital Exposure")
        balance_agg = df.groupby("balance_tier").agg(
            customers=("customer_id", "count"),
            balance_lost=("balance", lambda x: df.loc[x.index][df.loc[x.index, "churn"] == 1]["balance"].sum()),
            churn_rate=("churn", lambda x: round(x.mean() * 100, 2))
        ).reset_index()

        fig_bal = px.pie(
            balance_agg,
            names="balance_tier",
            values="balance_lost",
            hole=0.45,
            title="Share of Total Deposit Base Lost ($) by Tier",
            color_discrete_sequence=px.colors.sequential.RdBu
        )
        fig_bal.update_traces(textinfo="percent+label")
        fig_bal.update_layout(height=340)
        st.plotly_chart(fig_bal, use_container_width=True)


# -----------------------------------------------------------------------------
# PAGE 2: OPERATIONAL DRILL-DOWN & BEHAVIORAL DRIVERS
# -----------------------------------------------------------------------------
with tab2:
    st.subheader("Operational Drill-Down: Behavioral & Contractual Drivers")
    st.caption("Deep-dive into product bundling limits, account activity, and tenure loyalty curves")

    col_prod, col_act = st.columns([1, 1])

    with col_prod:
        st.markdown("##### 📦 Product Bundling Paradox")
        st.info("💡 **Insight**: Holding 2 products yields the highest loyalty (7.6% churn). 3+ products show acute customer drop-off (82%–100%).")
        prod_agg = df.groupby("num_of_products").agg(
            customers=("customer_id", "count"),
            churned=("churn", "sum"),
            churn_rate=("churn", lambda x: round(x.mean() * 100, 2))
        ).reset_index()

        fig_prod = px.bar(
            prod_agg,
            x="num_of_products",
            y="churn_rate",
            color="churn_rate",
            text="churn_rate",
            color_continuous_scale="Viridis",
            labels={"num_of_products": "Number of Bank Products", "churn_rate": "Churn Rate (%)"},
            title="Churn Rate by Product Holding Count"
        )
        fig_prod.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig_prod.update_layout(height=350)
        st.plotly_chart(fig_prod, use_container_width=True)

    with col_act:
        st.markdown("##### ⚡ The Inactivity Vulnerability Multiplier")
        act_agg = df.groupby(["balance_tier", "is_active_member"]).agg(
            churn_rate=("churn", lambda x: round(x.mean() * 100, 2)),
            customer_count=("customer_id", "count")
        ).reset_index()
        act_agg["Membership"] = act_agg["is_active_member"].map({1: "Active Member", 0: "Inactive Member"})

        fig_act = px.bar(
            act_agg,
            x="balance_tier",
            y="churn_rate",
            color="Membership",
            barmode="group",
            labels={"balance_tier": "Balance Tier", "churn_rate": "Churn Rate (%)"},
            title="Active vs. Inactive Churn Rate Across Balance Tiers"
        )
        fig_act.update_layout(height=350)
        st.plotly_chart(fig_act, use_container_width=True)

    st.markdown("---")

    # Tenure Cohort Line Chart
    st.markdown("##### ⏳ Tenure Curve & Loyalty Attrition")
    tenure_agg = df.groupby(["tenure", "geography"]).agg(
        churn_rate=("churn", lambda x: round(x.mean() * 100, 2)),
        customers=("customer_id", "count")
    ).reset_index()

    fig_tenure = px.line(
        tenure_agg,
        x="tenure",
        y="churn_rate",
        color="geography",
        markers=True,
        labels={"tenure": "Tenure with Bank (Years)", "churn_rate": "Churn Rate (%)"},
        title="Churn Rate Trends Over Customer Tenure by Country"
    )
    fig_tenure.update_layout(height=360)
    st.plotly_chart(fig_tenure, use_container_width=True)


# -----------------------------------------------------------------------------
# PAGE 3: RETENTION SIMULATOR & AT-RISK WATCHLIST
# -----------------------------------------------------------------------------
with tab3:
    st.subheader("🎯 Retention Uplift Simulator & Actionable Watchlist")
    st.caption("Quantify revenue impact of proactive retention campaigns and export prioritized target lists")

    sim_col1, sim_col2 = st.columns([1, 2])

    with sim_col1:
        st.markdown("#### ⚙️ Retention Campaign Parameters")
        target_reduction = st.slider(
            "Target Churn Reduction (%)",
            min_value=5,
            max_value=40,
            value=15,
            step=5,
            help="Expected relative decrease in churn rate via targeted outreach"
        )
        retention_cost_per_cust = st.number_input(
            "Retention Incentive Cost per Customer ($)",
            min_value=10,
            max_value=500,
            value=50,
            step=10,
            help="Cost of special fee waiver, rate bump, or relationship manager outreach"
        )

        # Simulation Calculations
        saved_churners = int(churn_cust * (target_reduction / 100.0))
        saved_annual_revenue = annual_revenue_at_risk * (target_reduction / 100.0)
        saved_balance = balance_at_risk * (target_reduction / 100.0)
        campaign_cost = saved_churners * retention_cost_per_cust
        net_annual_benefit = saved_annual_revenue - campaign_cost
        roi_pct = (net_annual_benefit / campaign_cost * 100) if campaign_cost > 0 else 0

    with sim_col2:
        st.markdown("#### 📈 Projected Business Impact")
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            st.metric("Customers Retained", f"{saved_churners:,}")
        with sc2:
            st.metric("Annual Revenue Preserved", f"${saved_annual_revenue:,.0f}")
        with sc3:
            st.metric("Deposits Saved", f"${saved_balance:,.0f}")

        rc1, rc2 = st.columns(2)
        with rc1:
            st.metric("Estimated Campaign Cost", f"${campaign_cost:,.0f}")
        with rc2:
            st.metric("Net Projected ROI", f"{roi_pct:.1f}%", delta=f"+${net_annual_benefit:,.0f} Net Gain")

    st.markdown("---")

    # High-Priority At-Risk Customer Watchlist
    st.markdown("#### 📋 Prioritized Customer At-Risk Watchlist")
    st.caption("Customers who are currently inactive or in high-attrition cohorts with substantial balances")

    min_bal = st.slider("Minimum Balance ($)", 0, 200000, 80000, step=10000)
    
    watchlist_df = df[
        (df["churn"] == 1) | 
        ((df["is_active_member"] == 0) & (df["balance"] >= min_bal))
    ].sort_values(by="estimated_clv", ascending=False)

    display_cols = [
        "customer_id", "surname", "geography", "gender", "age",
        "balance", "num_of_products", "is_active_member", "credit_tier",
        "estimated_annual_revenue", "estimated_clv", "churn"
    ]
    
    st.dataframe(
        watchlist_df[display_cols].style.format({
            "balance": "${:,.2f}",
            "estimated_annual_revenue": "${:,.2f}",
            "estimated_clv": "${:,.2f}"
        }),
        height=320,
        use_container_width=True
    )

    # Download CSV button
    csv_data = watchlist_df[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Priority Watchlist as CSV",
        data=csv_data,
        file_name="bank_priority_retention_watchlist.csv",
        mime="text/csv"
    )

# -----------------------------------------------------------------------------
# PAGE 4: ML INFERENCE ENGINE & SHAP EXPLAINABILITY
# -----------------------------------------------------------------------------
with tab4:
    st.subheader("🤖 Production ML Model Scoring & Explainability")
    st.caption("Live probability scoring with the Champion XGBoost+SMOTE pipeline and SHAP attribution")

    import joblib
    MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_churn_model.joblib"
    SHAP_SUMMARY_PATH = Path(__file__).resolve().parent / "shap_summary.png"
    SHAP_BAR_PATH = Path(__file__).resolve().parent / "shap_importance_bar.png"

    ml_col1, ml_col2 = st.columns([1, 1])

    with ml_col1:
        st.markdown("#### 🧪 Live Customer Risk Evaluator")
        with st.form("ml_predict_form"):
            f_col1, f_col2 = st.columns(2)
            with f_col1:
                in_credit = st.number_input("Credit Score", min_value=300, max_value=850, value=650)
                in_geo = st.selectbox("Geography", ["France", "Germany", "Spain"], index=1)
                in_gender = st.selectbox("Gender", ["Female", "Male"])
                in_age = st.slider("Age", 18, 95, 48)
                in_tenure = st.slider("Tenure (Years)", 0, 10, 4)
            with f_col2:
                in_balance = st.number_input("Balance ($)", min_value=0.0, value=115000.0, step=1000.0)
                in_products = st.selectbox("Number of Products", [1, 2, 3, 4], index=2)
                in_card = st.selectbox("Has Credit Card?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
                in_active = st.selectbox("Is Active Member?", [0, 1], format_func=lambda x: "Active" if x == 1 else "Inactive")
                in_salary = st.number_input("Estimated Salary ($)", min_value=0.0, value=92000.0, step=1000.0)

            submitted = st.form_submit_button("⚡ Evaluate Churn Risk")

        if submitted and MODEL_PATH.exists():
            from src.features import derive_features, ALL_MODEL_FEATURES
            art = joblib.load(MODEL_PATH)
            pipe = art["pipeline"]
            opt_thresh = art.get("optimal_threshold", 0.40)

            sample_df = pd.DataFrame([{
                "credit_score": in_credit,
                "geography": in_geo,
                "gender": in_gender,
                "age": in_age,
                "tenure": in_tenure,
                "balance": in_balance,
                "num_of_products": in_products,
                "has_credit_card": in_card,
                "is_active_member": in_active,
                "estimated_salary": in_salary
            }])
            df_scored = derive_features(sample_df)
            prob = float(pipe.predict_proba(df_scored[ALL_MODEL_FEATURES])[0][1])

            st.markdown("---")
            st.markdown("#### 🎯 Prediction Results")
            res_c1, res_c2 = st.columns(2)
            with res_c1:
                st.metric("Estimated Churn Probability", f"{prob*100:.1f}%")
            with res_c2:
                if prob >= 0.60:
                    st.error("🚨 Risk Status: HIGH RISK (Likely to Churn)")
                elif prob >= 0.35:
                    st.warning("⚠️ Risk Status: MEDIUM RISK (At-Risk)")
                else:
                    st.success("✅ Risk Status: LOW RISK (Stable Customer)")

            if prob >= 0.60:
                st.info("💡 **Recommended Banker Action**: Urgent: Assign Senior Relationship Manager, schedule direct phone outreach, and offer deposit fee waiver.")
            elif prob >= 0.35:
                st.info("💡 **Recommended Banker Action**: Moderate: Trigger targeted email retention workflow with promotional interest rate bonus.")
            else:
                st.info("💡 **Recommended Banker Action**: Standard: Good candidate for premium card tier cross-sell.")

    with ml_col2:
        st.markdown("#### 🧠 Model Explainability (SHAP)")
        if SHAP_SUMMARY_PATH.exists():
            st.image(str(SHAP_SUMMARY_PATH), caption="Global SHAP Beeswarm Plot: Feature Impact on Customer Churn Probability", use_container_width=True)
        if SHAP_BAR_PATH.exists():
            st.image(str(SHAP_BAR_PATH), caption="Top 14 Drivers of Bank Customer Churn Ranked by Mean |SHAP|", use_container_width=True)

