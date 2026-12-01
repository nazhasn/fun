# =====================================================================
# Marketing AI Arena - Executive Dashboard (Streamlit app)
# All data in data.csv is synthetic (computer-generated) teaching data.
# =====================================================================
 
# ---- PART 1: Import the toolkits ------------------------------------
import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
 
# ---- PART 2: Page settings and styling ------------------------------
st.set_page_config(
    page_title="Marketing AI Arena | Executive Insights",
    page_icon=":chart_with_upwards_trend:",
    layout="wide",
)
 
st.markdown("""
<style>
.block-container {padding-top: 1.3rem; padding-bottom: 2rem; max-width: 1400px;}
[data-testid="stMetric"] {background: #ffffff; border: 1px solid #e5e7eb;
    padding: 16px 18px; border-radius: 12px;}
[data-testid="stMetricLabel"] {font-size: 0.95rem;}
[data-testid="stMetricValue"] {font-size: 1.7rem;}
[data-testid="stSidebar"] {border-right: 1px solid #e5e7eb;}
h1, h2, h3 {letter-spacing: -0.02em;}
</style>
""", unsafe_allow_html=True)
 
 
# ---- PART 3: Load the data and train the model ----------------------
@st.cache_data
def load_data():
    # Reads data.csv, which must sit next to app.py in GitHub
    return pd.read_csv("data.csv")
 
 
@st.cache_resource
def train_model(data):
    # Same model recipe as in the Colab notebook (Steps 7-10),
    # but trained on ALL rows because the app only needs estimates.
    features = ["age", "channel", "campaign_type", "device", "region",
                "budget", "discount", "previous_purchases"]
    X = data[features]
    y = data["conversion"]
 
    categorical = ["channel", "campaign_type", "device", "region"]
    numerical = ["age", "budget", "discount", "previous_purchases"]
 
    preprocess = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numerical", "passthrough", numerical),
    ])
 
    pipeline = Pipeline([
        ("prep", preprocess),
        ("classifier", RandomForestClassifier(
            n_estimators=120, max_depth=10, random_state=42,
            class_weight="balanced_subsample")),
    ])
    pipeline.fit(X, y)
    return pipeline
 
 
try:
    data = load_data()
except Exception:
    st.error("Could not find data.csv. Please place data.csv in the same "
             "GitHub repository folder as app.py.")
    st.stop()
 
required_cols = ["age", "channel", "campaign_type", "device", "region",
                 "budget", "discount", "previous_purchases",
                 "conversion", "revenue"]
missing = [c for c in required_cols if c not in data.columns]
if missing:
    st.error("The data.csv file is missing these required columns: "
             + ", ".join(missing))
    st.stop()
 
model = train_model(data)
 
# ---- PART 4: Sidebar (navigation and filters) -----------------------
st.sidebar.title("Marketing AI Arena")
st.sidebar.caption("Executive campaign intelligence")
 
page = st.sidebar.radio(
    "Navigate",
    ["Executive Overview", "Performance Analytics", "AI Campaign Simulator"],
)
 
st.sidebar.divider()
st.sidebar.caption("Synthetic classroom data | "
                   "The model retrains automatically when the app starts.")
 
st.sidebar.subheader("Analysis Filters")
all_channels = sorted(data["channel"].unique())
all_regions = sorted(data["region"].unique())
all_campaigns = sorted(data["campaign_type"].unique())
 
channels = st.sidebar.multiselect("Channel", all_channels,
                                  default=all_channels)
regions = st.sidebar.multiselect("Region", all_regions,
                                 default=all_regions)
campaigns = st.sidebar.multiselect("Campaign type", all_campaigns,
                                   default=all_campaigns)
 
# Keep only the rows that match ALL three filters
filtered = data[
    data["channel"].isin(channels)
    & data["region"].isin(regions)
    & data["campaign_type"].isin(campaigns)
]
 
 
def fmt_money(x):
    return f"${x:,.0f}"
 
 
# ---- PART 5: Page 1 - Executive Overview ----------------------------
if page == "Executive Overview":
    st.title("Executive Marketing Performance")
    st.caption("A decision-oriented view of campaign outcomes, customer "
               "behavior, and simulated revenue.")
 
    if filtered.empty:
        st.warning("Your filters currently select no records. "
                   "Adjust the sidebar filters.")
        st.stop()
 
    # KPI numbers
    total_records = len(filtered)
    conversions = int(filtered["conversion"].sum())
    conv_rate = filtered["conversion"].mean()
    revenue = filtered["revenue"].sum()
    budget_total = filtered["budget"].sum()
    cost_per_conversion_proxy = (budget_total / conversions
                                 if conversions else None)
 
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Audience / Records", f"{total_records:,}")
    k2.metric("Conversions", f"{conversions:,}")
    k3.metric("Conversion Rate", f"{conv_rate:.1%}")
    k4.metric("Simulated Revenue", fmt_money(revenue))
    k5.metric("Budget per Conversion*",
              fmt_money(cost_per_conversion_proxy)
              if cost_per_conversion_proxy is not None else "N/A")
    st.caption("*Budget-per-conversion proxy: sum of row-level simulated "
               "budgets divided by conversions; not a true campaign ROI "
               "or CPA.")
 
    st.divider()
 
    # Row 1 of charts: channel (left) and campaign (right)
    left, right = st.columns([1.15, 1])
 
    with left:
        channel_summary = filtered.groupby("channel", as_index=False).agg(
            records=("conversion", "size"),
            conversions=("conversion", "sum"),
            revenue=("revenue", "sum"),
            budget=("budget", "sum"),
        )
        channel_summary["conversion_rate"] = (
            channel_summary["conversions"] / channel_summary["records"])
        fig = px.bar(channel_summary, x="channel", y="conversion_rate",
                     color="channel", title="Conversion Rate by Channel",
                     labels={"conversion_rate": "Conversion rate",
                             "channel": "Channel"},
                     text_auto=".1%")
        fig.update_layout(showlegend=False, yaxis_tickformat=".0%",
                          margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
 
    with right:
        campaign_summary = filtered.groupby(
            "campaign_type", as_index=False).agg(
            revenue=("revenue", "sum"),
            conversions=("conversion", "sum"),
            records=("conversion", "size"),
        )
        fig = px.bar(campaign_summary, x="campaign_type", y="revenue",
                     color="campaign_type",
                     title="Simulated Revenue by Campaign",
                     labels={"revenue": "Simulated revenue",
                             "campaign_type": "Campaign type"})
        fig.update_layout(showlegend=False,
                          margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
 
    # Row 2 of charts: region (left) and device (right)
    lower_left, lower_right = st.columns(2)
 
    with lower_left:
        region_summary = filtered.groupby("region", as_index=False).agg(
            conversion_rate=("conversion", "mean"),
            revenue=("revenue", "sum"),
        )
        fig = px.bar(region_summary, x="region", y="conversion_rate",
                     color="region", title="Conversion Rate by Region",
                     text_auto=".1%")
        fig.update_layout(showlegend=False, yaxis_tickformat=".0%",
                          margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
 
    with lower_right:
        device_summary = filtered.groupby("device", as_index=False).agg(
            conversions=("conversion", "sum"),
            records=("conversion", "size"),
        )
        fig = px.pie(device_summary, names="device", values="records",
                     hole=0.55, title="Audience Mix by Device")
        st.plotly_chart(fig, width="stretch")
 
    # Plain-language summary
    st.subheader("Executive Snapshot")
    top_channel = (channel_summary.sort_values("conversion_rate",
                                               ascending=False)
                   .iloc[0]["channel"])
    top_campaign = (campaign_summary.sort_values("revenue",
                                                 ascending=False)
                    .iloc[0]["campaign_type"])
    st.markdown(
        f"- **Highest observed channel conversion rate:** {top_channel}\n"
        f"- **Largest simulated revenue campaign segment:** {top_campaign}\n"
        "- **Interpretation:** These are patterns in synthetic data and "
        "should not be treated as causal evidence or real-world forecasts."
    )
 
    st.download_button("Download filtered data",
                       filtered.to_csv(index=False).encode("utf-8"),
                       "marketing_filtered.csv", "text/csv")
 
 
# ---- PART 6: Page 2 - Performance Analytics -------------------------
elif page == "Performance Analytics":
    st.title("Performance Analytics")
    st.caption("Explore segments and compare campaign outcomes across the "
               "selected dataset.")
 
    if filtered.empty:
        st.warning("Your filters currently select no records. "
                   "Adjust the sidebar filters.")
        st.stop()
 
    tab1, tab2, tab3 = st.tabs(
        ["Segment Comparisons", "Budget & Discount", "Data Explorer"])
 
    with tab1:
        a, b = st.columns(2)
 
        with a:
            group = filtered.groupby("channel", as_index=False).agg(
                records=("conversion", "size"),
                conversions=("conversion", "sum"),
                revenue=("revenue", "sum"),
            )
            group["conversion_rate"] = group["conversions"] / group["records"]
            fig = px.scatter(group, x="records", y="conversion_rate",
                             size="revenue", color="channel",
                             hover_name="channel",
                             title="Channel: Scale vs Conversion Rate",
                             labels={"records": "Number of records",
                                     "conversion_rate": "Conversion rate",
                                     "revenue": "Revenue"})
            fig.update_layout(yaxis_tickformat=".0%")
            st.plotly_chart(fig, width="stretch")
 
        with b:
            age_group = pd.cut(
                filtered["age"], bins=[0, 25, 35, 45, 55, 100],
                labels=["18-25", "26-35", "36-45", "46-55", "56+"])
            age_summary = (filtered.assign(age_group=age_group)
                           .groupby("age_group", observed=False,
                                    as_index=False)
                           .agg(conversion_rate=("conversion", "mean"),
                                records=("conversion", "size")))
            fig = px.bar(age_summary, x="age_group", y="conversion_rate",
                         title="Conversion Rate by Age Group",
                         text_auto=".1%")
            fig.update_layout(yaxis_tickformat=".0%")
            st.plotly_chart(fig, width="stretch")
 
        st.subheader("Campaign type x Channel")
        pivot = filtered.pivot_table(
            index="campaign_type", columns="channel", values="conversion",
            aggfunc="mean", observed=False)
        fig = px.imshow(pivot, text_auto=".1%", aspect="auto",
                        color_continuous_scale="Blues",
                        title="Conversion-rate matrix")
        st.plotly_chart(fig, width="stretch")
 
    with tab2:
        a, b = st.columns(2)
 
        with a:
            fig = px.scatter(filtered, x="budget", y="revenue",
                             color="conversion",
                             title="Budget vs Simulated Revenue",
                             labels={"budget": "Row budget",
                                     "revenue": "Simulated revenue",
                                     "conversion": "Converted"})
            st.plotly_chart(fig, width="stretch")
 
        with b:
            disc = filtered.groupby("discount", as_index=False).agg(
                conversion_rate=("conversion", "mean"),
                records=("conversion", "size"),
            )
            fig = px.line(disc, x="discount", y="conversion_rate",
                          markers=True, title="Conversion Rate by Discount",
                          labels={"discount": "Discount",
                                  "conversion_rate": "Conversion rate"})
            fig.update_layout(yaxis_tickformat=".0%")
            st.plotly_chart(fig, width="stretch")
 
        st.caption("Charts describe associations in the generated dataset. "
                   "They do not prove that budget or discount caused the "
                   "outcomes.")
 
    with tab3:
        st.dataframe(filtered.head(1000), width="stretch")
        st.caption("Showing up to 1,000 rows to keep the browser responsive.")
        st.download_button("Download filtered data",
                           filtered.to_csv(index=False).encode("utf-8"),
                           "marketing_filtered.csv", "text/csv")
 
 
# ---- PART 7: Page 3 - AI Campaign Simulator -------------------------
else:
    st.title("AI Campaign Simulator")
    st.caption("Enter a hypothetical campaign/customer profile to estimate "
               "its conversion probability using the trained model.")
 
    col1, col2, col3 = st.columns(3)
 
    with col1:
        age = st.slider("Customer age", 18, 75, 35)
        channel = st.selectbox("Marketing channel", all_channels)
        campaign_type = st.selectbox("Campaign type", all_campaigns)
 
    with col2:
        device = st.selectbox("Device", sorted(data["device"].unique()))
        region = st.selectbox("Region", all_regions)
        budget = st.slider("Campaign budget (per record/unit as simulated)",
                           float(data["budget"].min()),
                           float(data["budget"].max()),
                           float(data["budget"].median()))
 
    with col3:
        discount = st.slider("Discount (%)",
                             int(data["discount"].min()),
                             int(data["discount"].max()),
                             int(data["discount"].median()))
        previous_purchases = st.slider(
            "Previous purchases",
            int(data["previous_purchases"].min()),
            int(data["previous_purchases"].max()),
            int(data["previous_purchases"].median()))
 
    # Put the chosen values into a one-row table, in the same column
    # layout the model was trained on
    inputs = pd.DataFrame([{
        "age": age,
        "channel": channel,
        "campaign_type": campaign_type,
        "device": device,
        "region": region,
        "budget": budget,
        "discount": discount,
        "previous_purchases": previous_purchases,
    }])
 
    probability = float(model.predict_proba(inputs)[0, 1])
 
    st.divider()
    m1, m2 = st.columns([1, 2])
 
    with m1:
        st.metric("Estimated conversion probability", f"{probability:.1%}")
        st.progress(probability)
        if probability >= 0.70:
            st.success("High model-estimated probability")
        elif probability >= 0.40:
            st.info("Moderate model-estimated probability")
        else:
            st.warning("Lower model-estimated probability")
 
    with m2:
        st.subheader("Scenario profile")
        st.dataframe(inputs, width="stretch", hide_index=True)
        st.write("This probability is a model estimate for a synthetic "
                 "scenario, not a guarantee, causal effect, or validated "
                 "real-market forecast.")
 
    st.subheader("How to use the simulator")
    st.markdown(
        "1. Change one input at a time and note the estimate.\n"
        "2. Reset or keep the first scenario as a baseline.\n"
        "3. Change another input and compare.\n"
        "4. Remember: changing several inputs together makes it harder to "
        "interpret which change relates to the difference."
    )
 
st.sidebar.caption("Built for teaching marketing analytics and machine "
                   "learning concepts.")
