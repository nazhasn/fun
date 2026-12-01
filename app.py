# =====================================================================
# Marketing AI Arena - Executive Dashboard (Streamlit app)
# Dark executive theme | bold neon accents | 3D visuals | AI simulator
# =====================================================================

# ---- PART 1: Import the toolkits ------------------------------------
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ---- PART 2: Page settings, colors and styling ----------------------
st.set_page_config(
    page_title="Marketing AI Arena | Executive Insights",
    page_icon=":bar_chart:",
    layout="wide",
)

# Bold neon palette used by the cards and charts
CYAN = "#22d3ee"
PINK = "#f472b6"
VIOLET = "#a78bfa"
LIME = "#a3e635"
AMBER = "#fbbf24"
ORANGE = "#fb923c"
BLUE = "#60a5fa"
EMERALD = "#34d399"
INDIGO = "#6366f1"
PALETTE = [CYAN, PINK, VIOLET, LIME, AMBER, ORANGE, BLUE, EMERALD]

TEXT = "#e2e8f0"        # main light text
MUTED = "#94a3b8"       # secondary text
GRID = "rgba(148,163,184,0.16)"

# Vivid continuous color scale for heatmaps and 3D bars
HEAT = [[0.0, "#312e81"], [0.35, "#7c3aed"], [0.7, "#ec4899"], [1.0, AMBER]]

st.markdown("""
<style>
/* ---------- page background ---------- */
.stApp {
  background:
    radial-gradient(1200px 600px at 8% -10%, rgba(99,102,241,0.28), transparent 60%),
    radial-gradient(900px 500px at 100% 0%, rgba(236,72,153,0.20), transparent 55%),
    radial-gradient(900px 600px at 50% 120%, rgba(34,211,238,0.14), transparent 60%),
    #070b17;
}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1450px;}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0b1226 0%, #1b1446 100%);
  border-right: 1px solid rgba(167,139,250,0.25);
}
[data-testid="stSidebar"] h1 {
  background: linear-gradient(90deg, #22d3ee, #a78bfa, #f472b6);
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent; font-weight: 800;
}
[data-testid="stSidebar"] h3 {color: #fbbf24 !important;}

/* ---------- banner ---------- */
.banner {
  position: relative; overflow: hidden;
  background: linear-gradient(120deg, rgba(30,27,75,0.95), rgba(15,23,42,0.95));
  border: 1px solid rgba(167,139,250,0.35);
  border-radius: 20px; padding: 26px 32px; margin-bottom: 22px;
  box-shadow: 0 18px 50px rgba(79,70,229,0.28), inset 0 1px 0 rgba(255,255,255,0.08);
}
.banner::before {
  content: ""; position: absolute; inset: 0;
  background: linear-gradient(90deg, transparent, rgba(34,211,238,0.10), transparent);
  transform: translateX(-100%); animation: sweep 6s ease-in-out infinite;
}
@keyframes sweep {to {transform: translateX(100%);}}
.banner h1 {
  margin: 0; padding: 0; font-size: 2.1rem; font-weight: 800; letter-spacing: -0.02em;
  background: linear-gradient(90deg, #22d3ee 0%, #a78bfa 45%, #f472b6 100%);
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent;
}
.banner p {color: #cbd5e1 !important; margin: 8px 0 0 0; font-size: 1.02rem;}

/* ---------- 3D KPI cards ---------- */
.kpi-wrap {perspective: 900px;}
.kpi {
  position: relative; border-radius: 18px; padding: 18px 20px; min-height: 118px;
  background: linear-gradient(145deg, rgba(30,41,59,0.95), rgba(15,23,42,0.95));
  border: 1px solid rgba(255,255,255,0.08);
  box-shadow: 0 2px 0 rgba(255,255,255,0.05) inset,
              0 12px 28px rgba(0,0,0,0.55),
              0 24px 50px -12px var(--glow);
  transform-style: preserve-3d;
  transition: transform .35s ease, box-shadow .35s ease;
}
.kpi::before {
  content: ""; position: absolute; left: 0; right: 0; top: 0; height: 5px;
  border-radius: 18px 18px 0 0; background: var(--accent);
  box-shadow: 0 0 18px var(--accent);
}
.kpi:hover {
  transform: rotateX(8deg) rotateY(-8deg) translateY(-8px) translateZ(20px);
  box-shadow: 0 2px 0 rgba(255,255,255,0.07) inset,
              0 24px 40px rgba(0,0,0,0.6),
              0 34px 70px -10px var(--glow);
}
.kpi-label {color: #94a3b8 !important; font-size: 0.78rem; font-weight: 700;
  letter-spacing: 0.09em; text-transform: uppercase;}
.kpi-value {color: var(--accent) !important; font-size: 2.05rem; font-weight: 800;
  margin-top: 6px; line-height: 1.1; text-shadow: 0 0 22px var(--glow);}
.kpi-sub {color: #64748b !important; font-size: 0.78rem; margin-top: 6px;}

/* ---------- section headings ---------- */
.sec {display: flex; align-items: center; gap: 12px; margin: 26px 0 10px 0;}
.sec-bar {width: 6px; height: 28px; border-radius: 4px;
  background: var(--accent); box-shadow: 0 0 14px var(--accent);}
.sec-title {font-size: 1.35rem; font-weight: 800; color: var(--accent);
  letter-spacing: -0.01em;}

/* ---------- insight cards ---------- */
.insight {
  border-radius: 16px; padding: 18px 20px;
  background: linear-gradient(145deg, rgba(30,41,59,0.9), rgba(15,23,42,0.9));
  border: 1px solid rgba(255,255,255,0.07); border-left: 6px solid var(--accent);
  box-shadow: 0 14px 30px rgba(0,0,0,0.45), 0 0 30px -8px var(--glow);
  transition: transform .3s ease;
}
.insight:hover {transform: translateY(-5px);}
.insight-k {color: #94a3b8; font-size: 0.78rem; font-weight: 700;
  letter-spacing: 0.08em; text-transform: uppercase;}
.insight-v {color: var(--accent); font-size: 1.6rem; font-weight: 800; margin-top: 4px;}
.insight-s {color: #cbd5e1; font-size: 0.9rem; margin-top: 4px;}

/* ---------- result badge ---------- */
.badge {display: inline-block; padding: 10px 20px; border-radius: 999px;
  font-weight: 800; letter-spacing: 0.04em; color: #0b1020;
  background: var(--accent); box-shadow: 0 0 28px var(--glow);}

/* ---------- chart panels (glass cards) ---------- */
div[data-testid="stPlotlyChart"] {
  background: linear-gradient(160deg, rgba(30,41,59,0.55), rgba(15,23,42,0.55));
  border: 1px solid rgba(148,163,184,0.18);
  border-radius: 18px; padding: 8px;
  box-shadow: 0 16px 40px rgba(0,0,0,0.45), inset 0 1px 0 rgba(255,255,255,0.05);
}

/* ---------- tabs ---------- */
button[data-baseweb="tab"] {font-weight: 700; font-size: 1rem;}
button[data-baseweb="tab"][aria-selected="true"] {color: #22d3ee !important;}
div[data-baseweb="tab-highlight"] {background-color: #22d3ee !important; height: 3px;}

/* ---------- buttons ---------- */
.stDownloadButton button {
  background: linear-gradient(90deg, #6366f1, #ec4899); color: white; border: 0;
  border-radius: 12px; font-weight: 700; padding: 0.55rem 1.2rem;
  box-shadow: 0 10px 26px rgba(236,72,153,0.35);
}
.stDownloadButton button:hover {filter: brightness(1.12); color: white;}
hr {border-color: rgba(148,163,184,0.2) !important;}
</style>
""", unsafe_allow_html=True)


def banner(title, subtitle):
    # Glowing header strip at the top of every page
    st.markdown(
        f'<div class="banner"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True)


def section(title, color=CYAN):
    # Colored heading with a glowing bar
    st.markdown(
        f'<div class="sec" style="--accent:{color};">'
        f'<div class="sec-bar"></div><div class="sec-title">{title}</div></div>',
        unsafe_allow_html=True)


def kpi_card(column, label, value, color, sub=""):
    # A 3D glass card that tilts on hover
    column.markdown(
        f'<div class="kpi-wrap"><div class="kpi" '
        f'style="--accent:{color}; --glow:{color}66;">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div></div></div>',
        unsafe_allow_html=True)


def insight_card(column, label, value, text, color):
    column.markdown(
        f'<div class="insight" style="--accent:{color}; --glow:{color}55;">'
        f'<div class="insight-k">{label}</div>'
        f'<div class="insight-v">{value}</div>'
        f'<div class="insight-s">{text}</div></div>',
        unsafe_allow_html=True)


def highlight_best(values, best_color=CYAN, other_color=INDIGO):
    # Best value = bright neon, all other values = deep indigo
    values = list(values)
    best = max(values)
    return [best_color if v == best else other_color for v in values]


def tidy(fig, accent=CYAN, percent=False, legend=False, height=380):
    # Same dark, glowing look for every chart
    fig.update_layout(
        showlegend=legend,
        height=height,
        margin=dict(l=16, r=16, t=64, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=PALETTE,
        font=dict(color=TEXT, size=13),
        title=dict(font=dict(color=accent, size=19), x=0.02, xanchor="left"),
        legend=dict(font=dict(color=TEXT), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#0f172a", font=dict(color="#ffffff"),
                        bordercolor=accent),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID,
                     tickfont=dict(color=MUTED), title_font=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID,
                     tickfont=dict(color=MUTED), title_font=dict(color=MUTED))
    if percent:
        fig.update_layout(yaxis_tickformat=".0%")
    return fig


def style_scene(fig, x_title="", y_title="", z_title="", z_percent=False,
                accent=CYAN, height=520):
    # Dark 3D stage for 3D charts
    axis = dict(backgroundcolor="rgba(15,23,42,0.55)", gridcolor=GRID,
                zerolinecolor=GRID, color=MUTED, showspikes=False)
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=64, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, size=12),
        title=dict(font=dict(color=accent, size=19), x=0.02, xanchor="left"),
        legend=dict(font=dict(color=TEXT), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#0f172a", font=dict(color="#ffffff")),
        scene=dict(
            xaxis=dict(axis, title=dict(text=x_title, font=dict(color=CYAN))),
            yaxis=dict(axis, title=dict(text=y_title, font=dict(color=PINK))),
            zaxis=dict(axis, title=dict(text=z_title, font=dict(color=AMBER)),
                       tickformat=".0%" if z_percent else None),
            camera=dict(eye=dict(x=1.6, y=-1.7, z=1.0)),
        ),
    )
    return fig


def bars_3d(pivot, title, accent=PINK):
    # Real 3D bar chart (one box per cell) built from Mesh3d cubes.
    # Rows -> y axis, columns -> x axis, cell value -> bar height.
    pivot = pivot.fillna(0)
    w = 0.34
    vx, vy, vz, vi, fi, fj, fk, heights = [], [], [], [], [], [], [], []
    labels_x, labels_y, labels_z, labels_t = [], [], [], []
    faces = [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
             (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    n = 0
    for i, row_name in enumerate(pivot.index):
        for j, col_name in enumerate(pivot.columns):
            h = float(pivot.loc[row_name, col_name])
            x0, x1, y0, y1 = j - w, j + w, i - w, i + w
            vx += [x0, x1, x1, x0, x0, x1, x1, x0]
            vy += [y0, y0, y1, y1, y0, y0, y1, y1]
            vz += [0, 0, 0, 0, h, h, h, h]
            vi += [h] * 8
            for a, b, c in faces:
                fi.append(n + a)
                fj.append(n + b)
                fk.append(n + c)
            n += 8
            heights.append(h)
            labels_x.append(j)
            labels_y.append(i)
            labels_z.append(h)
            labels_t.append(f"{h:.1%}")

    top = max(heights) if heights else 1
    fig = go.Figure()
    fig.add_trace(go.Mesh3d(
        x=vx, y=vy, z=vz, i=fi, j=fj, k=fk, intensity=vi,
        colorscale=HEAT, cmin=0, cmax=top, flatshading=True,
        lighting=dict(ambient=0.55, diffuse=0.9, specular=0.35, roughness=0.5),
        lightposition=dict(x=100, y=-200, z=300),
        colorbar=dict(title=dict(text="Rate", font=dict(color=MUTED)),
                      tickformat=".0%", tickfont=dict(color=MUTED),
                      thickness=14, len=0.6),
        hoverinfo="skip", name="",
    ))
    fig.add_trace(go.Scatter3d(
        x=labels_x, y=labels_y, z=[z + top * 0.07 for z in labels_z],
        mode="text", text=labels_t, textfont=dict(color="#ffffff", size=11),
        hoverinfo="skip", showlegend=False))
    style_scene(fig, "", "", "Conversion rate", z_percent=True, accent=accent)
    fig.update_layout(title_text=title, showlegend=False)
    fig.update_layout(scene=dict(
        xaxis=dict(tickmode="array", tickvals=list(range(len(pivot.columns))),
                   ticktext=[str(c) for c in pivot.columns]),
        yaxis=dict(tickmode="array", tickvals=list(range(len(pivot.index))),
                   ticktext=[str(r) for r in pivot.index]),
        aspectmode="manual", aspectratio=dict(x=1.5, y=1.2, z=0.8)))
    return fig


def fmt_money(x):
    return f"${x:,.0f}"


# ---- PART 3: Load the data and train the model ----------------------
@st.cache_data
def load_data():
    # Reads data.csv, which must sit next to app.py in GitHub
    return pd.read_csv("data.csv")


@st.cache_resource
def train_model(data):
    # Random forest that estimates the chance of a conversion.
    # Trained on ALL rows because the app only needs estimates.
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

# ---- PART 5: Page 1 - Executive Overview ----------------------------
if page == "Executive Overview":
    banner("Executive Marketing Performance",
           "A decision-oriented view of campaign outcomes, customer "
           "behavior, and revenue.")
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
    cost_per_conversion = (budget_total / conversions
                           if conversions else None)

    k1, k2, k3, k4, k5 = st.columns(5)
    kpi_card(k1, "Audience", f"{total_records:,}", CYAN, "Total records")
    kpi_card(k2, "Conversions", f"{conversions:,}", LIME, "Customers won")
    kpi_card(k3, "Conversion Rate", f"{conv_rate:.1%}", VIOLET,
             "Conversions / audience")
    kpi_card(k4, "Revenue", fmt_money(revenue), AMBER, "Total revenue")
    kpi_card(k5, "Budget per Conversion*",
             fmt_money(cost_per_conversion)
             if cost_per_conversion is not None else "N/A", PINK,
             "Spend efficiency")
    st.caption("*Total budget divided by total conversions in the current "
               "selection.")

    # Row 1 of charts: channel (left) and campaign (right)
    section("Channel and Campaign Performance", CYAN)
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
                     title="Conversion Rate by Channel",
                     labels={"conversion_rate": "Conversion rate",
                             "channel": "Channel"},
                     text_auto=".1%")
        fig.update_traces(
            marker_color=highlight_best(channel_summary["conversion_rate"],
                                        CYAN, INDIGO),
            marker_line_width=0, textposition="outside", cliponaxis=False,
            textfont=dict(color=CYAN, size=14))
        fig.update_layout(bargap=0.35)
        st.plotly_chart(tidy(fig, CYAN, percent=True), width="stretch")
    with right:
        campaign_summary = filtered.groupby(
            "campaign_type", as_index=False).agg(
            revenue=("revenue", "sum"),
            conversions=("conversion", "sum"),
            records=("conversion", "size"),
        )
        fig = px.bar(campaign_summary, x="campaign_type", y="revenue",
                     title="Revenue by Campaign",
                     labels={"revenue": "Revenue",
                             "campaign_type": "Campaign type"},
                     text_auto=".2s")
        fig.update_traces(
            marker_color=highlight_best(campaign_summary["revenue"],
                                        AMBER, "#9333ea"),
            marker_line_width=0, textposition="outside", cliponaxis=False,
            textfont=dict(color=AMBER, size=14))
        fig.update_layout(bargap=0.35)
        st.plotly_chart(tidy(fig, AMBER), width="stretch")

    # Row 2: 3D landscape (left) and device donut (right)
    section("Conversion Landscape", PINK)
    big, small = st.columns([1.5, 1])
    with big:
        land = filtered.pivot_table(
            index="region", columns="channel", values="conversion",
            aggfunc="mean", observed=False)
        st.plotly_chart(
            bars_3d(land, "3D Conversion Landscape: Region x Channel", PINK),
            width="stretch")
    with small:
        device_summary = filtered.groupby("device", as_index=False).agg(
            conversions=("conversion", "sum"),
            records=("conversion", "size"),
        )
        fig = px.pie(device_summary, names="device", values="records",
                     hole=0.62, title="Audience Mix by Device",
                     color_discrete_sequence=[CYAN, PINK, AMBER, LIME])
        fig.update_traces(
            textinfo="percent+label", textfont=dict(size=14, color="#0b1020"),
            marker=dict(line=dict(color="#0b1020", width=4)),
            pull=[0.06 if v == device_summary["records"].max() else 0
                  for v in device_summary["records"]])
        fig.add_annotation(
            text=f"<b>{total_records:,}</b><br>records", showarrow=False,
            font=dict(size=20, color=TEXT))
        st.plotly_chart(tidy(fig, VIOLET, legend=True, height=520),
                        width="stretch")

    # Row 3: region
    section("Regional Performance", LIME)
    region_summary = filtered.groupby("region", as_index=False).agg(
        conversion_rate=("conversion", "mean"),
        revenue=("revenue", "sum"),
    )
    r1, r2 = st.columns(2)
    with r1:
        fig = px.bar(region_summary, x="region", y="conversion_rate",
                     title="Conversion Rate by Region",
                     labels={"conversion_rate": "Conversion rate",
                             "region": "Region"},
                     text_auto=".1%")
        fig.update_traces(
            marker_color=highlight_best(region_summary["conversion_rate"],
                                        LIME, "#0d9488"),
            marker_line_width=0, textposition="outside", cliponaxis=False,
            textfont=dict(color=LIME, size=14))
        fig.update_layout(bargap=0.35)
        st.plotly_chart(tidy(fig, LIME, percent=True), width="stretch")
    with r2:
        rev_region = region_summary.sort_values("revenue")
        fig = px.bar(rev_region, x="revenue", y="region", orientation="h",
                     title="Revenue by Region",
                     labels={"revenue": "Revenue", "region": "Region"},
                     text_auto=".2s")
        fig.update_traces(
            marker_color=highlight_best(rev_region["revenue"], ORANGE,
                                        "#be185d"),
            marker_line_width=0, textposition="outside", cliponaxis=False,
            textfont=dict(color=ORANGE, size=14))
        fig.update_layout(bargap=0.35)
        st.plotly_chart(tidy(fig, ORANGE), width="stretch")

    # Plain-language summary
    section("Executive Snapshot", AMBER)
    top_channel_row = channel_summary.sort_values(
        "conversion_rate", ascending=False).iloc[0]
    top_campaign_row = campaign_summary.sort_values(
        "revenue", ascending=False).iloc[0]
    top_region_row = region_summary.sort_values(
        "conversion_rate", ascending=False).iloc[0]
    i1, i2, i3 = st.columns(3)
    insight_card(i1, "Top converting channel", top_channel_row["channel"],
                 f"{top_channel_row['conversion_rate']:.1%} conversion rate",
                 CYAN)
    insight_card(i2, "Top revenue campaign", top_campaign_row["campaign_type"],
                 f"{fmt_money(top_campaign_row['revenue'])} in revenue",
                 AMBER)
    insight_card(i3, "Top converting region", top_region_row["region"],
                 f"{top_region_row['conversion_rate']:.1%} conversion rate",
                 LIME)
    st.markdown("")
    st.download_button("Download filtered data",
                       filtered.to_csv(index=False).encode("utf-8"),
                       "marketing_filtered.csv", "text/csv")

# ---- PART 6: Page 2 - Performance Analytics -------------------------
elif page == "Performance Analytics":
    banner("Performance Analytics",
           "Explore segments and compare campaign outcomes across the "
           "selected data.")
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
                             hover_name="channel", size_max=60,
                             color_discrete_sequence=PALETTE,
                             title="Channel: Scale vs Conversion Rate",
                             labels={"records": "Number of records",
                                     "conversion_rate": "Conversion rate",
                                     "revenue": "Revenue"})
            fig.update_traces(marker=dict(
                line=dict(color="rgba(255,255,255,0.7)", width=2),
                opacity=0.9))
            st.plotly_chart(tidy(fig, CYAN, percent=True, legend=True,
                                 height=420), width="stretch")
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
                         labels={"age_group": "Age group",
                                 "conversion_rate": "Conversion rate"},
                         text_auto=".1%")
            fig.update_traces(
                marker_color=highlight_best(age_summary["conversion_rate"],
                                            PINK, "#7c3aed"),
                marker_line_width=0, textposition="outside",
                cliponaxis=False, textfont=dict(color=PINK, size=14))
            fig.update_layout(bargap=0.35)
            st.plotly_chart(tidy(fig, PINK, percent=True, height=420),
                            width="stretch")

        section("Campaign type x Channel", VIOLET)
        pivot = filtered.pivot_table(
            index="campaign_type", columns="channel", values="conversion",
            aggfunc="mean", observed=False)
        c1, c2 = st.columns(2)
        with c1:
            fig = px.imshow(pivot, text_auto=".1%", aspect="auto",
                            color_continuous_scale=HEAT,
                            title="Conversion-rate matrix")
            fig.update_traces(textfont=dict(color="#ffffff", size=13))
            fig.update_coloraxes(colorbar=dict(
                tickformat=".0%", tickfont=dict(color=MUTED), thickness=14))
            st.plotly_chart(tidy(fig, VIOLET, height=520), width="stretch")
        with c2:
            st.plotly_chart(
                bars_3d(pivot, "3D view: Campaign x Channel", VIOLET),
                width="stretch")

        section("Where the Revenue Comes From", AMBER)
        rev_mix = filtered.groupby(["campaign_type", "channel"],
                                   as_index=False)["revenue"].sum()
        rev_mix = rev_mix[rev_mix["revenue"] > 0]
        if not rev_mix.empty:
            fig = px.sunburst(rev_mix, path=["campaign_type", "channel"],
                              values="revenue",
                              color_discrete_sequence=PALETTE,
                              title="Revenue Mix: Campaign > Channel")
            fig.update_traces(
                marker=dict(line=dict(color="#0b1020", width=2)),
                textfont=dict(size=14, color="#0b1020"))
            st.plotly_chart(tidy(fig, AMBER, height=560), width="stretch")

    with tab2:
        section("Budget, Discount and Revenue in 3D", CYAN)
        sample = filtered.sample(min(len(filtered), 2500), random_state=1)
        sample = sample.assign(
            outcome=sample["conversion"].map(
                {1: "Converted", 0: "Not converted"}))
        fig = px.scatter_3d(
            sample, x="budget", y="discount", z="revenue", color="outcome",
            color_discrete_map={"Converted": CYAN, "Not converted": PINK},
            opacity=0.85,
            title="Budget x Discount x Revenue",
            labels={"budget": "Budget", "discount": "Discount",
                    "revenue": "Revenue", "outcome": "Outcome"})
        fig.update_traces(marker=dict(size=3.5))
        style_scene(fig, "Budget", "Discount", "Revenue", height=600)
        fig.update_layout(showlegend=True)
        st.plotly_chart(fig, width="stretch")

        section("Discount Effect", PINK)
        disc = filtered.groupby("discount", as_index=False).agg(
            conversion_rate=("conversion", "mean"),
            records=("conversion", "size"),
        )
        fig = px.line(disc, x="discount", y="conversion_rate", markers=True,
                      title="Conversion Rate by Discount",
                      labels={"discount": "Discount",
                              "conversion_rate": "Conversion rate"})
        fig.update_traces(
            line=dict(color=PINK, width=4, shape="spline"),
            marker=dict(size=11, color=AMBER,
                        line=dict(color="#0b1020", width=2)),
            fill="tozeroy", fillcolor="rgba(244,114,182,0.16)")
        st.plotly_chart(tidy(fig, PINK, percent=True, height=400),
                        width="stretch")
        st.caption("Charts describe associations in the data. They do not "
                   "prove that budget or discount caused the outcomes.")

    with tab3:
        st.dataframe(filtered.head(1000), width="stretch")
        st.caption("Showing up to 1,000 rows to keep the browser responsive.")
        st.download_button("Download filtered data",
                           filtered.to_csv(index=False).encode("utf-8"),
                           "marketing_filtered.csv", "text/csv")

# ---- PART 7: Page 3 - AI Campaign Simulator -------------------------
else:
    banner("AI Campaign Simulator",
           "Enter a campaign and customer profile to estimate its "
           "conversion probability with the trained model.")

    section("Build Your Scenario", CYAN)
    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.slider("Customer age", 18, 75, 35)
        channel = st.selectbox("Marketing channel", all_channels)
        campaign_type = st.selectbox("Campaign type", all_campaigns)
    with col2:
        device = st.selectbox("Device", sorted(data["device"].unique()))
        region = st.selectbox("Region", all_regions)
        budget = st.slider("Campaign budget (per record)",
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

    if probability >= 0.70:
        tone, tone_color, tone_text = "HIGH", LIME, "High estimated probability"
    elif probability >= 0.40:
        tone, tone_color, tone_text = "MODERATE", AMBER, \
            "Moderate estimated probability"
    else:
        tone, tone_color, tone_text = "LOWER", "#fb7185", \
            "Lower estimated probability"

    section("Model Estimate", PINK)
    m1, m2 = st.columns([1, 1.4])
    with m1:
        # A speedometer-style gauge from 0% to 100%
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "valueformat": ".1f",
                    "font": {"color": tone_color, "size": 54}},
            title={"text": "Estimated conversion probability",
                   "font": {"color": TEXT, "size": 16}},
            gauge={"axis": {"range": [0, 100], "tickcolor": MUTED,
                            "tickfont": {"color": MUTED}},
                   "bar": {"color": tone_color, "thickness": 0.35},
                   "bgcolor": "rgba(0,0,0,0)",
                   "borderwidth": 0,
                   "steps": [
                       {"range": [0, 40], "color": "rgba(251,113,133,0.25)"},
                       {"range": [40, 70], "color": "rgba(251,191,36,0.25)"},
                       {"range": [70, 100], "color": "rgba(163,230,53,0.25)"}],
                   "threshold": {"line": {"color": "#ffffff", "width": 4},
                                 "thickness": 0.8,
                                 "value": probability * 100}}))
        gauge.update_layout(height=340, margin=dict(l=30, r=30, t=80, b=10),
                            paper_bgcolor="rgba(0,0,0,0)",
                            font=dict(color=TEXT))
        st.plotly_chart(gauge, width="stretch")
        st.markdown(
            f'<div style="text-align:center;">'
            f'<span class="badge" style="--accent:{tone_color}; '
            f'--glow:{tone_color}88;">{tone}</span>'
            f'<div style="color:#cbd5e1; margin-top:10px;">{tone_text}</div>'
            f'</div>', unsafe_allow_html=True)
    with m2:
        # What-if curve: vary only the discount, keep everything else
        lo, hi = int(data["discount"].min()), int(data["discount"].max())
        sweep_values = np.unique(np.linspace(lo, hi, 15).astype(int))
        sweep = inputs.loc[inputs.index.repeat(len(sweep_values))].copy()
        sweep["discount"] = sweep_values
        sweep["probability"] = model.predict_proba(sweep)[:, 1]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sweep["discount"], y=sweep["probability"], mode="lines+markers",
            line=dict(color=CYAN, width=4, shape="spline"),
            marker=dict(size=9, color=PINK,
                        line=dict(color="#0b1020", width=2)),
            fill="tozeroy", fillcolor="rgba(34,211,238,0.14)",
            name="Probability",
            hovertemplate="Discount %{x}%<br>Probability %{y:.1%}<extra></extra>"))
        fig.add_trace(go.Scatter(
            x=[discount], y=[probability], mode="markers",
            marker=dict(size=18, color=AMBER, symbol="diamond",
                        line=dict(color="#ffffff", width=2)),
            name="Your scenario",
            hovertemplate="Your scenario<br>%{y:.1%}<extra></extra>"))
        fig.update_layout(title_text="What-if: Probability vs Discount",
                          xaxis_title="Discount (%)",
                          yaxis_title="Conversion probability")
        st.plotly_chart(tidy(fig, CYAN, percent=True, legend=True,
                             height=420), width="stretch")

    section("Scenario Profile", VIOLET)
    st.dataframe(inputs, width="stretch", hide_index=True)
    st.caption("This probability is a model estimate based on past campaign "
               "data. It is not a guarantee, a causal effect, or a "
               "validated market forecast.")

    with st.expander("How to use the simulator"):
        st.markdown(
            "1. Change one input at a time and note the estimate.\n"
            "2. Keep the first scenario as a baseline.\n"
            "3. Change another input and compare.\n"
            "4. Changing several inputs together makes it harder to "
            "interpret which change drove the difference."
        )
