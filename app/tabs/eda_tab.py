import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from config import DATA_PATH

TARGET = "NObeyesdad"

ORDER = ["Insufficient_Weight", "Normal_Weight", "Overweight_Level_I",
         "Overweight_Level_II", "Obesity_Type_I", "Obesity_Type_II",
         "Obesity_Type_III"]

SHORT = {"Insufficient_Weight": "Under", "Normal_Weight": "Normal",
         "Overweight_Level_I": "Over I", "Overweight_Level_II": "Over II",
         "Obesity_Type_I": "Obese I", "Obesity_Type_II": "Obese II",
         "Obesity_Type_III": "Obese III"}

SHORT_ORDER = [SHORT[c] for c in ORDER]

# one color per class, from light (Under) to dark (Obese III)
CLASS_COLORS = dict(zip(SHORT_ORDER, ["#4C78A8", "#72B7B2", "#EECA3B",
                                      "#F58518", "#E45756", "#B279A2",
                                      "#9D3A3A"]))

NUMERIC = ["Age", "Height", "Weight", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
CATEGORICAL = ["Gender", "family_history_with_overweight", "FAVC", "CAEC",
               "SMOKE", "SCC", "CALC", "MTRANS"]


@st.cache_data
def load_data():
    raw = pd.read_csv(DATA_PATH)
    clean = raw.drop_duplicates().copy()
    clean["Class"] = clean[TARGET].map(SHORT)
    return raw, clean


def style(fig, title, height=360, legend=False):
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=16)),
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=legend,
    )
    if legend:
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.15,
                                      xanchor="center", x=0.5, title=None))
    axis = dict(showline=True, linewidth=1.5, linecolor="#CCCCCC",
                mirror=True, ticks="outside", tickcolor="#CCCCCC",
                showgrid=False, zeroline=False)
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


# ---------------------------------------------------------------- 1. Overview
def overview(raw, clean):
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rows", f"{len(raw):,}")
    k2.metric("Columns", raw.shape[1])
    k3.metric("Duplicate rows", int(raw.duplicated().sum()))
    k4.metric("Missing values", int(raw.isna().sum().sum()))

    st.caption("Charts in the other sections use the data after removing "
               f"duplicates ({len(clean):,} rows), the same data the model was trained on.")

    st.subheader("First rows")
    st.dataframe(raw.head(10), use_container_width=True, hide_index=True)

    st.subheader("Numeric summary")
    summary = raw[NUMERIC].describe().T.round(2)
    st.dataframe(summary, use_container_width=True)


# ----------------------------------------------------------------- 2. Target
def target(clean):
    counts = clean["Class"].value_counts().reindex(SHORT_ORDER)

    c1, c2 = st.columns(2, gap="large")

    with c1:
        fig = go.Figure(go.Bar(
            x=counts.index, y=counts.values,
            marker_color=[CLASS_COLORS[c] for c in counts.index],
            text=counts.values, textposition="outside"))
        fig.update_yaxes(range=[0, counts.max() * 1.15])
        st.plotly_chart(style(fig, "Class Distribution"),
                        use_container_width=True)

    with c2:
        fig = go.Figure(go.Pie(
            labels=counts.index, values=counts.values, hole=0.55,
            marker=dict(colors=[CLASS_COLORS[c] for c in counts.index]),
            textinfo="percent", sort=False))
        st.plotly_chart(style(fig, "Class Share", legend=True),
                        use_container_width=True)

    st.caption("The classes are fairly balanced, so accuracy is a fair metric here.")


# ---------------------------------------------------------- 3. Numeric features
def numeric(clean):
    feature = st.selectbox("Choose a numeric feature", NUMERIC)

    c1, c2 = st.columns(2, gap="large")

    with c1:
        fig = px.histogram(clean, x=feature, nbins=30,
                           color_discrete_sequence=["#8FB8DE"])
        fig.update_traces(marker_line_color="#CCCCCC", marker_line_width=1)
        st.plotly_chart(style(fig, f"Distribution of {feature}"),
                        use_container_width=True)

    with c2:
        fig = px.box(clean, x="Class", y=feature, color="Class",
                     category_orders={"Class": SHORT_ORDER},
                     color_discrete_map=CLASS_COLORS)
        st.plotly_chart(style(fig, f"{feature} by Obesity Class"),
                        use_container_width=True)

    if feature == "Weight":
        st.info("Weight rises step by step across the classes with little "
                "overlap. This is why the model with Height and Weight scores so high.")


# ------------------------------------------------------ 4. Categorical features
def categorical(clean):
    feature = st.selectbox("Choose a categorical feature", CATEGORICAL)
    view = st.radio("Show as", ["Counts", "Percent within each class"],
                    horizontal=True)

    c1, c2 = st.columns([2, 3], gap="large")

    with c1:
        counts = clean[feature].value_counts()
        fig = go.Figure(go.Bar(
            x=counts.index.astype(str), y=counts.values,
            marker_color="#8FB8DE",
            text=counts.values, textposition="outside"))
        fig.update_yaxes(range=[0, counts.max() * 1.15])
        st.plotly_chart(style(fig, f"{feature} Counts"),
                        use_container_width=True)

    with c2:
        ct = pd.crosstab(clean["Class"], clean[feature]).reindex(SHORT_ORDER)
        if view != "Counts":
            ct = ct.div(ct.sum(axis=1), axis=0) * 100
            ct = ct.round(1)

        fig = px.bar(ct, barmode="stack" if view != "Counts" else "group")
        fig.update_xaxes(title="")
        fig.update_yaxes(title="%" if view != "Counts" else "Count")
        st.plotly_chart(style(fig, f"{feature} vs Obesity Class", legend=True),
                        use_container_width=True)

    if feature == "Gender":
        st.info("Obesity_Type_II is mostly male and Obesity_Type_III is mostly "
                "female. This comes from how the dataset was built, so mention it in your report.")


# ------------------------------------------------------------ 5. Relationships
def relationships(clean):
    c1, c2 = st.columns(2, gap="large")

    with c1:
        corr = clean[NUMERIC].corr().round(2)
        fig = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.index,
            colorscale="RdBu", zmin=-1, zmax=1,
            texttemplate="%{z}", showscale=False, xgap=2, ygap=2))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style(fig, "Correlation Heatmap", height=460),
                        use_container_width=True)

    with c2:
        fig = px.scatter(clean, x="Height", y="Weight", color="Class",
                         category_orders={"Class": SHORT_ORDER},
                         color_discrete_map=CLASS_COLORS, opacity=0.75)
        st.plotly_chart(style(fig, "Height vs Weight by Class", height=460,
                              legend=True),
                        use_container_width=True)

    st.caption("The classes form clean bands in the Height vs Weight plot. "
               "That is the data leakage: the label is calculated from these two columns.")


# ---------------------------------------------------------------------- render
def render():
    if not DATA_PATH.exists():
        st.error("data/ObesityDataSet.csv not found.")
        return

    raw, clean = load_data()

    t1, t2, t3, t4, t5 = st.tabs(["Overview", "Target", "Numeric",
                                  "Categorical", "Relationships"])
    with t1:
        overview(raw, clean)
    with t2:
        target(clean)
    with t3:
        numeric(clean)
    with t4:
        categorical(clean)
    with t5:
        relationships(clean)