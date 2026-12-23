import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, classification_report,
                             confusion_matrix)

from config import TEST_PATH
from utils import load_files

ORDER = ["Insufficient_Weight", "Normal_Weight", "Overweight_Level_I",
         "Overweight_Level_II", "Obesity_Type_I", "Obesity_Type_II",
         "Obesity_Type_III"]

SHORT = {"Insufficient_Weight": "Under", "Normal_Weight": "Normal",
         "Overweight_Level_I": "Over I", "Overweight_Level_II": "Over II",
         "Obesity_Type_I": "Obese I", "Obesity_Type_II": "Obese II",
         "Obesity_Type_III": "Obese III"}


@st.cache_data
def compute_metrics():
    model, le = load_files()
    test = pd.read_csv(TEST_PATH)

    X_test = test.drop(columns=["NObeyesdad"])
    y_true = le.transform(test["NObeyesdad"])
    y_pred = model.predict(X_test)

    names = list(le.classes_)
    report = classification_report(y_true, y_pred, target_names=names,
                                   output_dict=True)
    cm = confusion_matrix(y_true, y_pred)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, average="macro"),
        "precision": precision_score(y_true, y_pred, average="macro"),
        "recall": recall_score(y_true, y_pred, average="macro"),
        "n": len(y_true),
        "report": report,
        "cm": cm,
        "names": names,
    }


def style(fig, title, height=380):
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=16)),
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def confusion_chart(cm, names, as_percent):
    # reorder rows and columns into the natural class order
    idx = [names.index(c) for c in ORDER]
    cm = cm[np_ix(idx)]
    labels = [SHORT[c] for c in ORDER]

    if as_percent:
        z = (cm / cm.sum(axis=1, keepdims=True) * 100).round(1)
        template = "%{z}%"
    else:
        z = cm
        template = "%{z}"

    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels, colorscale="Blues",
        texttemplate=template, textfont=dict(size=14),
        showscale=False, xgap=2, ygap=2))

    axis = dict(showline=True, linewidth=1.5, linecolor="#CCCCCC",
                mirror=True, ticks="outside", tickcolor="#CCCCCC")
    fig.update_xaxes(title="Predicted", side="bottom", **axis)
    fig.update_yaxes(title="Actual", autorange="reversed", **axis)
    return style(fig, "Confusion Matrix", height=480)


def np_ix(idx):
    import numpy as np
    return np.ix_(idx, idx)


def f1_chart(report):
    values = [report[c]["f1-score"] * 100 for c in ORDER]
    labels = [SHORT[c] for c in ORDER]

    fig = go.Figure(go.Bar(
        x=labels, y=values, marker_color="#8FB8DE",
        text=[f"{v:.1f}" for v in values], textposition="outside"))
    axis = dict(showline=True, linewidth=1.5, linecolor="#CCCCCC",
                mirror=True, ticks="outside", tickcolor="#CCCCCC",
                showgrid=False)
    fig.update_xaxes(**axis)
    fig.update_yaxes(range=[0, 115], **axis)
    return style(fig, "F1-score by Class (%)", height=480)


def render():
    if not TEST_PATH.exists():
        st.error("data/test.csv not found. Add the saving lines to main.py "
                 "and run it once.")
        return

    m = compute_metrics()

    # ---------- 1. Metric cards ----------
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Accuracy", f"{m['accuracy'] * 100:.1f}%")
    k2.metric("Macro F1", f"{m['f1'] * 100:.1f}%")
    k3.metric("Macro Precision", f"{m['precision'] * 100:.1f}%")
    k4.metric("Macro Recall", f"{m['recall'] * 100:.1f}%")
    k5.metric("Test samples", m["n"])

    st.divider()

    # ---------- 2. Classification report ----------
    st.subheader("Classification Report")

    rows = []
    for c in ORDER:
        r = m["report"][c]
        rows.append({"Class": c, "Precision": r["precision"],
                     "Recall": r["recall"], "F1-score": r["f1-score"],
                     "Support": int(r["support"])})
    for label, key in [("Macro average", "macro avg"),
                       ("Weighted average", "weighted avg")]:
        r = m["report"][key]
        rows.append({"Class": label, "Precision": r["precision"],
                     "Recall": r["recall"], "F1-score": r["f1-score"],
                     "Support": int(r["support"])})

    report_df = pd.DataFrame(rows)

    bar = lambda name: st.column_config.ProgressColumn(
        name, min_value=0.0, max_value=1.0, format="%.2f")

    st.dataframe(
        report_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Class": st.column_config.TextColumn("Class", width="medium"),
            "Precision": bar("Precision"),
            "Recall": bar("Recall"),
            "F1-score": bar("F1-score"),
            "Support": st.column_config.NumberColumn("Support", width="small"),
        },
    )

    st.divider()

    # ---------- 3. Charts ----------
    st.subheader("Confusion Matrix")
    view = st.radio("Show values as", ["Counts", "Percent (per actual class)"],
                    horizontal=True)

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.plotly_chart(
            confusion_chart(m["cm"], m["names"], view != "Counts"),
            use_container_width=True)
    with right:
        st.plotly_chart(f1_chart(m["report"]), use_container_width=True)

    st.caption("Rows = actual class, columns = predicted class. "
               "Numbers on the diagonal are correct predictions. "
               "This model uses Height and Weight, so the scores are very high.")