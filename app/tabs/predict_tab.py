import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go

from utils import predict, add_history

from config import (GENDER_OPTIONS, YES_NO, NO_YES, FREQ_OPTIONS,
                    TRANSPORT_OPTIONS, GROUPS)
from utils import predict

# Natural order, from lowest to highest weight
ORDER = ["Insufficient_Weight", "Normal_Weight", "Overweight_Level_I",
         "Overweight_Level_II", "Obesity_Type_I", "Obesity_Type_II",
         "Obesity_Type_III"]

SHORT = {"Insufficient_Weight": "Under", "Normal_Weight": "Normal",
         "Overweight_Level_I": "Over I", "Overweight_Level_II": "Over II",
         "Obesity_Type_I": "Obese I", "Obesity_Type_II": "Obese II",
         "Obesity_Type_III": "Obese III"}

# Inputs that start empty
EMPTY_KEYS = ["name", "gender", "age", "height", "weight", "family_history",
              "favc", "caec", "smoke", "scc", "calc", "mtrans"]

# Sliders and their starting values
SLIDER_DEFAULTS = {"fcvc": 1, "ncp": 1, "ch2o": 1, "faf": 0, "tue": 0}


def clear_inputs():
    """Runs when Clear is clicked: resets every input."""
    for key in EMPTY_KEYS:
        st.session_state[key] = None
    for key, value in SLIDER_DEFAULTS.items():
        st.session_state[key] = value


def show_category(group, color):
    message = f"Category: **{group}**"
    if color == "success":
        st.success(message)
    elif color == "warning":
        st.warning(message)
    elif color == "error":
        st.error(message)
    else:
        st.info(message)


def style(fig, title):
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=16)),
        height=320,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    axis_style = dict(
        showline=True,
        linewidth=1.5,
        linecolor="#CCCCCC",
        mirror=True,
        ticks="outside",
        tickwidth=1.5,
        tickcolor="#CCCCCC",
        showgrid=False,
        zeroline=False,
    )
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    return fig


def get_values(prob_df):
    values = prob_df["Probability (%)"].astype(float).reindex(ORDER).round(1)
    labels = [SHORT[c] for c in ORDER]
    return labels, values.values


def bar_chart(prob_df, pred_class):
    labels, values = get_values(prob_df)
    colors = ["#EF553B" if c == pred_class else "#8FB8DE" for c in ORDER]

    fig = go.Figure(go.Bar(
        x=labels, y=values, marker_color=colors,
        text=[f"{v:.1f}" for v in values], textposition="outside"))
    fig.update_yaxes(range=[0, 115])
    return style(fig, "Bar Chart")


def step_chart(prob_df, pred_class):
    labels, values = get_values(prob_df)
    colors = ["#EF553B" if c == pred_class else "#636EFA" for c in ORDER]

    fig = go.Figure(go.Scatter(
        x=labels, y=values, mode="lines+markers", line_shape="hv",
        line=dict(width=3, color="#636EFA"),
        marker=dict(size=10, color=colors)))
    fig.update_yaxes(range=[-5, 110])
    return style(fig, "Step Plot")


def donut_chart(prob_df):
    top = (prob_df["Probability (%)"].astype(float)
           .sort_values(ascending=False).head(3).round(1))

    fig = go.Figure(go.Pie(
        labels=top.index, values=top.values, hole=0.6,
        textinfo="none", sort=False))
    fig.add_annotation(text=f"<b>{top.iloc[0]:.1f}%</b>", showarrow=False,
                       font=dict(size=22))
    style(fig, "Top 3 Classes")
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.05,
                    xanchor="center", x=0.5),
        margin=dict(l=10, r=10, t=50, b=60))
    fig.update_layout(
        shapes=[dict(type="rect", xref="paper", yref="paper",
                     x0=0, y0=0, x1=1, y1=1,
                     line=dict(color="#CCCCCC", width=1.5))]
    )
    return fig


def render():
    # ---------- INPUTS ----------
    st.subheader("Your details")
    name = st.text_input("Name", placeholder="Enter your name", key="name")
    center, right = st.columns(2, gap="large")

    with center:
        gender = st.selectbox("Gender", GENDER_OPTIONS, index=None,
                              placeholder="Select gender", key="gender")
        age = st.number_input("Age (years)", min_value=10, max_value=100,
                              value=None, placeholder="Enter age", key="age")
        height = st.number_input("Height (meters)", min_value=1.0, max_value=2.5,
                                 value=None, step=0.01, placeholder="e.g. 1.70",
                                 key="height")
        weight = st.number_input("Weight (kg)", min_value=20.0, max_value=300.0,
                                 value=None, step=0.5, placeholder="e.g. 70",
                                 key="weight")
        family_history = st.selectbox("Family history of overweight", YES_NO,
                                      index=None, placeholder="Select",
                                      key="family_history")
        favc = st.selectbox("Eat high-calorie food often", YES_NO,
                            index=None, placeholder="Select", key="favc")
        caec = st.selectbox("Eating between meals", FREQ_OPTIONS,
                            index=None, placeholder="Select", key="caec")
        smoke = st.selectbox("Do you smoke", NO_YES,
                             index=None, placeholder="Select", key="smoke")

    with right:
        scc = st.selectbox("Monitor your calories", NO_YES,
                           index=None, placeholder="Select", key="scc")
        calc = st.selectbox("Alcohol", FREQ_OPTIONS,
                            index=None, placeholder="Select", key="calc")
        mtrans = st.selectbox("Main transport", TRANSPORT_OPTIONS,
                              index=None, placeholder="Select", key="mtrans")

        fcvc = st.slider("Vegetables (1=never, 2=sometimes, 3=always)",
                         1, 3, 1, key="fcvc")
        ncp = st.slider("Main meals per day", 1, 4, 1, key="ncp")
        ch2o = st.slider("Daily water (1=<1L, 2=1-2L, 3=>2L)",
                         1, 3, 1, key="ch2o")
        faf = st.slider("Activity (0=none, 1=1-2d, 2=2-4d, 3=4-5d)",
                        0, 3, 0, key="faf")
        tue = st.slider("Devices (0=0-2h, 1=3-5h, 2=>5h)", 0, 2, 0, key="tue")

    # Color for the Clear button (grey-blue). Change the hex codes to any color you like.
    st.markdown(
        """
        <style>
        .st-key-clear_btn button {
            background-color: #1E88E5;
            color: white;
            border: none;
        }
        .st-key-clear_btn button:hover {
            background-color: #1565C0;
            color: white;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    b1, b2 = st.columns([3, 1])
    with b1:
        clicked = st.button("Predict", type="primary", use_container_width=True)
    with b2:
        st.button("Clear", key="clear_btn", on_click=clear_inputs,
                  use_container_width=True)

    # ---------- RESULTS ----------
    if clicked:
        # sliders always have a value, so only check the other inputs
        required = [name,gender, age, height, weight, family_history, favc,
                    caec, smoke, scc, calc, mtrans]

        if any(v is None for v in required):
            st.warning("Please fill in all the fields before predicting.")
            return

        data = {
            "Gender": gender,
            "Age": age,
            "Height": height,
            "Weight": weight,
            "family_history_with_overweight": family_history,
            "FAVC": favc,
            "FCVC": fcvc,
            "NCP": ncp,
            "CAEC": caec,
            "SMOKE": smoke,
            "CH2O": ch2o,
            "SCC": scc,
            "FAF": faf,
            "TUE": tue,
            "CALC": calc,
            "MTRANS": mtrans,
        }

        pred_class, prob_df = predict(data)
        group, color = GROUPS[pred_class]

        # save this prediction to history
        add_history(name.strip(), data, pred_class, group,
                    float(prob_df["Probability (%)"].max()))

        st.divider()
        st.markdown('<div id="result-anchor"></div>', unsafe_allow_html=True)
        st.subheader("Result")

        # scroll down to the result
        components.html(
            """
            <script>
                setTimeout(function () {
                    const el = window.parent.document.getElementById("result-anchor");
                    if (el) { el.scrollIntoView({behavior: "smooth", block: "start"}); }
                }, 300);
            </script>
            """,
            height=0,
        )

        t1, t2 = st.columns([1, 1], gap="large")
        with t1:
            st.success(f"Predicted class: **{pred_class}**")
        with t2:
            show_category(group, color)

        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            st.plotly_chart(bar_chart(prob_df, pred_class),
                            use_container_width=True)
        with c2:
            st.plotly_chart(step_chart(prob_df, pred_class),
                            use_container_width=True)
        with c3:
            st.plotly_chart(donut_chart(prob_df),
                            use_container_width=True)
  
        table_df = prob_df.reset_index()   

        st.dataframe(
            table_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Class": st.column_config.TextColumn("Class", width="large"),
                "Probability (%)": st.column_config.NumberColumn(
                    "Probability (%)", format="%.1f", width="small"),
            },
        )