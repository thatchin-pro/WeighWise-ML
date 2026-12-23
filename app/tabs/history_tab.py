import streamlit as st

from utils import get_history


def clear_history():
    st.session_state["history"] = []


def render():
    df = get_history()

    if df.empty:
        st.info("No predictions yet. Make a prediction in the Predict tab and it will appear here.")
        return

    st.write(f"Total predictions: **{len(df)}**")

    # newest first, with a number column
    df = df.iloc[::-1].reset_index(drop=True)
    df.insert(0, "No.", range(len(df), 0, -1))

    st.dataframe(df, use_container_width=True, hide_index=True)

    st.button("Clear history", on_click=clear_history)