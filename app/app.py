import streamlit as st

st.set_page_config(page_title="Obesity Level Predictor",
                   page_icon="⚖️",
                   layout="wide")

from tabs import predict_tab, eda_tab, performance_tab, history_tab

PAGES = {
    "🔮 Predict": predict_tab,
    "📊 EDA": eda_tab,
    "🎯 Performance": performance_tab,
    "🕘 History": history_tab,
}

# Left sidebar navigation
st.sidebar.title("⚖️ Obesity Predictor")
choice = st.sidebar.radio("Go to", list(PAGES.keys()))
st.sidebar.caption("This is an estimate, not a medical diagnosis.")

# Show the selected page
st.title(choice)
PAGES[choice].render()