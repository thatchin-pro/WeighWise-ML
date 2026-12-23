import joblib
import pandas as pd
import streamlit as st

from datetime import datetime

from config import MODEL_PATH, ENCODER_PATH


@st.cache_resource
def load_files():
    model = joblib.load(MODEL_PATH)
    le = joblib.load(ENCODER_PATH)
    return model, le


def predict(data: dict):
    """Takes the 16 inputs as a dict.
    Returns the predicted class name and a table of probabilities."""
    model, le = load_files()
    input_df = pd.DataFrame([data])

    pred_number = model.predict(input_df)[0]
    pred_class = le.inverse_transform([pred_number])[0]
    probabilities = model.predict_proba(input_df)[0]

    prob_df = pd.DataFrame({
        "Class": le.classes_,
        "Probability (%)": (probabilities * 100).round(1),
    }).set_index("Class")

    return pred_class, prob_df

def add_history(name: str, data: dict, pred_class: str, group: str,
                confidence: float):
    """Saves one prediction (name + inputs + result) in the session."""
    if "history" not in st.session_state:
        st.session_state["history"] = []

    row = {
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Name": name,
        **data,
        "Predicted class": pred_class,
        "Category": group,
        "Confidence (%)": round(confidence, 1),
    }
    st.session_state["history"].append(row)


def get_history():
    """Returns all saved predictions as a table."""
    return pd.DataFrame(st.session_state.get("history", []))