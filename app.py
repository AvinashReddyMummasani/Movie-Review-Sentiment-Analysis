import pickle
import numpy as np
import streamlit as st
from model_and_preprocessing import text_to_vec

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("Movie Review Sentiment Analysis")

if "message" not in st.session_state:
    st.session_state["message"] = ""

def submit():
    review = st.session_state.get("review", "").strip()
    if not review:
        st.session_state["message"] = "Please enter a review."
        return
    try:
        vec = text_to_vec(review)
        vec = np.asarray(vec).reshape(1, -1)
        pred = model.predict(vec)[0]
        st.session_state["message"] = "Positive" if pred == 1 else "Negative"
    except Exception as e:
        st.session_state["message"] = f"Prediction failed: {e}"

def reset():
    st.session_state["review"] = ""
    st.session_state["message"] = ""

review = st.text_area("Enter Review", height=150, key="review")

col1, col2 = st.columns(2)
with col1:
    st.button("Submit", on_click=submit)
with col2:
    st.button("Reset", on_click=reset)

if st.session_state["message"]:
    st.write(st.session_state["message"])

