import re
import pickle
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Movie Review Sentiment Analysis", page_icon="🎬", layout="centered")
BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(BASE_DIR / "sentiment_model.keras")
    objects = []
    for name in ["scaler.pkl", "label_encoder.pkl", "embedding_lookup.pkl"]:
        with open(BASE_DIR / name, "rb") as f:
            objects.append(pickle.load(f))
    return (model, *objects)


try:
    model, scaler, encoder, embedding_lookup = load_artifacts()
except Exception as e:
    st.error(f"Failed to load model files: {e}")
    st.stop()


def clean_text(text):  # must match the notebook
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"[^a-z ]", " ", text)
    return text.split()


st.title("🎬 Movie Review Sentiment Analysis")
st.write("Predict whether a movie review is **Positive** or **Negative**.")

samples = {
    "😊 Positive": "A wonderful film with brilliant acting. I loved every minute of it.",
    "😠 Negative": "Boring, predictable and far too long. A complete waste of time.",
}
st.session_state.setdefault("review", "")
st.caption("Try a sample review:")
for col, (label, text) in zip(st.columns(len(samples)), samples.items()):
    if col.button(label, use_container_width=True):
        st.session_state.review = text

review = st.text_area("Enter Review", key="review", height=150)

if st.button("Predict Sentiment", type="primary", use_container_width=True):
    words = [w for w in clean_text(review) if w in embedding_lookup]
    if not words:
        st.warning("Please enter a review in English.")
    else:
        vector = np.mean([embedding_lookup[w] for w in words], axis=0, dtype=np.float32)
        probs = model.predict(scaler.transform(vector.reshape(1, -1)), verbose=0)[0]
        i = int(np.argmax(probs))
        sentiment = str(encoder.classes_[i])
        show = st.success if sentiment == "positive" else st.error
        show(f"Prediction: **{sentiment.capitalize()}**")
        st.metric("Confidence", f"{probs[i] * 100:.2f}%")
        st.subheader("Prediction Probabilities")
        for label, p in zip(encoder.classes_, probs):
            st.progress(float(p), text=f"{label.capitalize()}: {p * 100:.2f}%")
