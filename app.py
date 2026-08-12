
import streamlit as st
import joblib
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import re


# =========================
# Page Configuration
# =========================

st.set_page_config(
    page_title="Toxic Comment Detector",
    page_icon="🛡️",
    layout="centered"
)


# =========================
# Load Models
# =========================

BASE_PATH = "/content/toxic_comment_detector"

svm_model = joblib.load(
    f"{BASE_PATH}/svm_toxic_model.pkl"
)

tfidf_vectorizer = joblib.load(
    f"{BASE_PATH}/tfidf_vectorizer.pkl"
)

distilbert_path = f"{BASE_PATH}/distilbert_toxic_final"

tokenizer = AutoTokenizer.from_pretrained(
    distilbert_path
)

distilbert_model = AutoModelForSequenceClassification.from_pretrained(
    distilbert_path
)


# =========================
# Text Cleaning
# =========================

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# =========================
# Prediction Function
# =========================

def predict_toxicity(text):

    # SVM
    cleaned_text = clean_text(text)

    tfidf_input = tfidf_vectorizer.transform(
        [cleaned_text]
    )

    svm_prediction = svm_model.predict(
        tfidf_input
    )[0]

    svm_label = (
        "NON_TOXIC"
        if svm_prediction == 0
        else "TOXIC"
    )


    # DistilBERT
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    with torch.no_grad():
        outputs = distilbert_model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=1
    )

    prediction = torch.argmax(
        probabilities,
        dim=1
    ).item()

    distilbert_label = (
        "NON_TOXIC"
        if prediction == 0
        else "TOXIC"
    )

    confidence = (
        probabilities[0, prediction].item() * 100
    )

    return svm_label, distilbert_label, confidence


# =========================
# User Interface
# =========================

st.title("🛡️ Toxic Comment Detector")

st.write(
    "Enter a comment below to classify it as "
    "TOXIC or NON-TOXIC using SVM and DistilBERT."
)

comment = st.text_area(
    "Enter your comment:",
    placeholder="Type your comment here..."
)


if st.button("Predict"):

    if comment.strip() == "":
        st.warning("Please enter a comment.")

    else:

        svm_result, distilbert_result, confidence = (
            predict_toxicity(comment)
        )

        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.write("### SVM")
            st.write(f"**Prediction:** {svm_result}")

        with col2:
            st.write("### DistilBERT")
            st.write(f"**Prediction:** {distilbert_result}")
            st.write(
                f"**Confidence:** {confidence:.2f}%"
            )

        if svm_result == distilbert_result:
            st.success("Both models agree.")

        else:
            st.warning(
                "The models produced different predictions."
            )
