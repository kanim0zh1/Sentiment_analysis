import streamlit as st
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

# Load model and tokenizer
model_path = "./sentiment_model"  # folder where you saved DistilBERT
tokenizer = DistilBertTokenizer.from_pretrained(model_path)
model = DistilBertForSequenceClassification.from_pretrained(model_path)
model.eval()

# Mapping
id2label = {0: "negative", 1: "neutral", 2: "positive"}

# App title
st.title("🧠 Sentiment Analysis using DistilBERT")
st.write("Enter a review below to analyze the sentiment!")

# Input text
user_input = st.text_area("Your review:")

if st.button("Analyze Sentiment"):
    if user_input.strip():
        # Tokenize
        inputs = tokenizer(user_input, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=1)
            pred_idx = torch.argmax(probs, dim=1).item()
            confidence = probs[0][pred_idx].item()
            sentiment = id2label[pred_idx]

        st.markdown(f"### Sentiment: **{sentiment}**")
        st.markdown(f"Confidence: **{confidence:.2f}**")
    else:
        st.warning("Please enter some text for analysis.")
