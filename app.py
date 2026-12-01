# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 23:48:47 2026

@author: midhu
"""

"""
ISY503 Assessment 3: Sentiment Analysis web app
Run this AFTER train_model.py (it needs sentiment_model.keras and tokenizer.pickle)
Press F5 in Spyder, wait for the link, then open it in your browser.
"""

import os
import re
import html
import pickle

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import gradio as gr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_LENGTH = 200  # must match train_model.py

print("Loading the trained model, please wait...")
model = tf.keras.models.load_model(os.path.join(BASE_DIR, "sentiment_model.keras"))
with open(os.path.join(BASE_DIR, "tokenizer.pickle"), "rb") as f:
    tokenizer = pickle.load(f)
print("Model loaded. Starting the web page...")


def clean_text(text):
    """Same cleaning as training, so new text looks familiar to the model."""
    text = html.unescape(text)
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def analyse_sentiment(review):
    """Takes the typed review, returns Positive or Negative with confidence."""
    if not review or not review.strip():
        return "Please type a review first."
    cleaned = clean_text(review)
    sequence = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(sequence, maxlen=MAX_LENGTH,
                           padding="post", truncating="post")
    score = float(model.predict(padded, verbose=0)[0][0])
    if score >= 0.5:
        return f"Positive review\n(confidence: {score * 100:.1f}%)"
    return f"Negative review\n(confidence: {(1 - score) * 100:.1f}%)"


# ----- The web page: one text box, one button, one result -----
demo = gr.Interface(
    fn=analyse_sentiment,
    inputs=gr.Textbox(lines=4, label="Type a customer review here"),
    outputs=gr.Textbox(label="Result"),
    title="Sentiment Analysis of Customer Reviews",
    description="ISY503 Assessment 3. Type a product review and click Submit "
                "to find out if it is positive or negative.",
    examples=[
        ["This book was absolutely wonderful, I loved every page!"],
        ["Terrible product, it broke after one day. Waste of money."],
        ["I was worried about the quality but this exceeded all my expectations."],
    ],
)

if __name__ == "__main__":
    demo.launch()
