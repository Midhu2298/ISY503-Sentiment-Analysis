"""
ISY503 Assessment 3: Sentiment Analysis (NLP project)
Trains a neural network to classify Amazon reviews as positive or negative.
Run this file in Spyder (press F5). Training takes a few minutes.
It creates two files: sentiment_model.keras and tokenizer.pickle
"""

import os
import re
import html
import pickle
import random

import numpy as np

# ----- Settings (written once here so they are easy to change) -----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(BASE_DIR, "sorted_data_acl")
CATEGORIES = ["books", "dvd", "electronics", "kitchen_&_housewares"]
MAX_WORDS = 10000      # keep the 10,000 most common words
MAX_LENGTH = 200       # every review is padded or cut to 200 words
EMBEDDING_SIZE = 64    # size of the word meaning vectors
EPOCHS = 10            # maximum rounds of training
BATCH_SIZE = 64        # reviews per learning step
SEED = 42              # fixed seed so results are reproducible

random.seed(SEED)
np.random.seed(SEED)

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ----- Step 1: Read the reviews from the dataset folders -----
def load_reviews():
    """Each .review file holds many reviews inside <review_text> tags."""
    reviews = []
    for category in CATEGORIES:
        for filename, label in [("positive.review", 1), ("negative.review", 0)]:
            path = os.path.join(DATA_FOLDER, category, filename)
            if not os.path.exists(path):
                print("MISSING FILE:", path)
                continue
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            blocks = re.findall(r"<review_text>(.*?)</review_text>",
                                content, re.DOTALL | re.IGNORECASE)
            for block in blocks:
                text = block.strip()
                if text:
                    reviews.append((text, label))
            print(f"Loaded {len(blocks)} reviews from {category}/{filename}")
    print("Total reviews loaded:", len(reviews))
    return reviews


# ----- Step 2: Clean the text -----
def clean_text(text):
    text = html.unescape(text)              # fix things like &amp;
    text = text.lower()                     # "Great" and "great" become the same
    text = re.sub(r"<[^>]+>", " ", text)    # remove leftover tags
    text = re.sub(r"[^a-z\s']", " ", text)  # keep letters, spaces, apostrophes
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ----- Step 3: Remove outlier reviews -----
def remove_outliers(reviews, min_words=3, max_words=1000):
    kept = [(t, l) for t, l in reviews if min_words <= len(t.split()) <= max_words]
    print(f"Outlier removal: removed {len(reviews) - len(kept)}, kept {len(kept)}")
    return kept


# ----- Step 4: Encode words as numbers, pad to equal length -----
def encode_reviews(texts):
    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    sequences = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(sequences, maxlen=MAX_LENGTH,
                           padding="post", truncating="post")
    return padded, tokenizer


# ----- Step 5: Shuffle and split into train / validation / test -----
def split_data(features, labels):
    order = np.arange(len(features))
    np.random.shuffle(order)
    features, labels = features[order], labels[order]
    total = len(features)
    train_end = int(total * 0.70)
    val_end = int(total * 0.85)
    print(f"Split: {train_end} train, {val_end - train_end} validation, "
          f"{total - val_end} test")
    return (features[:train_end], labels[:train_end]), \
           (features[train_end:val_end], labels[train_end:val_end]), \
           (features[val_end:], labels[val_end:])


# ----- Steps 6-8: Define and build the neural network -----
def build_model():
    model = tf.keras.Sequential([
        # mask_zero=True: ignore the padding zeros in short reviews
        tf.keras.layers.Embedding(MAX_WORDS, EMBEDDING_SIZE, mask_zero=True),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.4),  # stops the model memorising answers
        tf.keras.layers.Dense(1, activation="sigmoid")  # 0 = negative, 1 = positive
    ])
    model.compile(optimizer="adam",
                  loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model


# ----- Main program -----
def main():
    print("=" * 60)
    print("ISY503 Sentiment Analysis: training started")
    print("=" * 60)

    raw_reviews = load_reviews()
    if len(raw_reviews) == 0:
        print("No reviews found. Check that the sorted_data_acl folder")
        print("is in the same folder as this file.")
        return

    cleaned = [(clean_text(text), label) for text, label in raw_reviews]
    kept = remove_outliers(cleaned)

    texts = [text for text, _ in kept]
    labels = np.array([label for _, label in kept])

    features, tokenizer = encode_reviews(texts)
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = \
        split_data(features, labels)

    model = build_model()

    print("\nTraining the model (this is the slow part)...")
    # Early stopping: watch the practice-test score and keep the best version.
    # Training stops by itself if the model starts memorising.
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=2, restore_best_weights=True)
    model.fit(x_train, y_train,
              validation_data=(x_val, y_val),
              epochs=EPOCHS,
              batch_size=BATCH_SIZE,
              callbacks=[early_stop])

    print("\nTesting on reviews the model has never seen...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"TEST ACCURACY: {test_accuracy * 100:.2f}%")

    model.save(os.path.join(BASE_DIR, "sentiment_model.keras"))
    with open(os.path.join(BASE_DIR, "tokenizer.pickle"), "wb") as f:
        pickle.dump(tokenizer, f)
    print("\nSaved: sentiment_model.keras and tokenizer.pickle")
    print("Training complete!")


if __name__ == "__main__":
    main()
