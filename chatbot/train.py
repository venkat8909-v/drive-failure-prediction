"""Train the chatbot's intent classifier: a simple bag-of-words+Dense NN and an Embedding+LSTM
variant, both on the hand-written corpus in chatbot/data/intents.json. Standalone script -
does not touch src/, app/, or the project's model_bundle.joblib.

Run: python chatbot/train.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chatbot import settings  # noqa: E402
from chatbot.nlu_preprocessing import (  # noqa: E402
    build_keras_tokenizer,
    build_vocab,
    texts_to_padded_sequences,
    tokenize,
    vectorize_corpus_bow,
)

SEED = 42


def load_training_pairs() -> tuple[list[str], list[str]]:
    """Return (patterns, tags) flattened from chatbot/data/intents.json."""
    data = json.loads(settings.INTENTS_PATH.read_text(encoding="utf-8"))
    patterns, tags = [], []
    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            patterns.append(pattern)
            tags.append(intent["tag"])
    return patterns, tags


def train_simple_model(token_lists, y, label_encoder, num_classes):
    """Bag-of-words + feedforward Dense NN (the 'classic' intent-classifier pattern)."""
    import tensorflow as tf
    from tensorflow import keras

    vocab = build_vocab(token_lists)
    X = vectorize_corpus_bow(token_lists, vocab)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    tf.random.set_seed(SEED)
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(len(vocab),)),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(
        X_train, y_train, validation_data=(X_val, y_val), epochs=200, batch_size=8, verbose=0
    )

    val_pred = model.predict(X_val, verbose=0).argmax(axis=1)
    report = {
        "train_accuracy": float(history.history["accuracy"][-1]),
        "val_accuracy": float(history.history["val_accuracy"][-1]),
        "confusion_matrix": confusion_matrix(y_val, val_pred, labels=range(num_classes)).tolist(),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
    }

    settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(settings.SIMPLE_MODEL_PATH)
    settings.VOCAB_PATH.write_text(json.dumps(vocab), encoding="utf-8")
    return report


def train_lstm_model(token_lists, y, num_classes):
    """Trainable word embeddings + LSTM - shows students how sequence models improve on bag-of-words."""
    import tensorflow as tf
    from tensorflow import keras

    tokenizer = build_keras_tokenizer(token_lists, settings.MAX_VOCAB_SIZE)
    X = texts_to_padded_sequences(tokenizer, token_lists, settings.MAX_SEQUENCE_LENGTH)
    vocab_size = min(settings.MAX_VOCAB_SIZE, len(tokenizer.word_index) + 1) + 1

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    tf.random.set_seed(SEED)
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(settings.MAX_SEQUENCE_LENGTH,)),
            keras.layers.Embedding(input_dim=vocab_size, output_dim=16),
            keras.layers.LSTM(32),
            keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(
        X_train, y_train, validation_data=(X_val, y_val), epochs=200, batch_size=8, verbose=0
    )

    val_pred = model.predict(X_val, verbose=0).argmax(axis=1)
    report = {
        "train_accuracy": float(history.history["accuracy"][-1]),
        "val_accuracy": float(history.history["val_accuracy"][-1]),
        "confusion_matrix": confusion_matrix(y_val, val_pred, labels=range(num_classes)).tolist(),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
    }

    settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(settings.LSTM_MODEL_PATH)
    settings.TOKENIZER_PATH.write_text(tokenizer.to_json(), encoding="utf-8")
    return report


def plot_training_curves(simple_report: dict, lstm_report: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    settings.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, report, title in zip(axes, [simple_report, lstm_report], ["Simple (BoW+Dense)", "LSTM"]):
        ax.plot(report["history"]["accuracy"], label="train acc")
        ax.plot(report["history"]["val_accuracy"], label="val acc")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.set_ylabel("accuracy")
        ax.legend()
    fig.tight_layout()
    fig.savefig(settings.FIGURES_DIR / "training_curves.png")
    plt.close(fig)


def main() -> None:
    patterns, tags = load_training_pairs()
    token_lists = [tokenize(p) for p in patterns]

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(tags)
    num_classes = len(label_encoder.classes_)

    print(f"Loaded {len(patterns)} training phrases across {num_classes} intents.")

    simple_report = train_simple_model(token_lists, y, label_encoder, num_classes)
    print(f"Simple model: train_acc={simple_report['train_accuracy']:.3f} val_acc={simple_report['val_accuracy']:.3f}")

    lstm_report = train_lstm_model(token_lists, y, num_classes)
    print(f"LSTM model:   train_acc={lstm_report['train_accuracy']:.3f} val_acc={lstm_report['val_accuracy']:.3f}")

    settings.LABEL_CLASSES_PATH.write_text(
        json.dumps(label_encoder.classes_.tolist()), encoding="utf-8"
    )

    settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    settings.TRAINING_REPORT_PATH.write_text(
        json.dumps({"simple": simple_report, "lstm": lstm_report, "num_intents": num_classes, "num_phrases": len(patterns)}, indent=2),
        encoding="utf-8",
    )
    plot_training_curves(simple_report, lstm_report)
    print(f"Artifacts saved to {settings.MODELS_DIR}")
    print(f"Report saved to {settings.TRAINING_REPORT_PATH}")


if __name__ == "__main__":
    main()
