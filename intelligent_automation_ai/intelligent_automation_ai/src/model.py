"""AI component: TF-IDF + Logistic Regression text classifier."""
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

MODEL_PATH = "models/ticket_classifier.joblib"


def train(data_path: str = "data/training_data.csv", model_path: str = MODEL_PATH) -> Pipeline:
    df = pd.read_csv(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["category"], test_size=0.2, random_state=42, stratify=df["category"])
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    pipe.fit(X_train, y_train)
    print(classification_report(y_test, pipe.predict(X_test)))
    joblib.dump(pipe, model_path)
    print(f"Model saved to {model_path}")
    return pipe


def load(model_path: str = MODEL_PATH) -> Pipeline:
    return joblib.load(model_path)


def predict(pipe: Pipeline, text: str):
    """Return (category, confidence)."""
    probs = pipe.predict_proba([text])[0]
    idx = probs.argmax()
    return pipe.classes_[idx], float(probs[idx])
