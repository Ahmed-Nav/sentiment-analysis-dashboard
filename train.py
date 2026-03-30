import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download("stopwords")

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

def preprocess(text: str) -> str:
    # lowercase
    text = text.lower()
    # remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)
    # remove punctuation and numbers
    text = re.sub(r"[^a-z\s]", "", text)
    # tokenize
    tokens = text.split()
    # remove stopwords and stem
    tokens = [stemmer.stem(t) for t in tokens if t not in stop_words]
    return " ".join(tokens)

# test it
print(preprocess("This is an AMAZING product! Highly recommended!!!"))
# → "amaz product highli recommend"

# 1. Load data
df = pd.read_csv("data/reviews.csv").dropna()
df["clean_text"] = df["review"].apply(preprocess)

X = df["clean_text"]
y = df["sentiment"]

# 2. Train/test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Build a pipeline: TF-IDF → Logistic Regression
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=10000,   # keep top 10k terms
        ngram_range=(1, 2),   # unigrams + bigrams ("not good" matters!)
        min_df=2,             # ignore terms appearing fewer than 2 times
        max_df=0.95           # ignore terms in 95%+ of docs (too common)
    )),
    ("clf", LogisticRegression(
        max_iter=1000,
        C=1.0,                # regularization strength (tune this)
        class_weight="balanced"  # handles imbalanced datasets
    ))
])

# 4. Train
pipeline.fit(X_train, y_train)

# 5. Evaluate
y_pred = pipeline.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification report:")
print(classification_report(y_test, y_pred))

# 6. Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=pipeline.classes_)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=pipeline.classes_,
            yticklabels=pipeline.classes_, cmap="Blues")
plt.title("Confusion matrix")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("model/confusion_matrix.png")
plt.show()

# 7. Save the pipeline (vectorizer + model together)
joblib.dump(pipeline, "model/sentiment_pipeline.pkl")
print("Model saved to model/sentiment_pipeline.pkl")