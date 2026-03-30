import pandas as pd
import joblib

pipeline = joblib.load("model/sentiment_pipeline.pkl")
vectorizer = pipeline.named_steps["tfidf"]
clf = pipeline.named_steps["clf"]

feature_names = vectorizer.get_feature_names_out()
classes = clf.classes_

# For binary classification, coef_ has shape (1, n_features)
coefs = clf.coef_[0]

# Largest negative values correspond to the negative class (classes_[0])
neg_indices = coefs.argsort()[:15]
neg_words = [feature_names[j] for j in neg_indices]
print(f"\nTop words for '{classes[0]}':")
print(", ".join(neg_words))

# Largest positive values correspond to the positive class (classes_[1])
pos_indices = coefs.argsort()[-15:][::-1]
pos_words = [feature_names[j] for j in pos_indices]
print(f"\nTop words for '{classes[1]}':")
print(", ".join(pos_words))