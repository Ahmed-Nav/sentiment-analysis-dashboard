import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/reviews.csv")

# Basic info
print(df.shape)           # how many rows and columns
print(df.dtypes)          # data types
print(df.isnull().sum())  # check for missing values
print(df["sentiment"].value_counts())  # class distribution

# Add useful columns
df["text_length"] = df["review"].str.len()
df["word_count"] = df["review"].str.split().str.len()

print(df[["text_length", "word_count"]].describe())

# Visualize class balance
df["sentiment"].value_counts().plot(kind="bar", color=["steelblue", "coral"])
plt.title("Sentiment distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("data/class_distribution.png")
plt.show()