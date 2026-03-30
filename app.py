import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from preprocess import preprocess   # your preprocess function

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sentiment Dashboard",
    page_icon="💬",
    layout="wide"
)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("model/sentiment_pipeline.pkl")

pipeline = load_model()

# ── Helper ────────────────────────────────────────────────────────────────────
def predict(text: str):
    clean = preprocess(text)
    label = pipeline.predict([clean])[0]
    proba = pipeline.predict_proba([clean])[0]
    classes = pipeline.classes_
    confidence = dict(zip(classes, proba))
    return label, confidence

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("Sentiment Analyzer")
st.sidebar.markdown("Classify text as positive or negative using a TF-IDF + Logistic Regression model.")

# ── Main layout ───────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["Single review", "Batch CSV analysis"])

# TAB 1 — single prediction
with tab1:
    st.subheader("Analyze a review")
    user_input = st.text_area(
        "Enter review text",
        placeholder="e.g. This product exceeded all my expectations...",
        height=140
    )

    if st.button("Analyze", use_container_width=True):
        if user_input.strip():
            label, confidence = predict(user_input)

            col1, col2 = st.columns(2)

            with col1:
                color = "🟢" if label == "positive" else "🔴"
                st.metric("Sentiment", f"{color} {label.capitalize()}")

            with col2:
                top_conf = max(confidence.values())
                st.metric("Confidence", f"{top_conf * 100:.1f}%")

            # confidence bar chart
            fig, ax = plt.subplots(figsize=(5, 2.5))
            colors = ["#4CAF50" if c == "positive" else "#F44336" for c in confidence.keys()]
            bars = ax.barh(list(confidence.keys()), list(confidence.values()), color=colors)
            ax.set_xlim(0, 1)
            ax.set_xlabel("Probability")
            ax.set_title("Prediction confidence")
            for bar, val in zip(bars, confidence.values()):
                ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                        f"{val:.2%}", va="center", fontsize=10)
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.warning("Please enter some text first.")

# TAB 2 — batch analysis
with tab2:
    st.subheader("Analyze a CSV file")
    st.markdown("Upload a CSV with a `text` column. The model will predict sentiment for every row.")

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file:
        df = pd.read_csv(uploaded_file)

        if "text" not in df.columns:
            st.error("CSV must have a column named 'text'.")
        else:
            with st.spinner("Running predictions..."):
                df["clean_text"] = df["text"].apply(preprocess)
                df["sentiment"] = pipeline.predict(df["clean_text"])
                probas = pipeline.predict_proba(df["clean_text"])
                classes = pipeline.classes_
                for i, cls in enumerate(classes):
                    df[f"prob_{cls}"] = probas[:, i]
                df["confidence"] = df[[f"prob_{c}" for c in classes]].max(axis=1)

            st.success(f"Analyzed {len(df)} reviews.")

            # Summary metrics
            col1, col2, col3 = st.columns(3)
            counts = df["sentiment"].value_counts()
            col1.metric("Total reviews", len(df))
            col2.metric("Positive", counts.get("positive", 0))
            col3.metric("Negative", counts.get("negative", 0))

            # Pie chart
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.pie(
                counts.values,
                labels=counts.index,
                autopct="%1.1f%%",
                colors=["#4CAF50", "#F44336"]
            )
            ax.set_title("Sentiment breakdown")
            st.pyplot(fig)

            # Confidence distribution
            fig2, ax2 = plt.subplots(figsize=(6, 3))
            df["confidence"].hist(bins=20, ax=ax2, color="steelblue", edgecolor="white")
            ax2.set_xlabel("Confidence score")
            ax2.set_ylabel("Number of reviews")
            ax2.set_title("Confidence distribution")
            plt.tight_layout()
            st.pyplot(fig2)

            # Raw data table
            st.dataframe(
                df[["text", "sentiment", "confidence"]].sort_values(
                    "confidence", ascending=False
                ),
                use_container_width=True
            )

            # Download results
            csv_out = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download results as CSV",
                csv_out,
                "sentiment_results.csv",
                "text/csv"
            )