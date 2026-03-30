# Sentiment Analysis Dashboard

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E)
![NLTK](https://img.shields.io/badge/NLTK-Natural_Language_Toolkit-green)

A professional, end-to-end Machine Learning web application for sentiment analysis. This project features a custom-trained Natural Language Processing (NLP) model deployed via a sleek, interactive Streamlit dashboard. It enables users to perform both real-time single-text analysis and bulk inference via CSV uploads.

## 🚀 Key Features

- **Interactive Dashboard:** A responsive user interface built with Streamlit.
- **Real-Time Inference:** Instantly classify individual text inputs as positive or negative.
- **Batch Processing:** Upload a CSV file containing multiple reviews to generate sentiment predictions, confidence scores, and aggregate analytics.
- **Data Visualization:** Built-in charts (pie charts, histograms) to visualize sentiment distributions and confidence scores.
- **Custom ML Pipeline:** Includes robust text preprocessing (stemming, stopword removal), TF-IDF vectorization, and Logistic Regression classification.
- **Model Explainability:** Extract and view the top linguistic features (words) driving positive and negative sentiment predictions.

## 📁 Project Structure

```text
sentiment-dashboard/
│
├── app.py                  # Main Streamlit dashboard application
├── train.py                # ML pipeline training script (TF-IDF + Logistic Regression)
├── explore.py              # Exploratory Data Analysis (EDA) on the review dataset
├── learn.py                # Model interpretability script (top feature extraction)
├── requirements.txt        # Python package dependencies
├── data/                   # Directory containing datasets (e.g., reviews.csv)
│   └── class_distribution.png # EDA output visualization
└── model/                  # Directory for saving/loading serialized models
    ├── sentiment_pipeline.pkl # Trained Scikit-Learn pipeline
    └── confusion_matrix.png   # Evaluation visualization
```

## 🛠️ Installation

1. **Clone the repository** (or navigate to the project directory):
   ```bash
   cd sentiment-dashboard
   ```

2. **Create a virtual environment* (recommended):
   ```bash
   python -m venv venv
   # Activate the virtual environment:
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install the dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download necessary NLTK corpora**:
   The `train.py` script requires NLTK stopwords. It automatically downloads them, but you can manually ensure they are present by running:
   ```python
   import nltk
   nltk.download('stopwords')
   ```

## 💻 Usage

### 1. Running the Dashboard
To launch the Streamlit web application, run:
```bash
streamlit run app.py
```
This will open the dashboard in your default web browser (typically at `http://localhost:8501`).

### 2. Training the Model
If you want to retrain the sentiment analysis model with new data:
1. Ensure your dataset (`reviews.csv`) is placed inside the `data/` directory. It must contain a `review` column and a `sentiment` column.
2. Run the training script:
```bash
python train.py
```
This script handles text preprocessing, vectorization, model training, evaluation, and saves the final artifact (`sentiment_pipeline.pkl`) into the `model/` directory.

### 3. Exploratory Data Analysis
To analyze your dataset (check for balance, length, and word counts):
```bash
python explore.py
```
This will generate summary statistics and save a `class_distribution.png` visualization in the `data/` folder.

### 4. Model Interpretability
To understand what words the model associates most strongly with positive or negative sentiment, run:
```bash
python learn.py
```

## 📊 Data Requirements for Batch Analysis
For the **Batch CSV analysis** tab in the dashboard, ensure your uploaded CSV file contains a column explicitly named `text`. The app will process all entries in this column and output a downloadable CSV containing the original text, predicted sentiment, and confidence scores.

## ⚙️ Technology Stack
- **Frontend/UI:** [Streamlit](https://streamlit.io/)
- **Machine Learning:** [scikit-learn](https://scikit-learn.org/)
- **NLP Processing:** [NLTK](https://www.nltk.org/), Regular Expressions (`re`)
- **Data Manipulation:** [Pandas](https://pandas.pydata.org/)
- **Data Visualization:** [Matplotlib](https://matplotlib.org/), [Seaborn](https://seaborn.pydata.org/)
