# Fake News Detection NLP Dashboard

## Project Overview

This project is an intermediate-level Natural Language Processing machine learning dashboard that detects whether a news article is likely fake or real.

The project uses text preprocessing, TF-IDF vectorization, multiple machine learning models, model comparison, evaluation metrics, and a modern multi-gradient Streamlit dashboard.

---

## Dataset

Dataset used:

Fake and Real News Dataset  
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

Download the dataset and place both files here:

```text
data/Fake.csv
data/True.csv
```

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- BeautifulSoup

---

## Machine Learning Workflow

1. Load fake and real news datasets
2. Combine both datasets
3. Create binary labels
4. Clean article text
5. Analyze article length
6. Extract top words from fake and real articles
7. Convert text into TF-IDF features
8. Train multiple ML models
9. Compare models using evaluation metrics
10. Select best model based on ROC-AUC
11. Save trained model
12. Build modern Streamlit dashboard

---

## Models Compared

- Logistic Regression
- Multinomial Naive Bayes
- Linear SVM

---

## Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve

---

## Project Structure

```text
fake-news-detection-nlp-dashboard/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── Fake.csv
│   └── True.csv
│
├── models/
│   └── fake_news_model.joblib
│
├── reports/
│   ├── metrics.json
│   └── model_comparison.csv
│
├── visualizations/
│   ├── class_distribution.png
│   ├── article_length_distribution.png
│   ├── top_fake_words.png
│   ├── top_real_words.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── precision_recall_curve.png
│   └── model_comparison.png
│
└── src/
    ├── __init__.py
    ├── config.py
    ├── text_processing.py
    ├── train_model.py
    └── predict.py
```

---

## How to Run

### 1. Install dependencies

```bash
python3.11 -m pip install -r requirements.txt
```

### 2. Add dataset

Place the dataset files here:

```text
data/Fake.csv
data/True.csv
```

### 3. Train the model

```bash
python3.11 -m src.train_model
```

### 4. Run the app

```bash
python3.11 -m streamlit run app.py
```

---

## Dashboard Features

- Multi-gradient modern UI
- Collapsible navigation menu
- Fake/real news prediction
- Prediction confidence scores
- Article word count
- Model evaluation dashboard
- Visualization gallery
- Top fake-news words
- Top real-news words
- Model comparison chart

---

## Future Improvements

- Add BERT transformer model
- Add article URL scraping
- Add explainability for prediction
- Add batch prediction from CSV
- Deploy app on Streamlit Cloud

---

## Author

Hamzah Jawad