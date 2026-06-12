import joblib

from src.config import MODEL_PATH, LABEL_MAPPING
from src.text_processing import clean_text


def load_model():
    """Load trained fake news detection model."""
    return joblib.load(MODEL_PATH)


def predict_news(text):
    """Predict whether article text is fake or real."""
    model = load_model()

    cleaned_text = clean_text(text)

    prediction = model.predict([cleaned_text])[0]
    probability = model.predict_proba([cleaned_text])[0]

    fake_probability = probability[0]
    real_probability = probability[1]

    return {
        "prediction": LABEL_MAPPING[prediction],
        "fake_probability": fake_probability,
        "real_probability": real_probability,
    }