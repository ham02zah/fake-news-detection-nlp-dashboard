import os
import json

import joblib
import streamlit as st

from src.config import MODEL_PATH
from src.text_processing import clean_text, count_words


METRICS_PATH = "reports/metrics.json"

PAGES = [
    "News Prediction",
    "Model Insights",
    "Visualization Gallery",
]


st.set_page_config(
    page_title="Fake News AI Dashboard",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="collapsed",
)


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at top left, rgba(248, 113, 113, 0.30), transparent 30%),
        radial-gradient(circle at top right, rgba(59, 130, 246, 0.35), transparent 30%),
        radial-gradient(circle at bottom left, rgba(168, 85, 247, 0.28), transparent 30%),
        linear-gradient(135deg, #020617 0%, #111827 45%, #0f172a 100%);
    color: white;
}

header[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stDecoration"] {
    display: none;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

label,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
.stTextArea label,
.stTextInput label,
.stRadio label {
    color: #ffffff !important;
    font-weight: 700 !important;
}

textarea,
.stTextInput input {
    background-color: #ffffff !important;
    color: #000000 !important;
    border-radius: 14px !important;
}

.main-title {
    font-size: 3.1rem;
    line-height: 1.05;
    font-weight: 800;
    margin-bottom: 0.6rem;
    background: linear-gradient(90deg, #f87171, #60a5fa, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.main-subtitle {
    font-size: 1.05rem;
    color: #dbeafe;
    max-width: 950px;
    margin-bottom: 1.5rem;
}

.glass-card {
    padding: 1.5rem;
    border-radius: 24px;
    background: rgba(255, 255, 255, 0.075);
    border: 1px solid rgba(255, 255, 255, 0.14);
    box-shadow: 0 20px 45px rgba(0, 0, 0, 0.25);
    backdrop-filter: blur(16px);
    margin-bottom: 1.2rem;
}

.section-title {
    font-size: 1.55rem;
    font-weight: 800;
    margin-bottom: 0.5rem;
    color: #ffffff;
}

.section-caption {
    color: #cbd5e1;
    font-size: 0.95rem;
}

.nav-title {
    font-size: 1.7rem;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 0.3rem;
}

.nav-subtitle {
    color: #cbd5e1;
    font-size: 0.95rem;
    font-weight: 600;
    margin-bottom: 1rem;
}

.nav-section {
    color: #ffffff;
    font-size: 1.05rem;
    font-weight: 800;
    margin-top: 1rem;
    margin-bottom: 0.6rem;
}

.feature-box {
    margin-top: 1rem;
    padding: 1rem;
    border-radius: 18px;
    color: #cbd5e1;
    font-size: 0.95rem;
    line-height: 1.9;
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.12);
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 28px !important;
    background:
        linear-gradient(180deg, rgba(15, 23, 42, 0.94), rgba(30, 41, 59, 0.90)),
        rgba(255, 255, 255, 0.08) !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    box-shadow: 0 22px 50px rgba(0, 0, 0, 0.32) !important;
}

div[role="radiogroup"] label {
    background: rgba(255, 255, 255, 0.08) !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    border-radius: 18px !important;
    padding: 0.9rem 1rem !important;
    margin-bottom: 0.75rem !important;
    width: 100% !important;
}

div[role="radiogroup"] label:hover {
    background: linear-gradient(90deg, #ef4444, #2563eb, #7c3aed) !important;
}

div[role="radiogroup"] p {
    color: #ffffff !important;
    font-weight: 800 !important;
}

.result-fake {
    padding: 1.6rem;
    border-radius: 24px;
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.28), rgba(244, 63, 94, 0.14));
    border: 1px solid rgba(248, 113, 113, 0.45);
}

.result-real {
    padding: 1.6rem;
    border-radius: 24px;
    background: linear-gradient(135deg, rgba(34, 197, 94, 0.25), rgba(14, 165, 233, 0.12));
    border: 1px solid rgba(74, 222, 128, 0.45);
}

.result-title {
    font-size: 1.7rem;
    font-weight: 800;
    margin-bottom: 0.4rem;
}

.result-text {
    font-size: 1rem;
    color: #e5e7eb;
}

.metric-card {
    padding: 1.2rem;
    border-radius: 20px;
    background:
        linear-gradient(135deg, rgba(239, 68, 68, 0.16), rgba(59, 130, 246, 0.14)),
        rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.14);
    text-align: center;
}

.metric-value {
    font-size: 1.8rem;
    font-weight: 800;
    color: #93c5fd;
}

.metric-label {
    font-size: 0.85rem;
    color: #cbd5e1;
}

div.stButton > button:first-child {
    width: 100%;
    border-radius: 18px;
    height: 3.1rem;
    border: none;
    font-size: 0.95rem;
    font-weight: 800;
    color: white;
    background: linear-gradient(90deg, #ef4444, #2563eb, #7c3aed);
}

div.stButton > button:first-child:hover {
    transform: translateY(-1px);
    box-shadow: 0 18px 45px rgba(124, 58, 237, 0.45);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 999px;
    padding: 10px 18px;
    background: rgba(255, 255, 255, 0.08);
    color: white;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #ef4444, #2563eb);
}
</style>
"""


st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


if "menu_open" not in st.session_state:
    st.session_state.menu_open = True

if "page" not in st.session_state:
    st.session_state.page = "News Prediction"


def toggle_menu():
    st.session_state.menu_open = not st.session_state.menu_open


@st.cache_resource
def load_model():
    """Load trained fake news detection model."""
    if not os.path.exists(MODEL_PATH):
        return None

    return joblib.load(MODEL_PATH)


def load_metrics():
    """Load model evaluation metrics."""
    if not os.path.exists(METRICS_PATH):
        return None

    with open(METRICS_PATH, "r") as file:
        return json.load(file)


def display_metric_card(label, value):
    """Render custom metric card."""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{value}</div>
            <div class="metric-label">{label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_confidence_level(probability):
    """Convert prediction probability into readable confidence level."""
    if probability >= 0.85:
        return "High Confidence"
    if probability >= 0.65:
        return "Medium Confidence"
    return "Low Confidence"


model = load_model()
metrics = load_metrics()


top_col1, top_col2 = st.columns([0.16, 0.84])

with top_col1:
    button_label = "☰ Open Menu" if not st.session_state.menu_open else "✕ Close Menu"
    st.button(button_label, on_click=toggle_menu)

with top_col2:
    st.markdown(
        """
        <div class="main-title">Fake News Detection AI Dashboard</div>
        <div class="main-subtitle">
            A modern NLP dashboard that classifies news articles as fake or real,
            compares machine learning models, and visualizes text-based insights.
        </div>
        """,
        unsafe_allow_html=True,
    )


if model is None:
    st.error(
        "Model not found. Train the model first by running: "
        "`python3.11 -m src.train_model`"
    )
    st.stop()


if st.session_state.menu_open:
    menu_col, content_col = st.columns([0.25, 0.75], gap="large")
else:
    content_col = st.container()


if st.session_state.menu_open:
    with menu_col:
        with st.container(border=True):
            st.markdown(
                """
                <div class="nav-title">📰 News AI</div>
                <div class="nav-subtitle">Dashboard</div>
                <div class="nav-section">Navigation</div>
                """,
                unsafe_allow_html=True,
            )

            selected_page = st.radio(
                label="Select dashboard section",
                options=PAGES,
                index=PAGES.index(st.session_state.page),
                label_visibility="collapsed",
            )

            st.session_state.page = selected_page

            st.markdown(
                """
                <div class="nav-section">Project Features</div>
                <div class="feature-box">
                    • NLP text preprocessing<br>
                    • TF-IDF vectorization<br>
                    • Multi-model comparison<br>
                    • ROC-AUC evaluation<br>
                    • Fake/real word analysis<br>
                    • Gradient dashboard UI
                </div>
                """,
                unsafe_allow_html=True,
            )


with content_col:
    page = st.session_state.page

    if page == "News Prediction":
        left_col, right_col = st.columns([1.1, 0.9])

        with left_col:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="section-title">News Article Input</div>
                    <div class="section-caption">
                        Paste a news headline and article text below to detect whether it is likely fake or real.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            article_title = st.text_input(
                "Article Title",
                placeholder="Enter article headline here",
            )

            article_text = st.text_area(
                "Article Text",
                height=320,
                placeholder="Paste full news article text here...",
            )

            predict_button = st.button("Analyze News Article")

        with right_col:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="section-title">Prediction Output</div>
                    <div class="section-caption">
                        Fake/real classification, confidence score, and article statistics.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if predict_button:
                combined_text = f"{article_title} {article_text}".strip()

                if not combined_text:
                    st.warning("Please enter article title or article text.")
                else:
                    cleaned_text = clean_text(combined_text)
                    word_count = count_words(cleaned_text)

                    prediction = model.predict([cleaned_text])[0]
                    probability = model.predict_proba([cleaned_text])[0]

                    fake_probability = probability[0]
                    real_probability = probability[1]

                    if prediction == 0:
                        confidence = get_confidence_level(fake_probability)

                        st.markdown(
                            f"""
                            <div class="result-fake">
                                <div class="result-title">🚨 Likely Fake News</div>
                                <div class="result-text">Fake Probability: {fake_probability:.2%}</div>
                                <div class="result-text">Confidence Level: {confidence}</div>
                                <div class="result-text">This article shows patterns commonly found in fake news articles.</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        confidence = get_confidence_level(real_probability)

                        st.markdown(
                            f"""
                            <div class="result-real">
                                <div class="result-title">✅ Likely Real News</div>
                                <div class="result-text">Real Probability: {real_probability:.2%}</div>
                                <div class="result-text">Confidence Level: {confidence}</div>
                                <div class="result-text">This article shows patterns commonly found in real news articles.</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    st.write("")
                    st.progress(float(real_probability))

                    score_col1, score_col2 = st.columns(2)

                    with score_col1:
                        display_metric_card("Fake Score", f"{fake_probability:.1%}")

                    with score_col2:
                        display_metric_card("Real Score", f"{real_probability:.1%}")

                    st.write("")
                    display_metric_card("Article Word Count", str(word_count))

            else:
                st.info("Paste article text and click the analysis button.")

    elif page == "Model Insights":
        st.markdown(
            """
            <div class="glass-card">
                <div class="section-title">Model Performance Summary</div>
                <div class="section-caption">
                    Key metrics generated during fake news model evaluation.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if metrics:
            st.write(f"### Best Model: `{metrics['best_model']}`")

            col1, col2, col3, col4, col5 = st.columns(5)

            with col1:
                display_metric_card("Accuracy", f"{metrics['accuracy']:.3f}")
            with col2:
                display_metric_card("Precision", f"{metrics['precision']:.3f}")
            with col3:
                display_metric_card("Recall", f"{metrics['recall']:.3f}")
            with col4:
                display_metric_card("F1 Score", f"{metrics['f1_score']:.3f}")
            with col5:
                display_metric_card("ROC-AUC", f"{metrics['roc_auc']:.3f}")
        else:
            st.warning("Metrics not found. Run training first.")

        insight_graphs = {
            "Model Comparison": "visualizations/model_comparison.png",
            "Confusion Matrix": "visualizations/confusion_matrix.png",
            "ROC Curve": "visualizations/roc_curve.png",
            "Precision-Recall Curve": "visualizations/precision_recall_curve.png",
        }

        for title, path in insight_graphs.items():
            if os.path.exists(path):
                st.markdown(f"### {title}")
                st.image(path, use_container_width=True)

    elif page == "Visualization Gallery":
        st.markdown(
            """
            <div class="glass-card">
                <div class="section-title">Visualization Gallery</div>
                <div class="section-caption">
                    Explore dataset insights, text patterns, and model evaluation visualizations.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        graph_paths = {
            "Class Distribution": "visualizations/class_distribution.png",
            "Article Length Distribution": "visualizations/article_length_distribution.png",
            "Top Fake News Words": "visualizations/top_fake_words.png",
            "Top Real News Words": "visualizations/top_real_words.png",
            "Confusion Matrix": "visualizations/confusion_matrix.png",
            "ROC Curve": "visualizations/roc_curve.png",
            "Precision-Recall Curve": "visualizations/precision_recall_curve.png",
            "Model Comparison": "visualizations/model_comparison.png",
        }

        tabs = st.tabs(list(graph_paths.keys()))

        for tab, (title, path) in zip(tabs, graph_paths.items()):
            with tab:
                if os.path.exists(path):
                    st.image(path, use_container_width=True)
                else:
                    st.warning(f"{title} graph not found. Run training to generate it.")