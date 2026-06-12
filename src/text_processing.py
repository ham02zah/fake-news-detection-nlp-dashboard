import re
import html
from bs4 import BeautifulSoup


def clean_text(text):
    """
    Clean news article text for NLP modeling.

    Steps:
    1. Convert text to string.
    2. Decode HTML entities.
    3. Remove HTML tags.
    4. Lowercase text.
    5. Remove URLs.
    6. Remove non-letter characters.
    7. Remove extra spaces.
    """

    text = str(text)

    text = html.unescape(text)

    text = BeautifulSoup(text, "html.parser").get_text(separator=" ")

    text = text.lower()

    text = re.sub(r"http\S+|www\S+", " ", text)

    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


def count_words(text):
    """Count number of words in text."""
    return len(str(text).split())