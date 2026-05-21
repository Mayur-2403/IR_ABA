"""
preprocessor.py
---------------
Text preprocessing for the IR system.
Steps: lowercase -> tokenize -> remove stopwords -> stem
"""

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('punkt',     quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

stemmer    = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    """Tokenize, remove stopwords, and stem text."""
    if not text or not isinstance(text, str):
        return []
    text   = text.lower()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha() and t not in stop_words]
    tokens = [stemmer.stem(t) for t in tokens]
    return tokens
