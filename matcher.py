"""
matcher.py
----------
TF-IDF + Cosine Similarity for resume-to-job matching.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class ResumeMatcher:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=10000)
        self.job_matrix = None
        self.job_ids    = []
        self.job_texts  = []

    def fit(self, job_docs):
        """job_docs: list of (doc_id, text) tuples"""
        self.job_ids   = [d[0] for d in job_docs]
        self.job_texts = [d[1] for d in job_docs]
        print(f"Building TF-IDF matrix for {len(self.job_texts)} jobs...")
        self.job_matrix = self.vectorizer.fit_transform(self.job_texts)
        print("TF-IDF matrix ready!")

    def match_resume(self, resume_text, top_n=10):
        if self.job_matrix is None:
            return []
        vec         = self.vectorizer.transform([resume_text])
        sims        = cosine_similarity(vec, self.job_matrix)[0]
        top_indices = np.argsort(sims)[::-1][:top_n]
        return [(self.job_ids[i], float(sims[i])) for i in top_indices if sims[i] > 0]
