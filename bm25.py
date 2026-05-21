"""
bm25.py
-------
BM25 Ranking Algorithm (Best Match 25).
Improved TF-IDF with document length normalization.
Parameters: k1=1.5, b=0.75
"""

import math
from preprocessor import preprocess


class BM25:
    def __init__(self, index, k1=1.5, b=0.75):
        self.index  = index
        self.k1     = k1
        self.b      = b
        self.avg_dl = index.get_average_doc_length()

    def idf(self, term):
        df = len(self.index.index.get(term, {}))
        N  = self.index.num_docs
        if df == 0:
            return 0
        return math.log((N - df + 0.5) / (df + 0.5) + 1)

    def score(self, query_tokens, doc_id):
        score  = 0.0
        dl     = self.index.doc_lengths.get(doc_id, 0)
        for term in query_tokens:
            tf = self.index.index.get(term, {}).get(doc_id, 0)
            if tf == 0:
                continue
            idf = self.idf(term)
            num = tf * (self.k1 + 1)
            den = tf + self.k1 * (1 - self.b + self.b * (dl / self.avg_dl))
            score += idf * (num / den)
        return score

    def search(self, query, top_n=10):
        tokens = preprocess(query)
        if not tokens:
            return []
        candidates = set()
        for t in tokens:
            candidates.update(self.index.index.get(t, {}).keys())
        scores = [(doc_id, self.score(tokens, doc_id)) for doc_id in candidates]
        scores = [(d, s) for d, s in scores if s > 0]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_n]
