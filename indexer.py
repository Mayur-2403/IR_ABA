"""
indexer.py
----------
Builds the Inverted Index — core data structure of any search engine.
Maps each term -> {doc_id: term_frequency}
"""

from collections import defaultdict
from preprocessor import preprocess


class InvertedIndex:
    def __init__(self):
        self.index      = defaultdict(dict)  # term -> {doc_id: tf}
        self.documents  = {}                 # doc_id -> {text, tokens, metadata}
        self.doc_lengths = {}                # doc_id -> token count
        self.num_docs   = 0

    def add_document(self, doc_id, text, metadata=None):
        tokens = preprocess(text)
        if not tokens:
            return
        self.documents[doc_id] = {'text': text, 'tokens': tokens, 'metadata': metadata or {}}
        tf = defaultdict(int)
        for t in tokens:
            tf[t] += 1
        for term, freq in tf.items():
            self.index[term][doc_id] = freq
        self.doc_lengths[doc_id] = len(tokens)
        self.num_docs += 1

    def build_from_dataframe(self, df, text_col, metadata_cols=None):
        print(f"Building index from {len(df)} documents...")
        for i, row in df.iterrows():
            text = str(row[text_col]) if text_col in row else ""
            meta = {c: str(row[c]) for c in (metadata_cols or []) if c in row}
            self.add_document(str(i), text, meta)
        print(f"Done! {self.num_docs} docs indexed, {len(self.index)} unique terms.")

    def get_average_doc_length(self):
        if not self.doc_lengths:
            return 0
        return sum(self.doc_lengths.values()) / len(self.doc_lengths)
