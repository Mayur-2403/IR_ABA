# JobIR — Job Search & Resume Matching System

## Setup & Run

### Step 1 — Install dependencies
```
pip install flask flask-cors pandas nltk scikit-learn pdfplumber python-docx numpy
```

### Step 2 — Folder structure
```
job_ir_flask/
├── app.py
├── preprocessor.py
├── indexer.py
├── bm25.py
├── matcher.py
├── extractor.py
├── requirements.txt
├── dataset/
│   └── jobs.csv        ← your dataset here
├── resumes/            ← uploaded resumes stored here
└── templates/
    └── index.html      ← frontend UI
```

### Step 3 — Run
```
python app.py
```

### Step 4 — Open browser
```
http://localhost:5000
```

---

## IR Concepts Used
| Concept | File |
|---|---|
| Inverted Index | indexer.py |
| BM25 Ranking | bm25.py |
| TF-IDF | matcher.py |
| Cosine Similarity | matcher.py |
| Text Preprocessing | preprocessor.py |
| Text Extraction (PDF/DOCX/TXT) | extractor.py |
