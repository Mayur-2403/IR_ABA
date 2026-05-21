"""
app.py
Flask backend for JobIR — Job Search & Resume Matching System.
Run: python app.py
Then open: http://localhost:5000
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pandas as pd
import os

from preprocessor import preprocess
from indexer      import InvertedIndex
from bm25         import BM25
from matcher      import ResumeMatcher
from extractor    import extract_text

# ── Config ──────────────────────────────────────────
DATASET_PATH  = "dataset/jobs.csv"
RESUMES_DIR   = "resumes"
TITLE_COL     = "Job Title"
COMPANY_COL   = "Company"
DESC_COL      = "Job Description"
SKILLS_COL    = "Skills"
LOCATION_COL  = "Location"

# ── Flask setup ──────────────────────────────────────
app = Flask(__name__)
CORS(app)
os.makedirs(RESUMES_DIR, exist_ok=True)

# ── Load & index data ────────────────────────────────
print("Loading dataset...")
df = pd.read_csv(DATASET_PATH)
df.columns = df.columns.str.strip()
df = df.fillna("")
print(f"Loaded {len(df)} jobs.")

# ✅ COMBINE TEXT FOR BETTER SEARCH
df["combined"] = (
    df[TITLE_COL] + " " +
    df[DESC_COL] + " " +
    df[SKILLS_COL]
)

# ── Build job inverted index ─────────────────────────
job_index = InvertedIndex()
job_index.build_from_dataframe(
    df,
    text_col="combined",   # ✅ FIXED
    metadata_cols=[TITLE_COL, COMPANY_COL, SKILLS_COL, LOCATION_COL]
)
job_bm25 = BM25(job_index)

# ── Build TF-IDF matcher ─────────────────────────────
matcher   = ResumeMatcher()
job_docs  = [(str(i), str(row["combined"])) for i, row in df.iterrows()]  # ✅ FIXED
matcher.fit(job_docs)

# ── Resume storage ───────────────────────────────────
resume_index = InvertedIndex()
resume_bm25  = None
uploaded_resumes = {}  # filename -> text

def load_existing_resumes():
    global resume_bm25
    for fname in os.listdir(RESUMES_DIR):
        fpath = os.path.join(RESUMES_DIR, fname)
        try:
            text = extract_text(fpath)
            uploaded_resumes[fname] = text
            resume_index.add_document(fname, text, {'filename': fname})
        except:
            pass
    if uploaded_resumes:
        resume_bm25 = BM25(resume_index)

load_existing_resumes()
print("System ready!")

# ── Helper ───────────────────────────────────────────
def format_job(doc_id, score, max_score, mode="bm25"):
    row  = df.iloc[int(doc_id)]
    pct  = round((score / max_score) * 100) if mode == "bm25" else round(score * 100, 1)
    pct  = min(pct, 100)
    return {
        "id":          doc_id,
        "title":       str(row.get(TITLE_COL,    "N/A")),
        "company":     str(row.get(COMPANY_COL,  "N/A")),
        "location":    str(row.get(LOCATION_COL, "N/A")),
        "skills":      str(row.get(SKILLS_COL,   "N/A")),
        "description": str(row.get(DESC_COL,     ""))[:200] + "...",
        "score":       pct
    }

# ── Routes ───────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/search")
def search():
    query = request.args.get("query", "").strip()
    if not query:
        return jsonify({"results": [], "message": "Empty query"})

    results = job_bm25.search(query, top_n=10)
    if not results:
        return jsonify({"results": [], "message": f"No results for '{query}'"})

    max_score = results[0][1]
    jobs = [format_job(doc_id, score, max_score, "bm25") for doc_id, score in results]
    return jsonify({"results": jobs, "query": query, "count": len(jobs)})

@app.route("/match-resume", methods=["POST"])
def match_resume():
    data        = request.get_json()
    resume_text = data.get("text", "").strip()

    if not resume_text:
        return jsonify({"results": [], "message": "No resume text provided"})

    results = matcher.match_resume(resume_text, top_n=10)
    if not results:
        return jsonify({"results": [], "message": "No matches found"})

    jobs = [format_job(doc_id, score, 1.0, "cosine") for doc_id, score in results]
    return jsonify({"results": jobs, "count": len(jobs)})

@app.route("/upload-resume", methods=["POST"])
def upload_resume():
    global resume_bm25

    if "file" not in request.files:
        return jsonify({"success": False, "message": "No file uploaded"})

    f     = request.files["file"]
    fname = f.filename

    if not fname:
        return jsonify({"success": False, "message": "Empty filename"})

    allowed = {'.pdf', '.docx', '.txt'}
    ext     = os.path.splitext(fname)[1].lower()
    if ext not in allowed:
        return jsonify({"success": False, "message": f"Unsupported format: {ext}"})

    dest = os.path.join(RESUMES_DIR, fname)
    f.save(dest)

    try:
        text = extract_text(dest)
        uploaded_resumes[fname] = text
        resume_index.add_document(fname, text, {'filename': fname})
        resume_bm25 = BM25(resume_index)
        return jsonify({"success": True, "message": f"'{fname}' uploaded!", "filename": fname})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)})

@app.route("/search-resumes")
def search_resumes():
    query = request.args.get("query", "").strip()

    if not uploaded_resumes:
        return jsonify({"results": [], "message": "No resumes uploaded yet"})

    if not query:
        results = [{"filename": fname, "preview": text[:200] + "...", "score": 100}
                   for fname, text in uploaded_resumes.items()]
        return jsonify({"results": results, "count": len(results)})

    if not resume_bm25:
        return jsonify({"results": [], "message": "No resumes indexed yet"})

    raw     = resume_bm25.search(query, top_n=10)
    max_s   = raw[0][1] if raw else 1
    results = [{
        "filename": fname,
        "preview":  uploaded_resumes.get(fname, "")[:200] + "...",
        "score":    min(100, round((score / max_s) * 100))
    } for fname, score in raw]

    return jsonify({"results": results, "query": query, "count": len(results)})

@app.route("/resumes")
def get_resumes():
    results = [{"filename": fname, "preview": text[:200] + "..."}
               for fname, text in uploaded_resumes.items()]
    return jsonify({"results": results, "count": len(results)})

# ── Run ──────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, port=5000)