"""
extractor.py
------------
Extracts text from PDF, DOCX, and TXT resume files.
"""

import os

def extract_text(filepath):
    ext = os.path.splitext(filepath)[1].lower()
    if ext == '.pdf':
        return _pdf(filepath)
    elif ext == '.docx':
        return _docx(filepath)
    elif ext == '.txt':
        return _txt(filepath)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

def _pdf(filepath):
    import pdfplumber
    text = ""
    with pdfplumber.open(filepath) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
    return text.strip()

def _docx(filepath):
    from docx import Document
    doc = Document(filepath)
    return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])

def _txt(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read().strip()
