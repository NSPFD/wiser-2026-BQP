import sys
sys.stdout.reconfigure(encoding='utf-8')
from PyPDF2 import PdfReader

reader = PdfReader(r'BQP - WISER Quantum Challenge [SHARED] (1).pdf')
for i, page in enumerate(reader.pages[5:]):
    print(f"\n=== PAGE {i+6} ===\n")
    text = page.extract_text()
    lines = text.split('\n')
    cleaned = []
    for line in lines:
        stripped = line.strip()
        if stripped:
            cleaned.append(stripped)
    print(' '.join(cleaned))
