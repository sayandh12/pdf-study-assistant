import pymupdf
from pathlib import Path

def load_pdfs(pdf_folder):
    pages = []
    pdf_files = Path(pdf_folder).glob("*.pdf")

    for pdf_file in pdf_files:
        print(f"Reading: {pdf_file.name}")
        document = pymupdf.open(pdf_file)
  
        for page_number, page in enumerate(document,start=1):
            text = page.get_text("text").strip()
            
            if text:
                pages.append({
                    "text": text,
                    "filename": pdf_file.name,
                    "page": page_number
                })
        document.close()
    return pages
