# Intelligent Document Processor (Docling version)

Same API as before. Only text extraction changed: Docling now reads PDF, DOCX and images
(including OCR and tables), replacing pypdf + pypdfium2 + Tesseract + image preprocessing.

## Run
    python -m venv .venv && .venv\Scripts\activate      # Windows  (Linux/Mac: source .venv/bin/activate)
    pip install -r requirements.txt
    copy .env.example .env                               # then put your Groq key in .env
    uvicorn intelligent_document_processor.main:app --reload

The first PDF or image upload downloads Docling's models (a few hundred MB) from Hugging Face,
so it is slow once. After that the models run locally.
