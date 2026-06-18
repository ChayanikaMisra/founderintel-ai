# PDF Upload Flow

## What happens when you upload a PDF

```
User uploads PDF
  │
  │  POST /api/decks/upload-analyze
  │  Content-Type: multipart/form-data
  │  Body: file=@pitch_deck.pdf
  │
  ▼
FastAPI — apps/api/main.py (upload_and_analyze_deck)
  │
  ├─ Check file.content_type == "application/pdf"
  │    → Not PDF? Return 400 immediately (no bytes read yet)
  │
  ├─ await file.read()  →  raw bytes in memory
  │
  ▼
packages/utils/pdf_extractor.py (extract_text_from_pdf)
  │
  ├─ pdfplumber opens the bytes as a PDF
  ├─ Loops over each page, calls page.extract_text()
  ├─ Joins all pages into one string
  │
  ├─ No text extracted?  →  raise ValueError  →  route returns 422
  ├─ File not a valid PDF?  →  raise RuntimeError  →  route returns 500
  │
  ▼  (returns combined text string)
  │
packages/services/deck_analysis_service.py (analyze_deck)
  │
  ├─ Builds prompt with extracted text
  ├─ Calls OpenAI with response_format=DeckAnalyzeResponse
  │
  ├─ OPENAI_API_KEY missing?  →  raise ValueError  →  route returns 500
  ├─ OpenAI API error?  →  raise OpenAIError  →  route returns 502
  │
  ▼  (returns DeckAnalyzeResponse Pydantic object)
  │
FastAPI serializes to JSON and returns 200
```

## Error reference

| Condition | Status | Who raises it |
|-----------|--------|---------------|
| File is not a PDF | 400 | Route handler |
| PDF has no extractable text (scanned image) | 422 | pdf_extractor → route |
| PDF file is corrupt / unreadable | 500 | pdf_extractor → route |
| OPENAI_API_KEY not set | 500 | deck_analysis_service → route |
| OpenAI API failure | 502 | deck_analysis_service → route |

## Current limitations

- **No OCR support.** Scanned PDFs (images of text) return a 422 error. OCR integration (e.g. Tesseract or an AI vision API) is a future step.
- **Entire PDF loaded into memory.** For very large files this could be a problem. File size validation and streaming will be added later.
- **No file size limit.** A future step will add a max upload size guard.
- **Content-type header trust.** We validate `Content-Type: application/pdf` from the HTTP header. A malicious client could lie about this — deeper MIME sniffing is a future hardening step.
