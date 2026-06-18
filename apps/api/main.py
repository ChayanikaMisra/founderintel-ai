import openai
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile

from packages.schemas.deck import DeckAnalyzeRequest, DeckAnalyzeResponse
from packages.services import deck_analysis_service
from packages.utils import pdf_extractor

# Load variables from a local .env file into os.environ.
# Has no effect if the variables are already set (safe for production environments).
load_dotenv()

app = FastAPI(
    title="FounderIntel API",
    description="AI-powered startup pitch deck analysis platform",
    version="0.3.0",
)


@app.get("/health")
def health_check():
    """Liveness probe — confirms the server is running."""
    return {"status": "ok", "service": "founderintel-api"}


@app.post("/api/decks/analyze", response_model=DeckAnalyzeResponse)
def analyze_deck(request: DeckAnalyzeRequest) -> DeckAnalyzeResponse:
    """
    Accepts raw pitch deck text and returns a structured AI analysis.
    The route handler stays thin — it delegates all LLM logic to the service layer.
    """
    try:
        return deck_analysis_service.analyze_deck(request.deck_text)

    except ValueError as e:
        # The service raises ValueError when OPENAI_API_KEY is missing
        raise HTTPException(status_code=500, detail=str(e))

    except openai.OpenAIError as e:
        raise HTTPException(status_code=502, detail=f"LLM service error: {str(e)}")


@app.post("/api/decks/upload-analyze", response_model=DeckAnalyzeResponse)
async def upload_and_analyze_deck(file: UploadFile = File(...)) -> DeckAnalyzeResponse:
    """
    Accepts a PDF file upload, extracts its text, then runs the same AI analysis
    as POST /api/decks/analyze.

    Why async def?
    Reading an uploaded file uses `await file.read()`, which is an async operation.
    FastAPI requires `async def` whenever you use `await` inside a route handler.
    """
    # 1. Validate file type before reading bytes — fast and cheap check
    if file.content_type != "application/pdf":
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{file.content_type}'. Only PDF files are accepted.",
        )

    # 2. Read the entire file into memory as bytes
    file_bytes = await file.read()

    # 3. Extract text — errors here mean the PDF itself is problematic
    try:
        deck_text = pdf_extractor.extract_text_from_pdf(file_bytes)
    except ValueError as e:
        # PDF opened but had no readable text (e.g. scanned image)
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        # File could not be parsed as a PDF at all
        raise HTTPException(status_code=500, detail=str(e))

    # 4. Analyze with LLM — same path as the /analyze endpoint
    try:
        return deck_analysis_service.analyze_deck(deck_text)

    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))

    except openai.OpenAIError as e:
        raise HTTPException(status_code=502, detail=f"LLM service error: {str(e)}")
