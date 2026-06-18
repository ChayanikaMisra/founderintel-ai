import os

from openai import OpenAI

from packages.agents.state import DeckAnalysisState
from packages.rag.rag_pipeline import DeckRAGContext
from packages.schemas.deck import DeckAnalyzeResponse

SYSTEM_PROMPT = """
You are an expert startup analyst reviewing a pitch deck.

You will receive retrieved context sections — text pulled from the most relevant
parts of the deck for each category. Use ONLY this retrieved context.
Do not use prior knowledge or make assumptions beyond what is written.

For each field:
- "value": a concise answer in 1-2 sentences.
- "evidence": the exact quote or close paraphrase from the context that supports it.
- If the information is not present, set value to "Not mentioned" and evidence to "".
""".strip()


def _build_message(context: DeckRAGContext) -> str:
    return f"""
COMPANY OVERVIEW CONTEXT:
{context.company_overview}

PROBLEM CONTEXT:
{context.problem}

SOLUTION CONTEXT:
{context.solution}

BUSINESS MODEL CONTEXT:
{context.business_model}

TRACTION CONTEXT:
{context.traction}

FUNDING CONTEXT:
{context.funding}
""".strip()


def company_analysis_node(state: DeckAnalysisState) -> dict:
    """
    Node 2 in the graph.
    Reads: state["rag_context"]
    Writes: state["company_analysis"]

    Uses the retrieved context to extract core company facts via structured output.
    This replaces the single LLM call that the old service made.
    """
    context = state["rag_context"]
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_message(context)},
        ],
        response_format=DeckAnalyzeResponse,
    )

    return {"company_analysis": response.choices[0].message.parsed}
