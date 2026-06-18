import os

from openai import OpenAI

from packages.agents.state import DeckAnalysisState
from packages.rag.rag_pipeline import DeckRAGContext
from packages.schemas.analysis import RiskAnalysis

SYSTEM_PROMPT = """
You are a venture capital risk analyst reviewing a startup pitch deck.

You will receive retrieved context sections from the deck.
Analyze each risk dimension below using ONLY the provided context.

For each field:
- "value": a concise risk description in 1-2 sentences (what could go wrong).
- "evidence": the quote or paraphrase from the context that reveals this risk.
- If there is no evidence for a risk, set value to "Unknown" and evidence to "".

Be honest and critical. Investors need to know the real risks.
""".strip()


def _build_message(context: DeckRAGContext) -> str:
    return f"""
MARKET & INDUSTRY CONTEXT:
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


def risk_analysis_node(state: DeckAnalysisState) -> dict:
    """
    Node 3 in the graph.
    Reads: state["rag_context"]
    Writes: state["risk_analysis"]

    A dedicated LLM call focused entirely on risk — separating this from
    company analysis means the LLM can give an honest critical perspective
    without being anchored to the positive framing of the company_analysis prompt.
    """
    context = state["rag_context"]
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_message(context)},
        ],
        response_format=RiskAnalysis,
    )

    return {"risk_analysis": response.choices[0].message.parsed}
