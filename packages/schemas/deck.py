from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    # Imported only for type-checking; avoids the circular import at runtime
    # because evaluation_schemas does not import from this module.
    from packages.evals.evaluation_schemas import AnalysisEvaluationReport


class DeckAnalyzeRequest(BaseModel):
    """What the client sends: raw text extracted from a pitch deck."""
    # min_length=1 rejects empty strings before we ever call the LLM
    deck_text: str = Field(min_length=1, description="Raw text content from the pitch deck")


class AnalysisField(BaseModel):
    """
    A single analyzed field: the extracted value plus the deck text that supports it.
    Having evidence alongside the value lets readers verify the AI's answer
    against the original source — crucial for a tool investors will trust.
    """
    value: str
    evidence: str  # Direct quote or paraphrase from the retrieved chunk


class DeckAnalyzeResponse(BaseModel):
    """
    Evidence-backed breakdown of a pitch deck.
    Each field has value (what the AI found) and evidence (where it found it).

    This model is passed directly to OpenAI's structured output API,
    which guarantees the LLM response matches this exact shape — including
    the nested AnalysisField objects.

    The `evaluation` field is NEVER populated by the LLM — it is always
    set by evaluation_node after the LLM analysis is complete.
    """
    company_name: AnalysisField
    industry: AnalysisField
    stage: AnalysisField
    problem: AnalysisField
    solution: AnalysisField
    business_model: AnalysisField
    traction: AnalysisField
    funding_ask: AnalysisField
    evaluation: Optional[AnalysisEvaluationReport] = None
