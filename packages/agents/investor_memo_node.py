import os

from openai import OpenAI

from packages.agents.state import DeckAnalysisState
from packages.schemas.analysis import InvestorMemo, RiskAnalysis
from packages.schemas.deck import DeckAnalyzeResponse

SYSTEM_PROMPT = """
You are a senior venture capital analyst writing a short internal investment memo.

You will receive a structured company analysis and risk assessment.
Write a concise memo that a partner could read in 60 seconds.

- summary: 2-3 sentences capturing what the company does and why it matters.
- strengths: 3-5 bullet points — the most compelling reasons to invest.
- concerns: 3-5 bullet points — the most important risks or gaps.
- recommendation: one of "Strong Pass", "Pass", "Watch", "Soft Yes", "Strong Yes"
  followed by one sentence of reasoning.
""".strip()


def _build_message(company: DeckAnalyzeResponse, risks: RiskAnalysis) -> str:
    return f"""
COMPANY ANALYSIS:
Company: {company.company_name.value}
Industry: {company.industry.value}
Stage: {company.stage.value}
Problem: {company.problem.value}
Solution: {company.solution.value}
Business Model: {company.business_model.value}
Traction: {company.traction.value}
Funding Ask: {company.funding_ask.value}

RISK ASSESSMENT:
Market Risk: {risks.market_risk.value}
Product Risk: {risks.product_risk.value}
Business Model Risk: {risks.business_model_risk.value}
Traction Risk: {risks.traction_risk.value}
Funding Risk: {risks.funding_risk.value}
""".strip()


def investor_memo_node(state: DeckAnalysisState) -> dict:
    """
    Node 4 in the graph.
    Reads: state["company_analysis"], state["risk_analysis"]
    Writes: state["investor_memo"]

    This is the first node that uses outputs from two previous nodes.
    It demonstrates why graph state matters — both prior results are
    available without passing them explicitly.
    """
    company = state["company_analysis"]
    risks = state["risk_analysis"]
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_message(company, risks)},
        ],
        response_format=InvestorMemo,
    )

    return {"investor_memo": response.choices[0].message.parsed}
