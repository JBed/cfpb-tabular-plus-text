"""Drop-in Gemini Batch API blueprint matching the live CFPB extraction schema.

Mirrors the exact 10-field ComplaintSignals Pydantic schema used in
run_gemini_experiment.py with gemini-3.1-flash-lite (thinkingBudget=0).
"""

from __future__ import annotations

import json
from typing import Literal

from google import genai
from pydantic import BaseModel, Field

MODEL = "gemini-3.1-flash-lite"

PROMPT_TEMPLATE = """\
Extract structured consumer-complaint attributes strictly from the redacted narrative below.
Base every field solely on what the customer actually writes in the text.

Narrative:
{narrative}
"""


class ComplaintSignals(BaseModel):
    disputes_specific_fee_or_interest: bool = Field(
        description="True if the consumer disputes a specific late fee, overdraft fee, NSF fee, annual fee, or interest charge."
    )
    cites_specific_dollar_loss: bool = Field(
        description="True ONLY if the consumer cites a specific disputed dollar fee, overcharge, or financial loss amount (NOT merely a credit limit or total card balance)."
    )
    requests_refund_or_waiver: bool = Field(
        description="True if the consumer explicitly asks for a refund, fee waiver, reimbursement, or account credit."
    )
    alleges_institution_error: bool = Field(
        description="True if the consumer alleges a concrete bank processing mistake, misapplied payment, broken promise, or duplicate charge."
    )
    alleges_unauthorized_or_fraud: bool = Field(
        description="True if the consumer alleges unauthorized transactions, identity theft, scam, or fraud."
    )
    describes_prior_failed_contact: bool = Field(
        description="True if the consumer describes contacting customer service previously without resolving the issue."
    )
    cites_supporting_evidence: bool = Field(
        description="True if the consumer references receipts, statements, confirmation numbers, letters, emails, or attached documentation."
    )
    mentions_legal_or_regulatory_action: bool = Field(
        description="True if the consumer mentions an attorney, lawsuit, legal action, CFPB, OCC, FTC, or state attorney general."
    )
    admits_own_mistake_or_policy_terms: bool = Field(
        description="True if the consumer acknowledges missing a payment/deadline or previously agreeing to the disputed fee or contract terms."
    )
    escalation_severity: Literal[1, 2, 3, 4, 5] = Field(
        description="1 = calm routine billing question, 3 = repeated failed customer service escalation, 5 = severe ongoing financial harm or legal threat."
    )


def build_batch_line(complaint_id: int, narrative: str) -> str:
    request_obj = {
        "key": str(complaint_id),
        "request": {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": PROMPT_TEMPLATE.format(narrative=narrative)}],
                }
            ],
            "generationConfig": {
                "temperature": 0,
                "thinkingConfig": {"thinkingBudget": 0},
                "responseMimeType": "application/json",
                "responseSchema": ComplaintSignals.model_json_schema(),
            },
        },
    }
    return json.dumps(request_obj)


def submit_batch(jsonl_path: str) -> str:
    client = genai.Client()  # reads GEMINI_API_KEY from env
    uploaded = client.files.upload(file=jsonl_path)
    job = client.batches.create(
        model=MODEL,
        src=uploaded.name,
        config={"display_name": "cfpb_structured_feature_extraction"},
    )
    return job.name
