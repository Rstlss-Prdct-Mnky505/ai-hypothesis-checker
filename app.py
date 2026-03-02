import csv
import json
import os
import uuid
from datetime import datetime, timezone
from typing import Optional

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from openai import APIError, RateLimitError
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

# ---------- Config ----------
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "400"))
MOCK_MODE = os.getenv("MOCK_MODE", "false").lower() == "true"
SAVE_RESULTS = os.getenv("SAVE_RESULTS", "true").lower() == "true"
RESULTS_PATH = os.getenv("RESULTS_PATH", "results.csv")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None


# ---------- Schema ----------
class HypothesisEvaluation(BaseModel):
    falsifiable: bool
    primary_metric_defined: bool
    confounders_considered: bool
    quality_score: int = Field(ge=1, le=10)  # 1..10
    improved_hypothesis: str = Field(min_length=5)
    feedback: str = Field(min_length=5)
    usage_total_tokens: Optional[int] = None


SYSTEM_PROMPT = """
You are a senior experimentation expert.

Evaluate the quality of an A/B test hypothesis.

Return JSON only in this exact format:
{
  "falsifiable": true/false,
  "primary_metric_defined": true/false,
  "confounders_considered": true/false,
  "quality_score": 1-10,
  "improved_hypothesis": "string",
  "feedback": "string"
}

Rules:
- Output MUST be valid JSON (no markdown, no extra keys).
- improved_hypothesis should specify: change + population + primary metric + timeframe (if possible).
- feedback should be concise and actionable.
"""


# ---------- Deterministic overlay ----------
def deterministic_score_overlay(
    hypothesis: str,
    model_score: int,
    falsifiable: bool,
    primary_metric_defined: bool,
    confounders_considered: bool,
) -> tuple[int, str]:
    """
    Explainable scoring overlay:
    - Start from model_score
    - Apply small adjustments based on objective checks
    - Clamp to 1..10
    """
    score = int(model_score)
    reasons = []

    # basic text heuristics
    lower = hypothesis.lower()
    mentions_metric = any(
        kw in lower
        for kw in ["conversion", "cvr", "revenue", "aov", "ctr", "retention", "churn", "bounce", "nps"]
    )
    mentions_segment = any(kw in lower for kw in ["new", "returning", "mobile", "desktop", "uk", "ios", "android"])
    mentions_time = any(kw in lower for kw in ["day", "week", "month", "over", "within", "days", "weeks"])

    # objective flags from model
    if not falsifiable:
        score -= 2
        reasons.append("-2: Not clearly falsifiable (needs measurable outcome).")
    if not primary_metric_defined:
        score -= 2
        reasons.append("-2: Primary metric not defined.")
    if not confounders_considered:
        score -= 1
        reasons.append("-1: Confounders not considered.")

    # heuristic nudges (explainable)
    if mentions_metric:
        score += 1
        reasons.append("+1: Mentions a measurable metric.")
    if mentions_segment:
        score += 1
        reasons.append("+1: Mentions a population/segment.")
    if mentions_time:
        score += 1
        reasons.append("+1: Mentions a timeframe.")

    score = max(1, min(10, score))
    rationale = "\n".join(reasons) if reasons else "No deterministic adjustments applied."
    return score, rationale


# ---------- Persistence ----------
def append_result_row(row: dict) -> None:
    file_exists = os.path.exists(RESULTS_PATH)
    fieldnames = list(row.keys())
    with open(RESULTS_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# ---------- AI call ----------
def evaluate_hypothesis(hypothesis: str) -> dict:
    """
    Returns dict with either:
      - {"ok": True, "data": HypothesisEvaluation, "raw": ..., "usage": {...}, "deterministic": {...}}
      - {"ok": False, "error": "...", "raw": "..."}
    """
    if not hypothesis.strip():
        return {"ok": False, "error": "Empty hypothesis."}

    # Mock mode for demos / offline work
    if MOCK_MODE:
        mock = HypothesisEvaluation(
            falsifiable=True,
            primary_metric_defined=False,
            confounders_considered=False,
            quality_score=5,
            improved_hypothesis=(
                "If we add Klarna as a payment option at checkout, then checkout conversion rate will increase "
                "for eligible users versus control, measured over 14 days."
            ),
            feedback=(
                "Good direction, but define the primary metric explicitly, the eligible population, and the timeframe. "
                "Consider confounders like promotions, seasonality, and payment-method availability by device/region."
            ),
            usage_total_tokens=0,
        )
        return {
            "ok": True,
            "data": mock,
            "raw": mock.model_dump(),
            "usage": {"total_tokens": 0},
        }

    if not OPENAI_API_KEY or not client:
        return {"ok": False, "error": "OPENAI_API_KEY not found. Add it to your .env file."}

    try:
        resp = client.chat.completions.create(
            model=MODEL,
            temperature=0,
            max_tokens=MAX_TOKENS,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": hypothesis},
            ],
        )
    except RateLimitError:
        return {"ok": False, "error": "API quota/rate limit exceeded. Check billing/limits and try again."}
    except APIError as e:
        return {"ok": False, "error": f"OpenAI API error: {e}"}
    except Exception as e:
        return {"ok": False, "error": f"Unexpected error: {e}"}

    content = (resp.choices[0].message.content or "").strip()

    # usage
    usage = getattr(resp, "usage", None)
    usage_total = usage.total_tokens if usage else None

    # Parse & validate strict schema
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return {"ok": False, "error": "Model did not return valid JSON.", "raw": content}

    try:
        data = HypothesisEvaluation(**parsed, usage_total_tokens=usage_total)
    except ValidationError as ve:
        return {"ok": False, "error": "Model returned JSON but it failed schema validation.", "raw": ve.json()}

    return {
        "ok": True,
        "data": data,
        "raw": parsed,
        "usage": {"total_tokens": usage_total},
    }


# ---------- UI ----------
st.set_page_config(page_title="Hypothesis Checker", layout="centered")
st.title("Hypothesis Checker (v1 hardened)")
st.caption("AI-assisted A/B test hypothesis validator with schema checks, cost visibility, and result logging.")

with st.expander("Settings", expanded=False):
    st.write(f"Model: `{MODEL}`")
    st.write(f"Max tokens: `{MAX_TOKENS}`")
    st.write(f"Mock mode: `{MOCK_MODE}` (toggle via .env)")
    st.write(f"Save results: `{SAVE_RESULTS}` → `{RESULTS_PATH}`")

hyp = st.text_area(
    "Paste your hypothesis",
    placeholder="e.g. Adding Klarna will increase checkout conversion by 2% for new customers on mobile",
    height=120,
)

col1, col2 = st.columns([1, 1])
with col1:
    run_btn = st.button("Check")
with col2:
    st.write("")  # spacer

if run_btn:
    request_id = str(uuid.uuid4())[:8]
    ts = datetime.now(timezone.utc).isoformat()

    with st.spinner("Evaluating..."):
        result = evaluate_hypothesis(hyp)

    if not result.get("ok"):
        st.error(result.get("error", "Unknown error"))
        raw = result.get("raw")
        if raw:
            st.subheader("Raw")
            st.code(raw)
    else:
        data: HypothesisEvaluation = result["data"]

        # Deterministic overlay score + rationale
        overlay_score, overlay_rationale = deterministic_score_overlay(
            hypothesis=hyp,
            model_score=data.quality_score,
            falsifiable=data.falsifiable,
            primary_metric_defined=data.primary_metric_defined,
            confounders_considered=data.confounders_considered,
        )

        st.metric("Quality Score (AI)", data.quality_score)
        st.metric("Quality Score (Explainable overlay)", overlay_score)

        st.write("Falsifiable:", data.falsifiable)
        st.write("Primary Metric Defined:", data.primary_metric_defined)
        st.write("Confounders Considered:", data.confounders_considered)

        st.subheader("Improved Hypothesis")
        st.write(data.improved_hypothesis)

        st.subheader("Feedback")
        st.write(data.feedback)

        # Exec-ready summary block
        st.subheader("Copy/paste summary")
        summary = f"""Request: {request_id}
Hypothesis: {hyp.strip()}

AI Score: {data.quality_score}/10
Overlay Score: {overlay_score}/10

Key flags:
- Falsifiable: {data.falsifiable}
- Primary metric defined: {data.primary_metric_defined}
- Confounders considered: {data.confounders_considered}

Improved hypothesis:
{data.improved_hypothesis}

Feedback:
{data.feedback}
"""
        st.code(summary)

        # Token usage / cost awareness
        total_tokens = result.get("usage", {}).get("total_tokens")
        if total_tokens is not None:
            st.caption(f"Tokens used (total): {total_tokens} | max_tokens cap: {MAX_TOKENS}")

        with st.expander("Explainable overlay rationale"):
            st.text(overlay_rationale)

        # Save results for evidence + ROI story
        if SAVE_RESULTS:
            row = {
                "timestamp_utc": ts,
                "request_id": request_id,
                "mock_mode": MOCK_MODE,
                "model": MODEL,
                "max_tokens": MAX_TOKENS,
                "usage_total_tokens": total_tokens,
                "hypothesis": hyp.strip(),
                "ai_score": data.quality_score,
                "overlay_score": overlay_score,
                "falsifiable": data.falsifiable,
                "primary_metric_defined": data.primary_metric_defined,
                "confounders_considered": data.confounders_considered,
                "improved_hypothesis": data.improved_hypothesis,
            }
            append_result_row(row)
            st.success(f"Saved result to {RESULTS_PATH}")