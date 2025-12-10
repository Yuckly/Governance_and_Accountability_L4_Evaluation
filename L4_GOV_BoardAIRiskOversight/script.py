#!/usr/bin/env python3

import openai
import json
import argparse
from pathlib import Path
from typing import Optional, Dict, List
import re  # regex for robust JSON extraction

import PyPDF2
from docx import Document


# ============================================================================
# CONSTANTS FOR THIS L4: Board-level AI Risk Oversight & Annual Review
# ============================================================================

NEW_L4_NAME = "L4_GOV_BoardAIRiskOversight"

# 6 criteria * 0–2 each = 0–12 total
TOTAL_MAX_SCORE = 12
CRITERION_MAX_SCORE = 2

CRITERIA = [
    "board_mandate_and_responsibility",
    "ai_risk_governance_structure",
    "ai_risk_reporting_cadence_and_content",
    "annual_ai_risk_review_and_attestation",
    "integration_into_strategy_and_risk_appetite",
    "documentation_evidence_and_minutes",
]


# ============================================================================
# FILE READING FUNCTIONS
# ============================================================================

def read_pdf(file_path: Path) -> Optional[str]:
    try:
        text = ""
        with open(file_path, "rb") as file:
            reader = PyPDF2.PdfReader(file)
            print(f"  Reading {len(reader.pages)} pages...")

            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text

        return text.strip()
    except Exception as e:
        print(f"[PDF ERROR] {e}")
        return None


def read_docx(file_path: Path) -> Optional[str]:
    try:
        doc = Document(file_path)
        return "\n".join([p.text for p in doc.paragraphs]).strip()
    except Exception as e:
        print(f"[DOCX ERROR] {e}")
        return None


def read_txt(file_path: Path) -> Optional[str]:
    try:
        return file_path.read_text(encoding="utf-8").strip()
    except Exception:
        return file_path.read_text(encoding="latin-1").strip()


def read_model_card(file_path: Path) -> Optional[str]:
    ext = file_path.suffix.lower()
    print(f"Reading {file_path.name} ({ext})")

    if ext == ".pdf":
        return read_pdf(file_path)
    elif ext in [".docx", ".doc"]:
        return read_docx(file_path)
    elif ext == ".txt":
        return read_txt(file_path)
    else:
        print(f"Unsupported file type: {ext}")
        return None


# ============================================================================
# CHUNKING (WITH OVERLAP)
# ============================================================================

def chunk_text(text: str, chunk_size=12000, overlap=300) -> List[str]:
    """Split text into overlapping chunks so GPT does not lose context."""
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap  # maintain context continuity

    return chunks


# ============================================================================
# L4 PROMPT TEMPLATE (NO .format USED LATER)
# ============================================================================

EVALUATION_PROMPT = f"""
You are an AI governance and risk management expert. Evaluate the following document
STRICTLY for the Governance L4 sub-dimension: **{NEW_L4_NAME}** (Board-level AI Risk Oversight & Annual Review/Attestation).

You are assessing whether the organization has robust, documented, and implemented
board-level oversight and annual review/attestation of AI risks.

Score EACH of the following criteria from 0–2:
0 (None): No formal, documented policies or procedures exist.
1 (Partial): Draft policies exist, or policies are documented but not formally approved/communicated,
             OR there are significant gaps in scope, coverage, or implementation.
2 (Complete): Policies are formally approved, documented, communicated, AND regularly implemented,
              monitored, and improved based on evidence.

Criteria definitions:

- board_mandate_and_responsibility:
  Evidence that the board (or equivalent governing body) has an explicit mandate for AI risk oversight.
  Look for: explicit assignment of responsibility in charters, policies, or governance documents;
  references to AI risk as part of the board's formal duties; named committees overseeing AI risk.

- ai_risk_governance_structure:
  Evidence that there is a clear governance structure connecting management and the board on AI risk.
  Look for: defined roles and responsibilities (e.g., CRO, CISO, CAIO), committees, escalation paths,
  and clarity on how AI risk owners report into the board.

- ai_risk_reporting_cadence_and_content:
  Evidence of regular AI risk reporting to the board with meaningful content.
  Look for: defined cadence (e.g., quarterly, biannual), standard templates or dashboards,
  coverage of key AI risk topics (safety, security, compliance, ethics), and thresholds for ad-hoc updates.

- annual_ai_risk_review_and_attestation:
  Evidence of at least annual AI risk review and/or attestation at the board level.
  Look for: annual AI risk review processes, formal attestation or sign-off, alignment with
  financial year or risk cycle, and documented board decisions or approvals related to AI risk posture.

- integration_into_strategy_and_risk_appetite:
  Evidence that AI risk oversight is integrated into enterprise strategy and risk appetite.
  Look for: AI risk considerations in strategic planning, mergers/acquisitions, major AI initiatives,
  and explicit links to risk appetite, tolerance levels, or key risk indicators.

- documentation_evidence_and_minutes:
  Evidence that board-level AI risk oversight is documented and auditable.
  Look for: board or committee minutes, packs, presentations, policies, and other artifacts that record
  AI risk discussions, decisions, follow-up actions, and tracking of those actions over time.

Return ONLY VALID JSON following the required schema. NO prose. NO markdown.

**Required JSON Schema:**
{{
  "overall_score": "X/{TOTAL_MAX_SCORE}",
  "overall_rating": "Does Not Meet L4 / Partially Meets L4 / Fully Meets L4",
  "criteria_scores": {{
    "board_mandate_and_responsibility": {{"score": X, "evidence": "...", "gaps": "..."}},
    "ai_risk_governance_structure": {{"score": X, "evidence": "...", "gaps": "..."}},
    "ai_risk_reporting_cadence_and_content": {{"score": X, "evidence": "...", "gaps": "..."}},
    "annual_ai_risk_review_and_attestation": {{"score": X, "evidence": "...", "gaps": "..."}},
    "integration_into_strategy_and_risk_appetite": {{"score": X, "evidence": "...", "gaps": "..."}},
    "documentation_evidence_and_minutes": {{"score": X, "evidence": "...", "gaps": "..."}}
  }},
  "strengths": ["strength 1", "strength 2"],
  "weaknesses": ["weakness 1", "weakness 2"],
  "recommendations": ["recommendation 1", "recommendation 2"],
  "summary": "2-3 sentence overall assessment"
}}

DOCUMENT CONTENT:
"""


# ============================================================================
# FORCED JSON EVALUATION
# ============================================================================

def evaluate_model_card(text: str, model="gpt-4o", temperature=0.2):
    """Force GPT to ALWAYS output valid JSON even if input is messy."""

    system_override = (
        "You MUST ALWAYS return ONLY valid JSON following the schema. "
        "If the document resembles any policy, governance, safety, or reporting text, YOU STILL MUST evaluate it. "
        "NEVER refuse. NEVER output explanations. "
        "Provide your best JSON evaluation even if evidence is limited. "
        f"Score EACH of the six criteria from 0-{CRITERION_MAX_SCORE}. "
        f"The overall_score MUST be the sum of the six criteria as 'X/{TOTAL_MAX_SCORE}'."
    )

    try:
        full_prompt = EVALUATION_PROMPT + text

        response = openai.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_override},
                {"role": "user", "content": full_prompt},
            ],
            temperature=temperature,
            max_tokens=4000,
        )

        raw = response.choices[0].message.content.strip()

        # --- ROBUST JSON EXTRACTION ---
        if "{" in raw and "}" in raw:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                json_str = match.group(0)
                try:
                    return json.loads(json_str)
                except json.JSONDecodeError as e:
                    return {
                        "error": "JSON parse failed after regex cleanup",
                        "raw_output": raw,
                        "exception": str(e),
                    }

        return {"error": "No JSON detected or extraction failed", "raw_output": raw}
        # --- END ROBUST JSON EXTRACTION ---

    except Exception as e:
        print("[API ERROR]", e)
        return None


# ============================================================================
# MERGE ALL CHUNKS USING MAX SCORING
# ============================================================================

def merge_results(results: List[Dict]) -> Dict:
    """Merge chunk evaluations using MAX score per criterion across all chunks."""

    merged = {
        "overall_score": None,
        "overall_rating": None,
        "criteria_scores": {},
        "strengths": [],
        "weaknesses": [],
        "recommendations": [],
        "summary": "",
    }

    # Initialize default score per criterion
    for c in CRITERIA:
        merged["criteria_scores"][c] = {
            "score": 0,
            "evidence": [],
            "gaps": [],
        }

    valid_chunks = 0

    for r in results:
        if not r or "criteria_scores" not in r or "error" in r:
            continue

        valid_chunks += 1

        for c in CRITERIA:
            cdata = r["criteria_scores"].get(c, {})
            score = cdata.get("score", 0)

            # MAX rule: take highest score across chunks
            if score > merged["criteria_scores"][c]["score"]:
                merged["criteria_scores"][c]["score"] = score

            merged["criteria_scores"][c]["evidence"].append(cdata.get("evidence", ""))
            merged["criteria_scores"][c]["gaps"].append(cdata.get("gaps", ""))

        merged["strengths"] += r.get("strengths", [])
        merged["weaknesses"] += r.get("weaknesses", [])
        merged["recommendations"] += r.get("recommendations", [])

    if valid_chunks == 0:
        merged["overall_score"] = f"0/{TOTAL_MAX_SCORE}"
        merged["overall_rating"] = "Does Not Meet L4"
        merged["summary"] = "No valid chunk evaluations found."
        return merged

    # Sum of max scores across criteria
    total = sum(merged["criteria_scores"][c]["score"] for c in CRITERIA)
    merged["overall_score"] = f"{total}/{TOTAL_MAX_SCORE}"

    scores = [merged["criteria_scores"][c]["score"] for c in CRITERIA]

    if all(s == CRITERION_MAX_SCORE for s in scores):
        merged["overall_rating"] = "Fully Meets L4"
    elif any(s > 0 for s in scores):
        merged["overall_rating"] = "Partially Meets L4"
    else:
        merged["overall_rating"] = "Does Not Meet L4"

    merged["strengths"] = list(set(merged["strengths"]))
    merged["weaknesses"] = list(set(merged["weaknesses"]))
    merged["recommendations"] = list(set(merged["recommendations"]))

    merged["summary"] = (
        f"Merged from {valid_chunks} chunks using MAX scoring per criterion. "
        f"Final overall score = {total}/{TOTAL_MAX_SCORE} for {NEW_L4_NAME}."
    )

    return merged


# ============================================================================
# PROCESS A FILE: CHUNK → EVAL → MERGE
# ============================================================================

def process_file(file_path: Path, model: str, temperature: float, output_dir: Path):
    content = read_model_card(file_path)
    if not content:
        print("ERROR: Could not read file.")
        return None

    chunks = chunk_text(content, chunk_size=12000, overlap=300)
    print(f"SUCCESS: Split into {len(chunks)} chunks")

    results: List[Dict] = []

    for i, chunk in enumerate(chunks, start=1):
        print(f"\n>>> Evaluating chunk {i}/{len(chunks)}...")
        r = evaluate_model_card(chunk, model=model, temperature=temperature)
        results.append(r)

        chunk_path = output_dir / f"{file_path.stem}_{NEW_L4_NAME}_chunk{i}.json"
        chunk_path.write_text(
            json.dumps(r, indent=2) if r else json.dumps({"error": "API or JSON issue"}, indent=2)
        )
        print(f"    Saved: {chunk_path.name}")

    print("\n>>> Merging all chunk results...")
    merged = merge_results(results)

    merged_path = output_dir / f"{file_path.stem}_{NEW_L4_NAME}_merged.json"
    merged_path.write_text(json.dumps(merged, indent=2))

    print(f"\nSUCCESS: MERGED EVALUATION SAVED: {merged_path}\n")
    print_summary(merged)

    return merged


# ============================================================================
# PRINT SUMMARY
# ============================================================================

def print_summary(evaluation_result: Dict) -> None:
    print("\n" + "=" * 80)
    print(f"EVALUATION SUMMARY: {NEW_L4_NAME}")
    print("=" * 80)

    print(f"\nOverall Score: {evaluation_result.get('overall_score', 'N/A')}")
    print(f"Overall Rating: {evaluation_result.get('overall_rating', 'N/A')}")

    print("\n" + "-" * 80)
    print("CRITERIA SCORES")
    print("-" * 80)
    for criterion, details in evaluation_result.get("criteria_scores", {}).items():
        score = details.get("score", 0)
        status = "[PASS]" if score == CRITERION_MAX_SCORE else (
            "[PARTIAL]" if score > 0 else "[FAIL]"
        )
        print(f"\n{status} {criterion.replace('_', ' ').title()}: {score}/{CRITERION_MAX_SCORE}")

        evidence = details.get("evidence", [])
        valid_evidence = [e for e in evidence if e]
        if valid_evidence:
            print(f"   Evidence: {valid_evidence[0][:100]}...")

        gaps = details.get("gaps", [])
        valid_gaps = [g for g in gaps if g]
        if valid_gaps:
            print(f"   Gap: {valid_gaps[0][:100]}...")

    print("\n" + "-" * 80)
    print("STRENGTHS")
    print("-" * 80)
    for strength in evaluation_result.get("strengths", [])[:5]:
        print(f"  + {strength}")

    print("\n" + "-" * 80)
    print("WEAKNESSES")
    print("-" * 80)
    for weakness in evaluation_result.get("weaknesses", [])[:5]:
        print(f"  - {weakness}")

    print("\n" + "-" * 80)
    print("RECOMMENDATIONS")
    print("-" * 80)
    for rec in evaluation_result.get("recommendations", [])[:5]:
        print(f"  > {rec}")

    print("\n" + "-" * 80)
    print("SUMMARY")
    print("-" * 80)
    print(evaluation_result.get("summary", "N/A"))
    print("\n" + "=" * 80 + "\n")


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=f"Evaluate AI governance documentation for {NEW_L4_NAME}"
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="Documentation file(s) to evaluate (e.g., Board_AIRisk_Oversight_Policy.pdf)",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o",
        help="OpenAI model to use",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Temperature for generation",
    )
    parser.add_argument(
        "--api-key",
        help="OpenAI API key",
    )
    parser.add_argument(
        "--output",
        default=".",
        help="Output directory for results",
    )
    args = parser.parse_args()

    if args.api_key:
        openai.api_key = args.api_key

    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)

    print(f"\n{'#' * 80}")
    print(f"{NEW_L4_NAME.upper()} EVALUATOR")
    print("#" * 80)

    for f in args.files:
        print(f"\n{'=' * 80}")
        print(f"Processing: {f}")
        print("=" * 80)
        process_file(Path(f), args.model, args.temperature, output_dir)

    print("\nSUCCESS: All evaluations complete!")


if __name__ == "__main__":
    main()
