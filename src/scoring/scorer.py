"""
scoring/scorer.py — Semantic Matching & Scoring Engine

Implements the 5-dimension rubric scoring:
  1. Skills Match (30%)         - LLM + optional embedding cosine similarity
  2. Experience Relevance (25%) - Domain + seniority alignment
  3. Education & Certs (15%)   - Degree + certification match
  4. Project/Portfolio (20%)   - Evidence of relevant work
  5. Communication Quality (10%) - Resume clarity & structure

Design: Combines LLM reasoning (for nuance) with deterministic checks (for consistency).
"""

import json
import logging
import os
from typing import Optional

from groq import Groq          # ✅ new SDK only
from pydantic import ValidationError

from src.models import (
    JDRequirements,
    CandidateProfile,
    CandidateResult,
    DimensionScore,
    RubricScores,
    HireRecommendation,
)

logger = logging.getLogger(__name__)


SCORING_SYSTEM_PROMPT = """You are a fair, rigorous HR scoring specialist.
You evaluate candidates against a Job Description using a structured 5-dimension rubric.

RUBRIC DIMENSIONS AND WEIGHTS:
1. Skills Match (30%):
   - 0 = <30% skills match
   - 5 = 50-70% skills match
   - 10 = >85% skills match

2. Experience Relevance (25%):
   - 0 = Unrelated domain/industry
   - 5 = Adjacent domain, similar seniority
   - 10 = Exact domain AND matching seniority level

3. Education & Certifications (15%):
   - 0 = Does not meet minimum education requirement
   - 5 = Meets minimum requirements exactly
   - 10 = Exceeds requirements + holds extra relevant certifications

4. Project / Portfolio (20%):
   - 0 = No project evidence or portfolio
   - 5 = 1-2 generic projects listed
   - 10 = Strong relevant portfolio with measurable outcomes

5. Communication Quality (10%):
   - 0 = Poor grammar, unstructured, hard to read
   - 5 = Adequate, clear but generic
   - 10 = Crisp, structured, impactful — strong personal brand

CRITICAL RULES:
- Be OBJECTIVE and CONSISTENT. Two candidates with identical profiles must get identical scores.
- Base ALL scores on EVIDENCE from the resume — quote specific items.
- Do NOT penalise for gender, name, nationality, age, or any protected characteristic.
- Provide 2-3 sentence justifications with specific evidence for EVERY dimension.
- Return ONLY valid JSON — no markdown, no explanation outside the JSON.

Output schema:
{
  "skills_match": {
    "dimension": "Skills Match",
    "weight": 0.30,
    "raw_score": float (0-10),
    "weighted_score": float,
    "justification": "string",
    "evidence": ["string", ...]
  },
  "experience_relevance": { ... same structure, weight: 0.25 },
  "education_certs": { ... weight: 0.15 },
  "project_portfolio": { ... weight: 0.20 },
  "communication_quality": { ... weight: 0.10 },
  "recommendation": {
    "decision": "strong_hire|hire|maybe|no_hire",
    "confidence": float (0-1),
    "summary": "string (1-2 sentences)",
    "key_strengths": ["string", "string", "string"],
    "key_gaps": ["string", "string", "string"]
  }
}"""


class ScoringEngine:
    """
    Scores a candidate against a JD using the 5-dimension rubric.

    Architecture:
    - Primary: LLM-based nuanced scoring (captures context and implicit signals)
    - Enhancement: Embedding cosine similarity for skills match validation
    - Override: Human-in-the-loop correction with audit logging
    """

    def __init__(
        self,
        model: str = "llama3-70b-8192",
        enable_embeddings: bool = True,
        max_retries: int = 2,
    ):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.model = "llama-3.3-70b-versatile"
        self.enable_embeddings = enable_embeddings
        self.max_retries = max_retries
        self._embedding_model = None

    def _get_embedding_model(self):
        """Lazy-load embedding model to avoid startup cost if not needed."""
        if self._embedding_model is None and self.enable_embeddings:
            try:
                from sentence_transformers import SentenceTransformer
                self._embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
                logger.info("Embedding model loaded: all-MiniLM-L6-v2")
            except ImportError:
                logger.warning("sentence-transformers not available; disabling embeddings")
                self.enable_embeddings = False
        return self._embedding_model

    def _compute_skill_similarity(
        self, candidate_skills: list[str], jd_skills: list[str]
    ) -> float:
        """
        Compute cosine similarity between candidate skills and JD required skills.
        Returns a 0-1 similarity score used to validate/adjust LLM skills score.
        """
        model = self._get_embedding_model()
        if model is None:
            return -1.0

        import numpy as np

        if not candidate_skills or not jd_skills:
            return 0.0

        candidate_text = ", ".join(candidate_skills)
        jd_text = ", ".join(jd_skills)

        emb_candidate = model.encode(candidate_text, normalize_embeddings=True)
        emb_jd = model.encode(jd_text, normalize_embeddings=True)

        similarity = float(np.dot(emb_candidate, emb_jd))
        return max(0.0, similarity)

    def _build_scoring_prompt(
        self, candidate: CandidateProfile, jd: JDRequirements
    ) -> str:
        """Build the user message for scoring."""
        return f"""Score this candidate against the job description.

=== JOB DESCRIPTION REQUIREMENTS ===
Job Title: {jd.job_title}
Seniority Level: {jd.seniority_level}
Required Skills: {', '.join(jd.required_skills)}
Preferred Skills: {', '.join(jd.preferred_skills) or 'None specified'}
Required Experience: {jd.required_experience_years}+ years in {jd.experience_domain}
Education Requirement: {jd.education_requirement}
Required Certifications: {', '.join(jd.certifications_required) or 'None'}
Key Responsibilities:
{chr(10).join(f'  - {r}' for r in jd.key_responsibilities)}

=== CANDIDATE PROFILE ===
Name: {candidate.full_name}
Current Title: {candidate.current_title}
Total Experience: {candidate.total_experience_years} years
Skills: {', '.join(candidate.skills)}
Certifications: {', '.join(candidate.certifications) or 'None'}
Portfolio/Projects: {', '.join(candidate.portfolio_projects) or 'None listed'}
Communication Quality: {candidate.communication_quality_notes}

Work History:
{chr(10).join(f"  - {w.title} at {w.company} ({w.duration_months} months) — {w.domain}" for w in candidate.work_experience)}

Education:
{chr(10).join(f"  - {e.degree} in {e.field_of_study} from {e.institution}" for e in candidate.education)}

Score this candidate across all 5 dimensions and provide a hire/no-hire recommendation."""

    def score_candidate(
        self, candidate: CandidateProfile, jd: JDRequirements
    ) -> CandidateResult:
        """
        Score a single candidate against the JD.
        Returns a complete CandidateResult with scores and recommendation.
        """
        logger.info("Scoring candidate: %s", candidate.full_name)

        embedding_similarity = -1.0
        if self.enable_embeddings:
            embedding_similarity = self._compute_skill_similarity(
                candidate.skills, jd.required_skills
            )
            if embedding_similarity >= 0:
                logger.debug(
                    "Embedding skill similarity for %s: %.2f",
                    candidate.full_name,
                    embedding_similarity,
                )

        for attempt in range(self.max_retries + 1):
            try:
                extra_context = ""
                if embedding_similarity >= 0:
                    extra_context = f"\n\n[EMBEDDING SIMILARITY HINT: Semantic skill overlap = {embedding_similarity:.0%}. Use this as a secondary signal only — your rubric-based score takes precedence.]"

                full_prompt = (
                    SCORING_SYSTEM_PROMPT
                    + "\n\n"
                    + self._build_scoring_prompt(candidate, jd)
                    + extra_context
                )

                response = self.client.chat.completions.create(
                     model=self.model,
                     messages=[{"role": "user", "content": full_prompt}]
                )
                raw_json = response.choices[0].message.content.strip()

                if raw_json.startswith("```"):
                    raw_json = raw_json.split("```")[1]
                    if raw_json.startswith("json"):
                        raw_json = raw_json[4:]

                data = json.loads(raw_json)

                def build_dim(key: str) -> DimensionScore:
                    d = data[key]
                    d["weighted_score"] = round(d["raw_score"] * d["weight"], 2)
                    return DimensionScore(**d)

                scores = RubricScores(
                    skills_match=build_dim("skills_match"),
                    experience_relevance=build_dim("experience_relevance"),
                    education_certs=build_dim("education_certs"),
                    project_portfolio=build_dim("project_portfolio"),
                    communication_quality=build_dim("communication_quality"),
                )

                recommendation = HireRecommendation(**data["recommendation"])

                result = CandidateResult(
                    candidate=candidate,
                    scores=scores,
                    recommendation=recommendation,
                )

                logger.info(
                    "Scored %s: %.1f/10 → %s",
                    candidate.full_name,
                    result.final_score,
                    recommendation.decision,
                )
                return result

            except (json.JSONDecodeError, ValidationError, KeyError) as e:
                if attempt < self.max_retries:
                    logger.warning(
                        "Scoring attempt %d failed for %s: %s", attempt + 1, candidate.full_name, e
                    )
                else:
                    raise ValueError(
                        f"Scoring failed for {candidate.full_name}: {e}"
                    ) from e

    def score_batch(
        self, candidates: list[CandidateProfile], jd: JDRequirements
    ) -> list[CandidateResult]:
        """Score multiple candidates. Errors are logged but don't stop processing."""
        results = []
        for i, candidate in enumerate(candidates):
            logger.info("Scoring %d/%d: %s", i + 1, len(candidates), candidate.full_name)
            try:
                result = self.score_candidate(candidate, jd)
                results.append(result)
            except Exception as e:
                logger.error("Failed to score %s: %s", candidate.full_name, e)
        return results