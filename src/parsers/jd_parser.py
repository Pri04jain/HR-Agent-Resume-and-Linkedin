"""
parsers/jd_parser.py — Job Description Parser

Extracts structured requirements from raw JD text using Gemini.
Uses structured output (JSON mode via Pydantic) to ensure reliable parsing.

Design decision: ReAct-style single-shot extraction with fallback retry.
"""

import json
import logging
import os
from pathlib import Path


from groq import Groq                # ✅ new SDK only
from pydantic import ValidationError

from src.models import JDRequirements

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are an expert HR analyst specialising in job description analysis.
Your task is to extract structured requirements from a Job Description (JD).

CRITICAL RULES:
1. Extract ONLY information explicitly stated or clearly implied in the JD — do not infer or hallucinate.
2. For required_experience_years: if not stated, use 0. For seniority_level: infer from title and requirements.
3. Separate required_skills (must-have) from preferred_skills (nice-to-have) carefully.
4. Return ONLY valid JSON matching the schema — no markdown fences, no preamble, no explanation.

Output schema (all fields required):
{
  "job_title": "string",
  "required_skills": ["string", ...],
  "preferred_skills": ["string", ...],
  "required_experience_years": integer,
  "experience_domain": "string",
  "education_requirement": "string",
  "certifications_required": ["string", ...],
  "key_responsibilities": ["string", ...],
  "seniority_level": "junior|mid|senior|lead|director",
  "raw_jd_text": "string (the full original JD text)"
}"""


class JDParser:
    """
    Parses a Job Description into a structured JDRequirements object.

    Uses google-genai SDK with structured JSON output.
    Includes retry logic for malformed responses.
    """

    def __init__(self, model: str = "llama3-70b-8192", max_retries: int = 2):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.model = "llama-3.3-70b-versatile"
        self.max_retries = max_retries

    def parse_from_text(self, jd_text: str) -> JDRequirements:
        """Parse JD from raw text string."""
        logger.info("Parsing JD: %.60s...", jd_text[:60])

        for attempt in range(self.max_retries + 1):
            try:
                full_prompt = SYSTEM_PROMPT + "\n\n" + jd_text

                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": full_prompt}]
            )
                raw_json = response.choices[0].message.content.strip()
                print(raw_json)

                # Strip accidental markdown fences if present
                if raw_json.startswith("```"):
                    raw_json = raw_json.split("```")[1]
                    if raw_json.startswith("json"):
                        raw_json = raw_json[4:]

                data = json.loads(raw_json)
                # Inject the raw JD text if not included
                data["raw_jd_text"] = jd_text

                requirements = JDRequirements(**data)
                logger.info(
                    "JD parsed: %s | %d required skills | %d years exp",
                    requirements.job_title,
                    len(requirements.required_skills),
                    requirements.required_experience_years,
                )
                return requirements

            except (json.JSONDecodeError, ValidationError) as e:
                if attempt < self.max_retries:
                    logger.warning("JD parse attempt %d failed: %s — retrying", attempt + 1, e)
                else:
                    logger.error("JD parsing failed after %d attempts: %s", self.max_retries + 1, e)
                    raise ValueError(
                        f"Could not parse JD after {self.max_retries + 1} attempts: {e}"
                    ) from e

    def parse_from_file(self, file_path: str | Path) -> JDRequirements:
        """Parse JD from a text file (.txt or .md)."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"JD file not found: {file_path}")

        text = path.read_text(encoding="utf-8")
        return self.parse_from_text(text)