"""
parsers/resume_parser.py — Resume & LinkedIn Profile Parser

Supports:
  - PDF resumes (via pdfplumber)
  - DOCX resumes (via python-docx)
  - LinkedIn JSON exports

Pipeline: extract text → LLM structured extraction → CandidateProfile
"""

import json
import logging
import os
from pathlib import Path
from typing import Union

from groq import Groq                 # ✅ new SDK only
from pydantic import ValidationError

from src.models import CandidateProfile, WorkExperience, Education

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are an expert resume analyst. Extract structured candidate information from the provided resume text.

CRITICAL RULES:
1. Extract ONLY information that is present in the text — never invent or assume details.
2. For total_experience_years: sum all work experience durations (estimate months where needed).
3. For skills: extract ALL technical skills, frameworks, tools, and methodologies mentioned.
4. For communication_quality_notes: briefly assess the resume's writing quality, structure, and clarity (1-2 sentences).
5. Return ONLY valid JSON — no markdown, no explanation.

Output schema:
{
  "full_name": "string",
  "email": "string or null",
  "current_title": "string (most recent job title)",
  "total_experience_years": float,
  "skills": ["string", ...],
  "work_experience": [
    {
      "company": "string",
      "title": "string",
      "duration_months": integer,
      "domain": "string (industry/domain)",
      "key_achievements": ["string", ...]
    }
  ],
  "education": [
    {
      "degree": "string",
      "institution": "string",
      "field_of_study": "string",
      "year_completed": integer or null
    }
  ],
  "certifications": ["string", ...],
  "portfolio_projects": ["string", ...],
  "communication_quality_notes": "string"
}"""


class ResumeParser:
    """
    Multi-format resume parser.

    Extracts text from PDF/DOCX/LinkedIn JSON then uses Gemini
    for intelligent structured extraction.
    """

    def __init__(self, model: str = "llama3-70b-8192", max_retries: int = 2):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.model = "llama-3.3-70b-versatile"
        self.max_retries = max_retries

    # ── Text Extraction ──────────────────────────────────────────────────

    def _extract_text_pdf(self, path: Path) -> str:
        """Extract text from PDF using pdfplumber (better than pymupdf for tables)."""
        try:
            import pdfplumber
            with pdfplumber.open(path) as pdf:
                pages = []
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        pages.append(text)
            return "\n\n".join(pages)
        except ImportError:
            import fitz
            doc = fitz.open(str(path))
            return "\n\n".join(page.get_text() for page in doc)

    def _extract_text_docx(self, path: Path) -> str:
        """Extract text from DOCX including tables."""
        from docx import Document
        doc = Document(str(path))

        parts = []
        for para in doc.paragraphs:
            if para.text.strip():
                parts.append(para.text)

        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(
                    cell.text.strip() for cell in row.cells if cell.text.strip()
                )
                if row_text:
                    parts.append(row_text)

        return "\n".join(parts)

    def _extract_text_linkedin(self, path: Path) -> str:
        """Parse LinkedIn JSON export into readable text."""
        data = json.loads(path.read_text(encoding="utf-8"))

        lines = []
        name = data.get("full_name") or f"{data.get('firstName','')} {data.get('lastName','')}".strip()
        lines.append(f"Name: {name}")

        if data.get("headline"):
            lines.append(f"Headline: {data['headline']}")
        if data.get("email"):
            lines.append(f"Email: {data['email']}")

        positions = data.get("positions", data.get("experience", []))
        if positions:
            lines.append("\nWork Experience:")
            for pos in positions:
                title = pos.get("title", "")
                company = pos.get("companyName", pos.get("company", ""))
                start = pos.get("startDate", {})
                end = pos.get("endDate", {})
                desc = pos.get("description", "")
                lines.append(f"  - {title} at {company}")
                if isinstance(start, dict):
                    lines.append(f"    {start.get('month','')}/{start.get('year','')} - {end.get('year','Present') if end else 'Present'}")
                if desc:
                    lines.append(f"    {desc[:300]}")

        education = data.get("education", [])
        if education:
            lines.append("\nEducation:")
            for edu in education:
                school = edu.get("schoolName", edu.get("school", ""))
                degree = edu.get("degreeName", edu.get("degree", ""))
                field = edu.get("fieldOfStudy", "")
                end_year = edu.get("endDate", {})
                year = end_year.get("year", "") if isinstance(end_year, dict) else ""
                lines.append(f"  - {degree} in {field} from {school} ({year})")

        skills = data.get("skills", [])
        if skills:
            skill_names = [s.get("name", s) if isinstance(s, dict) else s for s in skills]
            lines.append(f"\nSkills: {', '.join(skill_names)}")

        return "\n".join(lines)

    def extract_text(self, file_path: Union[str, Path]) -> str:
        """Route to appropriate text extractor based on file extension."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Resume file not found: {file_path}")

        ext = path.suffix.lower()
        if ext == ".pdf":
            return self._extract_text_pdf(path)
        elif ext == ".docx":
            return self._extract_text_docx(path)
        elif ext == ".json":
            return self._extract_text_linkedin(path)
        elif ext == ".txt":
            return path.read_text(encoding="utf-8")
        else:
            raise ValueError(f"Unsupported file type: {ext}. Supported: .pdf, .docx, .json, .txt")

    # ── LLM Extraction ───────────────────────────────────────────────────

    def _llm_extract(self, text: str, source_file: str) -> CandidateProfile:
        """Use Gemini to extract structured profile from resume text."""

        for attempt in range(self.max_retries + 1):
            try:
                full_prompt = SYSTEM_PROMPT + "\n\n" + text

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
                data["source_file"] = source_file

                data["work_experience"] = [WorkExperience(**w) for w in data.get("work_experience", [])]
                data["education"] = [Education(**e) for e in data.get("education", [])]

                profile = CandidateProfile(**data)
                logger.info(
                    "Parsed candidate: %s | %g yrs exp | %d skills",
                    profile.full_name,
                    profile.total_experience_years,
                    len(profile.skills),
                )
                return profile

            except (json.JSONDecodeError, ValidationError) as e:
                if attempt < self.max_retries:
                    logger.warning("Parse attempt %d failed for %s: %s", attempt + 1, source_file, e)
                else:
                    raise ValueError(f"Failed to parse {source_file}: {e}") from e

    def parse(self, file_path: Union[str, Path]) -> CandidateProfile:
        """Full pipeline: extract text → LLM extraction → CandidateProfile."""
        path = Path(file_path)
        logger.info("Parsing resume: %s", path.name)

        text = self.extract_text(path)
        print("\n========== EXTRACTED TEXT ==========")
        print(text[:2000])
        print("===================================\n")
        if not text.strip():
            raise ValueError(f"No text could be extracted from {path.name}")

        return self._llm_extract(text, path.name)

    def parse_batch(self, file_paths: list[Union[str, Path]]) -> list[CandidateProfile]:
        """Parse multiple resumes. Errors are logged but don't stop processing."""
        profiles = []
        for fp in file_paths:
            try:
                profiles.append(self.parse(fp))
            except Exception as e:
                logger.error("Skipping %s due to parse error: %s", fp, e)
        return profiles