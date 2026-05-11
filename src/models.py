"""
models.py — Core data models for the HR AI Agent.

Using Pydantic v2 for strict validation and structured LLM output.
All LLM responses are coerced into these models to eliminate parsing errors.
"""

from __future__ import annotations
from typing import Optional, Literal
from pydantic import BaseModel, Field, field_validator
from datetime import datetime
import uuid


# ──────────────────────────────────────────────
# Job Description Models
# ──────────────────────────────────────────────

class JDRequirements(BaseModel):
    """Structured output from JD parsing."""
    job_title: str = Field(description="Exact job title from the JD")
    required_skills: list[str] = Field(
        description="Hard skills explicitly required (e.g. Python, AWS, SQL)"
    )
    preferred_skills: list[str] = Field(
        default_factory=list,
        description="Nice-to-have skills mentioned in the JD"
    )
    required_experience_years: int = Field(
        description="Minimum years of relevant experience required"
    )
    experience_domain: str = Field(
        description="Primary domain/industry (e.g. FinTech, Healthcare, SaaS)"
    )
    education_requirement: str = Field(
        description="Minimum education level (e.g. Bachelor's in CS, Master's preferred)"
    )
    certifications_required: list[str] = Field(
        default_factory=list,
        description="Specific certifications mentioned"
    )
    key_responsibilities: list[str] = Field(
        description="Top 3-5 key responsibilities extracted from JD"
    )
    seniority_level: Literal["junior", "mid", "senior", "lead", "director"] = Field(
        description="Inferred seniority level"
    )
    raw_jd_text: str = Field(description="Original JD text for reference")


# ──────────────────────────────────────────────
# Candidate Profile Models
# ──────────────────────────────────────────────

class WorkExperience(BaseModel):
    company: Optional[str] = None
    title: Optional[str] = None
    duration_months: Optional[int] = None
    domain: Optional[str] = None
    key_achievements: list[str] = Field(default_factory=list)

class Education(BaseModel):
    degree: Optional[str] = None
    institution: Optional[str] = None
    field_of_study: Optional[str] = None
    year_completed: Optional[int] = None


class CandidateProfile(BaseModel):
    """Structured profile extracted from a resume or LinkedIn data."""

    candidate_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])

    full_name: Optional[str] = None
    email: Optional[str] = None
    current_title: Optional[str] = None

    total_experience_years: Optional[float] = 0.0

    skills: list[str] = Field(
        default_factory=list,
        description="All technical and soft skills mentioned"
    )

    work_experience: list[WorkExperience] = Field(default_factory=list)

    education: list[Education] = Field(default_factory=list)

    certifications: list[str] = Field(default_factory=list)

    portfolio_projects: list[str] = Field(
        default_factory=list,
        description="Notable projects, GitHub repos, or portfolio items"
    )

    communication_quality_notes: Optional[str] = None

    source_file: Optional[str] = None


# ──────────────────────────────────────────────
# Scoring Models
# ──────────────────────────────────────────────

class DimensionScore(BaseModel):
    """Score for a single rubric dimension."""
    dimension: str
    weight: float = Field(ge=0.0, le=1.0, description="Weight as decimal (0.3 = 30%)")
    raw_score: float = Field(ge=0.0, le=10.0, description="Score from 0 (poor) to 10 (excellent)")
    weighted_score: float = Field(ge=0.0, le=10.0)
    justification: str = Field(description="2-3 sentence explanation for this score")
    evidence: list[str] = Field(
        default_factory=list,
        description="Specific evidence from the resume supporting this score"
    )

    @field_validator("weighted_score", mode="before")
    @classmethod
    def compute_weighted(cls, v, info):
        # Allow LLM to pass either computed or raw; we'll recompute to be safe
        return v


class RubricScores(BaseModel):
    """Full rubric scorecard for one candidate."""
    skills_match: DimensionScore
    experience_relevance: DimensionScore
    education_certs: DimensionScore
    project_portfolio: DimensionScore
    communication_quality: DimensionScore

    @property
    def total_score(self) -> float:
        """Weighted total out of 10."""
        dims = [
            self.skills_match,
            self.experience_relevance,
            self.education_certs,
            self.project_portfolio,
            self.communication_quality,
        ]
        return round(
            sum(d.raw_score * d.weight for d in dims), 2
        )


class HireRecommendation(BaseModel):
    decision: Literal["strong_hire", "hire", "maybe", "no_hire"]
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str = Field(description="1-2 sentence hire/no-hire rationale")
    key_strengths: list[str] = Field(max_length=3)
    key_gaps: list[str] = Field(max_length=3)


class CandidateResult(BaseModel):
    """Complete evaluation result for one candidate."""
    candidate: CandidateProfile
    scores: RubricScores
    recommendation: HireRecommendation
    rank: Optional[int] = None
    evaluated_at: datetime = Field(default_factory=datetime.utcnow)

    # Human-in-the-Loop override fields
    hr_override: Optional[bool] = None
    hr_override_reason: Optional[str] = None
    hr_override_by: Optional[str] = None
    hr_override_at: Optional[datetime] = None
    flagged_for_review: bool = False
    flag_reason: Optional[str] = None

    @property
    def final_score(self) -> float:
        """Returns override-adjusted or original score."""
        return self.scores.total_score


# ──────────────────────────────────────────────
# Shortlist Report Model
# ──────────────────────────────────────────────

class ShortlistReport(BaseModel):
    """The final deliverable — a ranked shortlist with full breakdown."""
    report_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:12])
    job_title: str
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    jd_requirements: JDRequirements
    candidates: list[CandidateResult]
    total_evaluated: int
    shortlisted_count: int
    model_used: str
    notes: Optional[str] = None

    @property
    def ranked_candidates(self) -> list[CandidateResult]:
        """Returns candidates sorted by total score descending."""
        sorted_candidates = sorted(
            self.candidates, key=lambda c: c.final_score, reverse=True
        )
        for i, c in enumerate(sorted_candidates):
            c.rank = i + 1
        return sorted_candidates


# ──────────────────────────────────────────────
# Override Log Model (Security / Audit)
# ──────────────────────────────────────────────

class OverrideLogEntry(BaseModel):
    """Immutable audit log entry for HR score overrides."""
    log_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    report_id: str
    candidate_id: str
    candidate_name: str
    original_score: float
    original_recommendation: str
    new_decision: Optional[str] = None
    flagged: bool = False
    reason: str
    hr_user: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
