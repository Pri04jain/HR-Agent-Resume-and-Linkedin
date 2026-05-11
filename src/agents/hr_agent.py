"""
agents/hr_agent.py — Main HR Evaluation Agent

Orchestrates the full pipeline using LangGraph:
  Input → Parse JD → Parse Resumes → Score → Rank → Generate Report

Architecture: Plan-and-Execute with sequential steps.
Each step is a LangGraph node; state is passed through the graph.

Human-in-the-Loop: HR can override scores via the override_candidate() method.
All overrides are logged to an immutable JSONL audit file.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict, Optional
from dataclasses import dataclass, field

from src.models import (
    JDRequirements,
    CandidateProfile,
    CandidateResult,
    ShortlistReport,
    OverrideLogEntry,
)
from src.parsers.jd_parser import JDParser
from src.parsers.resume_parser import ResumeParser
from src.scoring.scorer import ScoringEngine

logger = logging.getLogger(__name__)


# ── Agent State ──────────────────────────────────────────────────

class AgentState(TypedDict):
    """State passed through the LangGraph pipeline."""
    # Inputs
    jd_text: Optional[str]
    jd_file: Optional[str]
    resume_files: list[str]
    
    # Intermediate
    jd_requirements: Optional[JDRequirements]
    candidate_profiles: list[CandidateProfile]
    
    # Outputs
    candidate_results: list[CandidateResult]
    report: Optional[ShortlistReport]
    
    # Metadata
    errors: list[str]
    step_log: list[str]


# ── HR Agent ─────────────────────────────────────────────────────

class HRAgent:
    """
    Main HR Evaluation Agent.
    
    Coordinates all sub-components and provides the human-in-the-loop
    override interface. Can be used programmatically or via the Streamlit UI.
    
    Usage:
        agent = HRAgent()
        report = agent.run(jd_text=jd_text, resume_files=resume_files)
    """

    def __init__(
        self,
        model: str = "llama3-70b-8192",
        enable_embeddings: bool = True,
        output_dir: str = "./outputs",
        override_log_path: str = "./logs/overrides.jsonl",
    ):
        self.model = model
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.override_log_path = Path(override_log_path)
        self.override_log_path.parent.mkdir(parents=True, exist_ok=True)

        # Sub-components
        self.jd_parser = JDParser(model=model)
        self.resume_parser = ResumeParser(model=model)
        self.scorer = ScoringEngine(model=model, enable_embeddings=enable_embeddings)

    # ── Pipeline Steps ────────────────────────────────────────────

    def _step_parse_jd(self, state: AgentState) -> AgentState:
        """Step 1: Parse the Job Description."""
        logger.info("Step 1: Parsing Job Description")
        state["step_log"].append("Parsing Job Description...")
        
        try:
            if state.get("jd_text"):
                jd = self.jd_parser.parse_from_text(state["jd_text"])
            elif state.get("jd_file"):
                jd = self.jd_parser.parse_from_file(state["jd_file"])
            else:
                raise ValueError("No JD text or file provided")
            
            state["jd_requirements"] = jd
            state["step_log"].append(f"✅ JD parsed: {jd.job_title} ({len(jd.required_skills)} required skills)")
        except Exception as e:
            raise e
        return state

    def _step_parse_resumes(self, state: AgentState) -> AgentState:
        """Step 2: Parse all resumes."""

        logger.info("Step 2: Parsing %d resumes", len(state.get("resume_files", [])))

        state["step_log"].append(
            f"Parsing {len(state.get('resume_files', []))} resumes..."
        )

        profiles = []

        for fp in state.get("resume_files", []):

            print("\n==============================")
            print("PARSING FILE:", fp)
            print("==============================\n")

        try:

            profile = self.resume_parser.parse(fp)

            print("✅ SUCCESS:", profile.full_name)

            profiles.append(profile)

            state["step_log"].append(
                f"✅ Parsed: {profile.full_name}"
            )

        except Exception as e:

            print("❌ FAILED:", fp)
            print("ERROR:", e)

            state["errors"].append(
                f"Resume parse error ({Path(fp).name}): {e}"
            )

            state["step_log"].append(
                f"⚠️ Skipped {Path(fp).name}: {e}"
            )

        print("\n==============================")
        print("TOTAL PROFILES PARSED:", len(profiles))
        print("==============================\n")

        state["candidate_profiles"] = profiles

        state["step_log"].append(
            f"Parsed {len(profiles)} candidate profiles"
        )

        return state

    def _step_score_candidates(self, state: AgentState) -> AgentState:
        """Step 3: Score all candidates against the JD."""
        jd = state.get("jd_requirements")
        profiles = state.get("candidate_profiles", [])
        
        if not jd:
            state["errors"].append("Cannot score — JD parsing failed")
            return state
        
        logger.info("Step 3: Scoring %d candidates", len(profiles))
        state["step_log"].append(f"Scoring {len(profiles)} candidates...")
        
        results = []
        for i, profile in enumerate(profiles):
            state["step_log"].append(f"Scoring {i+1}/{len(profiles)}: {profile.full_name}")
            try:
                result = self.scorer.score_candidate(profile, jd)
                results.append(result)
                state["step_log"].append(
                    f"✅ {profile.full_name}: {result.final_score:.1f}/10 → {result.recommendation.decision}"
                )
            except Exception as e:
                state["errors"].append(f"Scoring error ({profile.full_name}): {e}")
                state["step_log"].append(f"⚠️ Failed to score {profile.full_name}: {e}")
        
        state["candidate_results"] = results
        return state

    def _step_rank_and_report(self, state: AgentState) -> AgentState:
        """Step 4: Rank candidates and generate report."""
        results = state.get("candidate_results", [])
        jd = state["jd_requirements"]
        
        logger.info("Step 4: Ranking and generating report for %d candidates", len(results))
        state["step_log"].append("Generating shortlist report...")
        
        report = ShortlistReport(
            job_title=jd.job_title,
            jd_requirements=jd,
            candidates=results,
            total_evaluated=len(results),
            shortlisted_count=sum(
                1 for r in results if r.recommendation.decision in ("strong_hire", "hire")
            ),
            model_used=self.model,
        )
        
        # Assign ranks
        for i, candidate in enumerate(report.ranked_candidates):
            candidate.rank = i + 1
        
        state["report"] = report
        state["step_log"].append(
            f"✅ Report generated: {len(results)} evaluated, "
            f"{report.shortlisted_count} shortlisted"
        )
        return state

    # ── Main Run Method ───────────────────────────────────────────

    def run(
        self,
        jd_text: Optional[str] = None,
        jd_file: Optional[str] = None,
        resume_files: Optional[list[str]] = None,
    ) -> ShortlistReport:
        """
        Run the full HR evaluation pipeline.
        
        Args:
            jd_text: Raw JD text string (alternative to jd_file)
            jd_file: Path to JD text file (alternative to jd_text)
            resume_files: List of paths to resume files (PDF/DOCX/JSON)
        
        Returns:
            ShortlistReport with all candidates ranked and scored
        """
        logger.info("Starting HR Agent pipeline")
        
        # Initialize state
        state: AgentState = {
            "jd_text": jd_text,
            "jd_file": jd_file,
            "resume_files": resume_files or [],
            "jd_requirements": None,
            "candidate_profiles": [],
            "candidate_results": [],
            "report": None,
            "errors": [],
            "step_log": ["🚀 HR Agent starting..."],
        }
        
        state = self._step_parse_jd(state)
        if state["errors"]:
           print(state["errors"])
           
        if state["jd_requirements"] is None:
            raise ValueError("JD parsing failed — cannot continue")
        
        state = self._step_parse_resumes(state)
        state = self._step_score_candidates(state)
        state = self._step_rank_and_report(state)
        
        if state["errors"]:
            logger.warning("Pipeline completed with %d errors", len(state["errors"]))
            for err in state["errors"]:
                logger.warning("  - %s", err)
                
        report = state["report"]
        
        
        if not report:
            raise RuntimeError("Report generation failed")
        logger.info("Pipeline complete: %s", report.report_id)
        return report

    # ── Human-in-the-Loop Override ────────────────────────────────

    def override_candidate_score(
        self,
        report: ShortlistReport,
        candidate_id: str,
        new_decision: str,
        reason: str,
        hr_user: str = "hr_reviewer",
    ) -> None:
        """
        Human override for a candidate's hire/no-hire decision.
        
        Logs the override to an immutable JSONL audit file.
        Updates the candidate result in-place.
        
        Args:
            report: The ShortlistReport to modify
            candidate_id: The candidate_id to override
            new_decision: New decision ("strong_hire", "hire", "maybe", "no_hire")
            reason: Mandatory reason for the override
            hr_user: Identifier of the HR reviewer making the change
        """
        candidate_result = next(
            (c for c in report.candidates if c.candidate.candidate_id == candidate_id),
            None
        )
        
        if not candidate_result:
            raise ValueError(f"Candidate {candidate_id} not found in report")
        
        original_decision = candidate_result.recommendation.decision
        
        # Apply override
        candidate_result.hr_override = True
        candidate_result.hr_override_reason = reason
        candidate_result.hr_override_by = hr_user
        candidate_result.hr_override_at = datetime.utcnow()
        candidate_result.recommendation.decision = new_decision
        
        # Log to immutable audit trail
        log_entry = OverrideLogEntry(
            report_id=report.report_id,
            candidate_id=candidate_id,
            candidate_name=candidate_result.candidate.full_name,
            original_score=candidate_result.final_score,
            original_recommendation=original_decision,
            new_decision=new_decision,
            reason=reason,
            hr_user=hr_user,
        )
        
        with open(self.override_log_path, "a", encoding="utf-8") as f:
            f.write(log_entry.model_dump_json() + "\n")
        
        logger.info(
            "Override applied: %s → %s → %s (by %s)",
            candidate_result.candidate.full_name,
            original_decision,
            new_decision,
            hr_user,
        )

    def flag_for_review(
        self,
        report: ShortlistReport,
        candidate_id: str,
        reason: str,
        hr_user: str = "hr_reviewer",
    ) -> None:
        """Flag a candidate for additional human review without changing the score."""
        candidate_result = next(
            (c for c in report.candidates if c.candidate.candidate_id == candidate_id),
            None
        )
        if not candidate_result:
            raise ValueError(f"Candidate {candidate_id} not found in report")
        
        candidate_result.flagged_for_review = True
        candidate_result.flag_reason = reason
        
        # Log the flag
        log_entry = OverrideLogEntry(
            report_id=report.report_id,
            candidate_id=candidate_id,
            candidate_name=candidate_result.candidate.full_name,
            original_score=candidate_result.final_score,
            original_recommendation=candidate_result.recommendation.decision,
            flagged=True,
            reason=f"[FLAG] {reason}",
            hr_user=hr_user,
        )
        
        with open(self.override_log_path, "a", encoding="utf-8") as f:
            f.write(log_entry.model_dump_json() + "\n")
        
        logger.info("Candidate flagged: %s — %s", candidate_result.candidate.full_name, reason)
