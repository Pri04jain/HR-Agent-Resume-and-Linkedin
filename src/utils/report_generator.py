"""
utils/report_generator.py — Report Generation

Generates the shortlist report in three formats:
  - PDF: Professional PDF using ReportLab
  - HTML: Styled HTML report using Jinja2
  - JSON: Machine-readable JSON export

Design: The report is the primary deliverable — it must be clear,
professional, and include full rubric breakdowns for every candidate.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Literal

from src.models import ShortlistReport, CandidateResult

logger = logging.getLogger(__name__)


# ── HTML Report ───────────────────────────────────────────────────

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>HR Shortlist Report — {{ report.job_title }}</title>
<style>
  :root {
    --primary: #1a1a2e;
    --accent: #4361ee;
    --accent2: #3a0ca3;
    --success: #06d6a0;
    --warning: #ffd166;
    --danger: #ef233c;
    --maybe: #f77f00;
    --bg: #f8f9fa;
    --card: #ffffff;
    --text: #212529;
    --muted: #6c757d;
    --border: #dee2e6;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; 
         background: var(--bg); color: var(--text); font-size: 14px; line-height: 1.6; }
  .container { max-width: 1100px; margin: 0 auto; padding: 32px 20px; }
  
  /* Header */
  .header { background: var(--primary); color: white; padding: 32px 40px; margin: -32px -20px 32px; }
  .header h1 { font-size: 28px; font-weight: 700; margin-bottom: 8px; }
  .header .meta { opacity: 0.7; font-size: 13px; }
  .header .badge { display: inline-block; background: var(--accent); 
                   color: white; padding: 4px 12px; border-radius: 12px; font-size: 12px; font-weight: 600; }
  
  /* Summary cards */
  .summary-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 32px; }
  .stat-card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; 
               padding: 20px; text-align: center; }
  .stat-card .number { font-size: 36px; font-weight: 700; color: var(--accent); }
  .stat-card .label { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }

  /* Candidate cards */
  .candidate-card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; 
                    margin-bottom: 24px; overflow: hidden; }
  .candidate-header { display: flex; justify-content: space-between; align-items: center; 
                       padding: 20px 24px; border-bottom: 1px solid var(--border); }
  .candidate-rank { font-size: 28px; font-weight: 800; color: var(--accent); min-width: 50px; }
  .candidate-info h2 { font-size: 18px; font-weight: 600; }
  .candidate-info .sub { color: var(--muted); font-size: 13px; }
  .score-badge { font-size: 28px; font-weight: 800; }
  .decision-badge { display: inline-block; padding: 6px 16px; border-radius: 20px; font-size: 12px; font-weight: 600; }
  .strong_hire { background: #d1fae5; color: #065f46; }
  .hire { background: #dbeafe; color: #1e40af; }
  .maybe { background: #fef3c7; color: #92400e; }
  .no_hire { background: #fee2e2; color: #991b1b; }
  .overridden { border: 2px solid var(--warning); }
  .flagged { border-left: 4px solid var(--maybe); }
  
  /* Rubric table */
  .rubric-section { padding: 20px 24px; }
  .rubric-section h3 { font-size: 14px; font-weight: 600; margin-bottom: 16px; 
                        text-transform: uppercase; letter-spacing: 0.5px; color: var(--muted); }
  .rubric-table { width: 100%; border-collapse: collapse; }
  .rubric-table th { text-align: left; padding: 8px 12px; font-size: 12px; 
                      color: var(--muted); border-bottom: 2px solid var(--border); }
  .rubric-table td { padding: 10px 12px; border-bottom: 1px solid var(--border); font-size: 13px; }
  .score-bar { height: 8px; border-radius: 4px; background: var(--border); position: relative; min-width: 80px; }
  .score-fill { height: 100%; border-radius: 4px; background: var(--accent); }
  
  /* Strengths & Gaps */
  .sg-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; padding: 0 24px 20px; }
  .sg-card { padding: 16px; border-radius: 8px; }
  .sg-card.strengths { background: #f0fdf4; }
  .sg-card.gaps { background: #fef2f2; }
  .sg-card h4 { font-size: 12px; font-weight: 600; margin-bottom: 8px; text-transform: uppercase; }
  .sg-card.strengths h4 { color: #065f46; }
  .sg-card.gaps h4 { color: #991b1b; }
  .sg-card li { font-size: 13px; margin-left: 16px; margin-bottom: 4px; }
  
  /* Override badge */
  .override-note { background: #fffbeb; border: 1px solid var(--warning); 
                   padding: 10px 16px; margin: 0 24px 16px; border-radius: 8px; font-size: 12px; }
  
  /* Footer */
  .footer { text-align: center; color: var(--muted); font-size: 12px; margin-top: 40px; padding-top: 20px; 
            border-top: 1px solid var(--border); }
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>HR Shortlist Report</h1>
    <div class="meta">
      {{ report.job_title }} &nbsp;·&nbsp; 
      Generated {{ report.generated_at.strftime('%B %d, %Y at %H:%M UTC') }} &nbsp;·&nbsp;
      Report ID: {{ report.report_id }} &nbsp;·&nbsp;
      <span class="badge">{{ report.model_used }}</span>
    </div>
  </div>

  <!-- Summary Stats -->
  <div class="summary-grid">
    <div class="stat-card">
      <div class="number">{{ report.total_evaluated }}</div>
      <div class="label">Evaluated</div>
    </div>
    <div class="stat-card">
      <div class="number">{{ report.shortlisted_count }}</div>
      <div class="label">Shortlisted</div>
    </div>
    <div class="stat-card">
      <div class="number">{{ "%.1f"|format(ranked[0].final_score) if ranked else "N/A" }}</div>
      <div class="label">Top Score</div>
    </div>
    <div class="stat-card">
      <div class="number">{{ "%.1f"|format(avg_score) }}</div>
      <div class="label">Avg Score</div>
    </div>
  </div>

  <!-- Candidate Cards -->
  {% for result in ranked %}
  <div class="candidate-card {% if result.hr_override %}overridden{% endif %} {% if result.flagged_for_review %}flagged{% endif %}">
    <div class="candidate-header">
      <div class="candidate-rank">#{{ result.rank }}</div>
      <div class="candidate-info" style="flex:1; margin: 0 20px;">
        <h2>{{ result.candidate.full_name }}</h2>
        <div class="sub">{{ result.candidate.current_title }} &nbsp;·&nbsp; {{ result.candidate.total_experience_years }} yrs experience</div>
        <div class="sub">{{ result.candidate.source_file }}</div>
      </div>
      <div style="text-align:right;">
        <div class="score-badge" style="color: {% if result.final_score >= 7 %}#065f46{% elif result.final_score >= 5 %}#1e40af{% else %}#991b1b{% endif %}">
          {{ "%.1f"|format(result.final_score) }}/10
        </div>
        <div>
          <span class="decision-badge {{ result.recommendation.decision }}">
            {{ result.recommendation.decision.replace('_', ' ').upper() }}
          </span>
        </div>
        <div style="font-size:11px; color: var(--muted); margin-top:4px;">
          Confidence: {{ "%.0f"|format(result.recommendation.confidence * 100) }}%
        </div>
      </div>
    </div>
    
    {% if result.hr_override %}
    <div class="override-note">
      ⚠️ <strong>HR Override</strong> by {{ result.hr_override_by }}: {{ result.hr_override_reason }}
    </div>
    {% endif %}
    
    {% if result.flagged_for_review %}
    <div class="override-note" style="background:#eff6ff; border-color:#93c5fd;">
      🚩 <strong>Flagged for Review</strong>: {{ result.flag_reason }}
    </div>
    {% endif %}

    <!-- Rubric Scores -->
    <div class="rubric-section">
      <h3>Rubric Breakdown</h3>
      <table class="rubric-table">
        <thead>
          <tr>
            <th>Dimension</th>
            <th>Weight</th>
            <th>Score</th>
            <th style="width:120px;">Bar</th>
            <th>Justification</th>
          </tr>
        </thead>
        <tbody>
          {% for dim_key, dim_name in [
            ('skills_match', 'Skills Match'),
            ('experience_relevance', 'Experience Relevance'),
            ('education_certs', 'Education & Certs'),
            ('project_portfolio', 'Project / Portfolio'),
            ('communication_quality', 'Communication Quality')
          ] %}
          {% set dim = result.scores[dim_key] %}
          <tr>
            <td><strong>{{ dim_name }}</strong></td>
            <td>{{ "%.0f"|format(dim.weight * 100) }}%</td>
            <td><strong>{{ dim.raw_score }}/10</strong><br><small style="color:var(--muted)">weighted: {{ dim.weighted_score }}</small></td>
            <td>
              <div class="score-bar">
                <div class="score-fill" style="width:{{ dim.raw_score * 10 }}%; background: {% if dim.raw_score >= 7 %}#06d6a0{% elif dim.raw_score >= 4 %}#4361ee{% else %}#ef233c{% endif %};"></div>
              </div>
            </td>
            <td style="color: var(--text);">{{ dim.justification }}</td>
          </tr>
          {% endfor %}
          <tr style="background: #f8f9fa; font-weight: 600;">
            <td>TOTAL</td>
            <td>100%</td>
            <td>{{ "%.2f"|format(result.final_score) }}/10</td>
            <td>
              <div class="score-bar">
                <div class="score-fill" style="width:{{ result.final_score * 10 }}%; background: {% if result.final_score >= 7 %}#06d6a0{% elif result.final_score >= 4 %}#4361ee{% else %}#ef233c{% endif %};"></div>
              </div>
            </td>
            <td>{{ result.recommendation.summary }}</td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- Strengths & Gaps -->
    <div class="sg-grid">
      <div class="sg-card strengths">
        <h4>✅ Key Strengths</h4>
        <ul>{% for s in result.recommendation.key_strengths %}<li>{{ s }}</li>{% endfor %}</ul>
      </div>
      <div class="sg-card gaps">
        <h4>⚠️ Key Gaps</h4>
        <ul>{% for g in result.recommendation.key_gaps %}<li>{{ g }}</li>{% endfor %}</ul>
      </div>
    </div>
  </div>
  {% endfor %}

  <div class="footer">
    Generated by HR AI Agent &nbsp;·&nbsp; Model: {{ report.model_used }} &nbsp;·&nbsp; 
    Human-in-the-loop review recommended before final decisions.<br>
    This report is for HR evaluation purposes only. All candidates evaluated against objective criteria.
  </div>
</div>
</body>
</html>"""


class ReportGenerator:
    """Generates shortlist reports in PDF, HTML, and JSON formats."""

    def generate_html(self, report: ShortlistReport, output_path: str | Path) -> Path:
        """Generate an HTML report."""
        try:
            from jinja2 import Template
        except ImportError:
            raise ImportError("jinja2 required: pip install jinja2")

        ranked = report.ranked_candidates
        avg_score = sum(r.final_score for r in ranked) / len(ranked) if ranked else 0

        template = Template(HTML_TEMPLATE)
        html = template.render(
            report=report,
            ranked=ranked,
            avg_score=avg_score,
        )

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(html, encoding="utf-8")
        logger.info("HTML report generated: %s", output_path)
        return output_path

    def generate_json(self, report: ShortlistReport, output_path: str | Path) -> Path:
        """Generate a machine-readable JSON report."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Build clean JSON with ranked candidates
        data = {
            "report_id": report.report_id,
            "job_title": report.job_title,
            "generated_at": report.generated_at.isoformat(),
            "model_used": report.model_used,
            "summary": {
                "total_evaluated": report.total_evaluated,
                "shortlisted_count": report.shortlisted_count,
            },
            "candidates": [],
        }
        
        for result in report.ranked_candidates:
            data["candidates"].append({
                "rank": result.rank,
                "candidate_id": result.candidate.candidate_id,
                "name": result.candidate.full_name,
                "current_title": result.candidate.current_title,
                "total_score": result.final_score,
                "decision": result.recommendation.decision,
                "confidence": result.recommendation.confidence,
                "summary": result.recommendation.summary,
                "scores": {
                    "skills_match": result.scores.skills_match.raw_score,
                    "experience_relevance": result.scores.experience_relevance.raw_score,
                    "education_certs": result.scores.education_certs.raw_score,
                    "project_portfolio": result.scores.project_portfolio.raw_score,
                    "communication_quality": result.scores.communication_quality.raw_score,
                },
                "key_strengths": result.recommendation.key_strengths,
                "key_gaps": result.recommendation.key_gaps,
                "hr_override": result.hr_override,
                "flagged_for_review": result.flagged_for_review,
            })
        
        output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        logger.info("JSON report generated: %s", output_path)
        return output_path

    def generate_pdf(self, report: ShortlistReport, output_path: str | Path) -> Path:
        """
        Generate a PDF report via HTML → PDF conversion.
        Falls back to a text summary if PDF libraries unavailable.
        """
        output_path = Path(output_path)
        
        # First generate HTML
        html_path = output_path.with_suffix(".html")
        self.generate_html(report, html_path)
        
        # Try to convert to PDF using weasyprint or similar
        try:
            from weasyprint import HTML
            HTML(filename=str(html_path)).write_pdf(str(output_path))
            logger.info("PDF report generated: %s", output_path)
        except ImportError:
            logger.warning("weasyprint not available — saving HTML instead: %s", html_path)
            return html_path
        
        return output_path

    def generate(
        self,
        report: ShortlistReport,
        output_dir: str | Path,
        format: Literal["html", "json", "pdf", "all"] = "html",
    ) -> dict[str, Path]:
        """Generate report(s) in specified format(s)."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        slug = f"shortlist_{report.job_title.replace(' ', '_').lower()}_{report.report_id}"
        outputs = {}
        
        if format in ("html", "all"):
            outputs["html"] = self.generate_html(report, output_dir / f"{slug}.html")
        if format in ("json", "all"):
            outputs["json"] = self.generate_json(report, output_dir / f"{slug}.json")
        if format in ("pdf", "all"):
            outputs["pdf"] = self.generate_pdf(report, output_dir / f"{slug}.pdf")
        
        return outputs
