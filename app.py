"""
app.py — Streamlit HR Agent UI

Full-featured web interface for the HR AI Agent with:
- JD upload or paste
- Multi-resume upload
- Real-time progress tracking
- Interactive results table
- Human-in-the-loop override controls
- Report download (HTML/JSON)
"""
from dotenv import load_dotenv
load_dotenv()

import os
import sys
import json
import tempfile
import logging
from pathlib import Path
from datetime import datetime

import streamlit as st


load_dotenv()

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).parent))

from src.agents.hr_agent import HRAgent
from src.utils.report_generator import ReportGenerator
from src.models import ShortlistReport

# ── Logging ──────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── Page Config ───────────────────────────────────────────────────

st.set_page_config(
    page_title="HR AI Agent",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────

st.markdown("""
<style>
  .main .block-container { padding-top: 2rem; }

  .stMetric { 
      background: #f8f9fa; 
      border-radius: 12px; 
      padding: 16px; 
  }

  div[data-testid="metric-container"] { 
      background: #f8f9fa; 
      border-radius: 8px; 
      padding: 12px; 
  }

  div[data-testid="stMetricValue"] {
      color: black !important;
  }

  div[data-testid="stMetricLabel"] {
      color: black !important;
  }

  .score-pill { 
      display: inline-block; 
      padding: 4px 12px; 
      border-radius: 12px; 
      font-size: 12px; 
      font-weight: 600; 
  }

  .strong_hire { background: #d1fae5; color: #065f46; }
  .hire { background: #dbeafe; color: #1e40af; }
  .maybe { background: #fef3c7; color: #92400e; }
  .no_hire { background: #fee2e2; color: #991b1b; }

  .override-badge { 
      background: #fef9c3; 
      color: #854d0e; 
      border: 1px solid #fde68a;
      padding: 2px 8px; 
      border-radius: 8px; 
      font-size: 11px; 
  }

  .flag-badge { 
      background: #fff7ed; 
      color: #9a3412; 
      border: 1px solid #fed7aa;
      padding: 2px 8px; 
      border-radius: 8px; 
      font-size: 11px; 
  }

</style>
""", unsafe_allow_html=True)

# ── Session State ─────────────────────────────────────────────────

def init_state():
    defaults = {
        "report": None,
        "agent": None,
        "report_generator": ReportGenerator(),
        "running": False,
        "step_log": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ── Sidebar ───────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=64)
    st.title("HR AI Agent")
    st.caption("Automated candidate evaluation")
    
    st.divider()
    
    st.subheader("⚙️ Configuration")
    
    api_key = st.text_input(
        "Groq API Key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Get your key from Google AI Studio",
    )
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
    
    model = st.selectbox(
    "LLM Model",
    ["llama-3.3-70b-versatile"],
    help="Llama 3.3 70B via Groq.",
    )
    
    enable_embeddings = st.toggle(
        "Semantic Embeddings",
        value=True,
        help="Use sentence-transformers for skills similarity boost",
    )
    
    st.divider()
    st.caption("🔒 Security: API keys stored in memory only. Resume data never logged to LLM prompts in plaintext beyond what's needed for scoring.")
    
    if st.session_state.report:
        st.divider()
        st.subheader("📥 Download Reports")
        
        report = st.session_state.report
        gen = st.session_state.report_generator
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # HTML download
            html_path = gen.generate_html(report, Path(tmpdir) / "report.html")
            st.download_button(
                "📄 Download HTML Report",
                data=html_path.read_bytes(),
                file_name=f"shortlist_{report.report_id}.html",
                mime="text/html",
                use_container_width=True,
            )
            
            # JSON download
            json_path = gen.generate_json(report, Path(tmpdir) / "report.json")
            st.download_button(
                "📋 Download JSON Report",
                data=json_path.read_bytes(),
                file_name=f"shortlist_{report.report_id}.json",
                mime="application/json",
                use_container_width=True,
            )


# ── Main Content ──────────────────────────────────────────────────

st.title("🎯 HR AI Candidate Evaluator")
st.caption("Upload a Job Description and resumes to get an AI-powered ranked shortlist.")

# ── Input Section ─────────────────────────────────────────────────

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("📋 Job Description")
    
    jd_input_method = st.radio(
        "Input method",
        ["Paste text", "Upload file"],
        horizontal=True,
        label_visibility="collapsed",
    )
    
    jd_text = None
    jd_file = None
    
    if jd_input_method == "Paste text":
        jd_text = st.text_area(
            "Paste your Job Description here",
            height=280,
            placeholder="Paste the full job description including skills, requirements, responsibilities...",
        )
    else:
        uploaded_jd = st.file_uploader(
            "Upload JD (.txt or .md)",
            type=["txt", "md"],
            label_visibility="collapsed",
        )
        if uploaded_jd:
            jd_text = uploaded_jd.read().decode("utf-8")
            st.success(f"✅ Loaded: {uploaded_jd.name}")
            with st.expander("Preview JD"):
                st.text(jd_text[:500] + "..." if len(jd_text) > 500 else jd_text)

with col2:
    st.subheader("📄 Resumes")
    
    uploaded_resumes = st.file_uploader(
        "Upload resumes (PDF, DOCX, or LinkedIn JSON)",
        type=["pdf", "docx", "json", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    
    if uploaded_resumes:
        st.success(f"✅ {len(uploaded_resumes)} resume(s) uploaded")

        for r in uploaded_resumes:
            ext = Path(r.name).suffix

            icon = {
                "pdf": "📕",
                "docx": "📘",
                "json": "🔗",
                "txt": "📝"
            }.get(ext[1:], "📄")

            st.caption(f"{icon} {r.name} ({r.size // 1024}KB)")


# ── LinkedIn Profile Input ─────────────────────────────────────

# ── LinkedIn Profile Input ─────────────────────────────────────

linkedin_profiles = []

st.subheader("🔗 LinkedIn Profile Evaluation")

linkedin_text = st.text_area(
    "Paste One or More LinkedIn Profiles",
    height=350,
    placeholder="""
Paste multiple LinkedIn profiles.

Separate each profile using:

=====PROFILE=====

Example:

Name: John Doe
Headline: ML Engineer
Skills: Python, AWS

=====PROFILE=====

Name: Jane Smith
Headline: Data Scientist
Skills: SQL, NLP
""",
)

linkedin_profiles = []

if linkedin_text.strip():

    linkedin_profiles = [
        p.strip()
        for p in linkedin_text.split("=====PROFILE=====")
        if p.strip()
    ]

    st.success(
        f"✅ {len(linkedin_profiles)} LinkedIn profile(s) added"
    )
# ── Run Button ────────────────────────────────────────────────────

st.divider()

can_run = bool(jd_text or jd_file) and bool(api_key) and (
    bool(uploaded_resumes) or bool(linkedin_profiles)
)

if st.button(
    "🚀 Evaluate Candidates",
    type="primary",
    disabled=not can_run or st.session_state.running,
    use_container_width=True,
):

    st.session_state.running = True
    st.session_state.report = None

    progress_container = st.container()

    with progress_container:
        progress_bar = st.progress(0)
        status_text = st.empty()
        log_container = st.empty()

    try:

        # Save uploaded files to temp dir
        with tempfile.TemporaryDirectory() as tmpdir:

            resume_paths = []

            # Save uploaded resumes
            for uploaded_file in uploaded_resumes:

                dest = Path(tmpdir) / uploaded_file.name

                dest.write_bytes(uploaded_file.read())

                resume_paths.append(str(dest))

            # Add pasted LinkedIn profile as temporary TXT file
            # Add LinkedIn profiles as temporary TXT files

            for idx, profile_text in enumerate(linkedin_profiles):

                linkedin_dest = Path(tmpdir) / f"linkedin_profile_{idx}.txt"

                linkedin_dest.write_text(
                    profile_text,
                    encoding="utf-8"
                )

                resume_paths.append(str(linkedin_dest))
                print("ADDED:", linkedin_dest)
            print("FINAL RESUME PATHS:")
            print(resume_paths)
            print("TOTAL:", len(resume_paths))

            progress_bar.progress(10)
            status_text.info("🔧 Initialising HR Agent...")

            agent = HRAgent(
                model=model,
                enable_embeddings=enable_embeddings,
                output_dir="./outputs",
            )

            st.session_state.agent = agent

            progress_bar.progress(20)
            status_text.info("📋 Parsing Job Description...")

            progress_bar.progress(30)
            status_text.info("📄 Parsing resumes and LinkedIn profiles...")

            # Run full pipeline
            report = agent.run(
                jd_text=jd_text,
                resume_files=resume_paths,
            )

            progress_bar.progress(80)
            status_text.info("📊 Scoring & ranking candidates...")

            progress_bar.progress(95)
            status_text.info("✍️ Generating report...")

            st.session_state.report = report

            progress_bar.progress(100)

            status_text.success(
                f"✅ Done! Evaluated {report.total_evaluated} candidates. "
                f"{report.shortlisted_count} shortlisted."
            )

    except Exception as e:

        status_text.error(f"❌ Error: {e}")

        logger.exception("Pipeline error")

    finally:

        st.session_state.running = False

    st.rerun()


# ── Results Display ───────────────────────────────────────────────

if st.session_state.report:
    report: ShortlistReport = st.session_state.report
    agent: HRAgent = st.session_state.agent
    ranked = report.ranked_candidates
    
    st.divider()
    st.subheader("📊 Evaluation Results")
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    avg_score = sum(r.final_score for r in ranked) / len(ranked) if ranked else 0
    top_score = ranked[0].final_score if ranked else 0
    
    with col1:
        st.metric(
            label="👥 Total Candidates Evaluated",
            value=report.total_evaluated,
            help="Total number of resumes successfully parsed and evaluated."
        )
    with col2:
        st.metric(
            label="📋 Shortlisted Candidates",
            value=report.shortlisted_count,
            help="Candidates marked as Strong Hire, Hire, or Maybe."
        )
    with col3:
        st.metric(
            label="🏆 Highest Candidate Score",
            value=f"{top_score:.1f}/10",
            help="Top overall weighted score among all evaluated candidates."
        )
    with col4:
        st.metric(
            label="📊 Average Candidate Score",
            value=f"{avg_score:.1f}/10",
            help="Average weighted score across all evaluated candidates."
        )

    # Decision filter
    decision_filter = st.multiselect(
        "Filter by decision",
        ["strong_hire", "hire", "maybe", "no_hire"],
        default=["strong_hire", "hire", "maybe", "no_hire"],
        format_func=lambda x: x.replace("_", " ").title(),
    )
    
    filtered = [r for r in ranked if r.recommendation.decision in decision_filter]
    
    # Candidate cards
    for result in filtered:
        decision_class = result.recommendation.decision
        decision_emoji = {"strong_hire": "⭐", "hire": "✅", "maybe": "🤔", "no_hire": "❌"}[decision_class]
        
        with st.expander(
            f"#{result.rank} {decision_emoji} {result.candidate.full_name} — "
            f"{result.final_score:.1f}/10 · {result.recommendation.decision.replace('_', ' ').upper()}"
            + (" 🚩" if result.flagged_for_review else "")
            + (" ⚠️ OVERRIDDEN" if result.hr_override else ""),
            expanded=result.rank <= 3,
        ):
            col_left, col_right = st.columns([3, 2])
            
            with col_left:
                st.caption(f"**{result.candidate.current_title}** · {result.candidate.total_experience_years} years experience")
                st.caption(f"Source: {result.candidate.source_file}")
                st.write(f"**Summary:** {result.recommendation.summary}")
                
                # Override/Flag info
                if result.hr_override:
                    st.warning(f"⚠️ **Override by {result.hr_override_by}:** {result.hr_override_reason}")
                if result.flagged_for_review:
                    st.info(f"🚩 **Flagged:** {result.flag_reason}")
            
            with col_right:
                # Rubric scores
                st.write("**Rubric Scores:**")
                dims = [
                    ("Skills Match", result.scores.skills_match, "30%"),
                    ("Experience", result.scores.experience_relevance, "25%"),
                    ("Education", result.scores.education_certs, "15%"),
                    ("Portfolio", result.scores.project_portfolio, "20%"),
                    ("Communication", result.scores.communication_quality, "10%"),
                ]
                for name, dim, weight in dims:
                    score_pct = dim.raw_score / 10
                    color = "#06d6a0" if dim.raw_score >= 7 else "#4361ee" if dim.raw_score >= 4 else "#ef233c"
                    st.progress(score_pct, text=f"{name} ({weight}): {dim.raw_score}/10")
            
            # Detailed breakdown
            with st.container():
                tab1, tab2 = st.tabs(["📊 Score Details", "🔧 HR Override"])
                
                with tab1:
                    for name, dim, weight in dims:
                        with st.expander(f"{name} — {dim.raw_score}/10"):
                            st.write(f"**Justification:** {dim.justification}")
                            if dim.evidence:
                                st.write("**Evidence:**")
                                for ev in dim.evidence:
                                    st.caption(f"• {ev}")
                
                with tab2:
                    st.caption("Use this to adjust the AI's decision. All overrides are logged with reason.")
                    
                    col_o1, col_o2 = st.columns([1, 2])
                    with col_o1:
                        new_decision = st.selectbox(
                            "New Decision",
                            ["strong_hire", "hire", "maybe", "no_hire"],
                            key=f"decision_{result.candidate.candidate_id}",
                            format_func=lambda x: x.replace("_", " ").title(),
                        )
                    with col_o2:
                        override_reason = st.text_input(
                            "Reason (required)",
                            key=f"reason_{result.candidate.candidate_id}",
                            placeholder="e.g. Candidate has 2 additional years in exactly this domain",
                        )
                    
                    col_b1, col_b2 = st.columns(2)
                    with col_b1:
                        if st.button(
                            "Apply Override",
                            key=f"override_{result.candidate.candidate_id}",
                            disabled=not override_reason,
                        ):
                            agent.override_candidate_score(
                                report=report,
                                candidate_id=result.candidate.candidate_id,
                                new_decision=new_decision,
                                reason=override_reason,
                                hr_user="hr_reviewer",
                            )
                            st.success("Override applied and logged!")
                            st.rerun()
                    
                    with col_b2:
                        flag_reason = st.text_input(
                            "Flag reason",
                            key=f"flag_reason_{result.candidate.candidate_id}",
                            placeholder="Flag for second opinion...",
                        )
                        if st.button(
                            "🚩 Flag for Review",
                            key=f"flag_{result.candidate.candidate_id}",
                            disabled=not flag_reason,
                        ):
                            agent.flag_for_review(
                                report=report,
                                candidate_id=result.candidate.candidate_id,
                                reason=flag_reason,
                            )
                            st.success("Flagged!")
                            st.rerun()


# ── Empty State ───────────────────────────────────────────────────

elif not st.session_state.running:
    st.info(
        "👆 Upload a Job Description and at least one resume, then click **Evaluate Candidates** to begin."
    )
    
    with st.expander("📖 How it works"):
        st.markdown("""
        **Agent Flow:**
        1. **Parse JD** — Claude extracts skills, requirements, and expectations
        2. **Parse Resumes** — Each PDF/DOCX is converted and structured
        3. **Score** — Each candidate is scored on 5 dimensions (Skills, Experience, Education, Portfolio, Communication)
        4. **Rank** — Candidates sorted by weighted total score
        5. **Report** — Full breakdown with hire/no-hire recommendation
        6. **Override** — HR can adjust any score with a logged reason
        
        **Scoring Rubric:**
        | Dimension | Weight | 0 (Poor) | 5 (Average) | 10 (Excellent) |
        |-----------|--------|----------|-------------|----------------|
        | Skills Match | 30% | <30% overlap | 50-70% overlap | >85% overlap |
        | Experience | 25% | Unrelated domain | Adjacent domain | Exact domain + seniority |
        | Education & Certs | 15% | Below minimum | Meets minimum | Exceeds + extra certs |
        | Portfolio | 20% | No evidence | 1-2 generic projects | Strong relevant portfolio |
        | Communication | 10% | Poor structure | Adequate clarity | Crisp, structured, impactful |
        """)

