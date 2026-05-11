Automated Candidate Evaluation System:

Candidate screening and ranking via AI with Groq + LangGraph.
Transparent, rubric-driven shortlists that enable complete human-in-the-loop decision-making.

Project Overview:
Candidate screening and ranking via AI with Groq + LangGraph.
Transparent, rubric-driven shortlists that enable complete human-in-the-loop decision-making.
Human Resources personnel are prone to screening hundreds of applicants for each open position, causing burnout, inconsistency, and unconscious biases. The AI agent allows the standardisation of evaluations, identification of weaknesses, and the emergence of the best-suited individuals, without losing sight of the human element.

How it works:
Parses a Job Description → pulls out structured data points (skills, experience, etc.)
Ingests resumes (in formats such as PDF, DOCX, and TXT) and LinkedIn descriptions → creates structured candidate profiles
Rates candidates along 5 rubric dimensions through Groq LLM
Ranks candidates based on overall weighted scores
Creates a shortlist (in HTML, JSON, and PDF format)
Allows Human Resources to overwrite decisions with audit logs

---

 Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         HR AI Agent Pipeline                         │
│                                                                       │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────────────┐  │
│  │  JD      │   │ Resume   │   │ Scoring  │   │  Report &        │  │
│  │  Parser  │──▶│ Parser   │──▶│ Engine   │──▶│  Rank            │  │
│  │          │   │ (batch)  │   │ (5-dim)  │   │                  │  │
│  └──────────┘   └──────────┘   └──────────┘   └──────────────────┘  │
│       │               │               │                │              │
│  LLM extract     LLM extract    LLM + Embeddings  HTML/JSON/PDF       │
│  structured      structured     scoring rubric    shortlist report     │
│  requirements    profiles                                              │
│                                                                       │
│  ◄──────────────── Human-in-the-Loop Override ──────────────────────► │
│                    (Streamlit UI or CLI)                               │
└─────────────────────────────────────────────────────────────────────┘
```

Agent Workflow:

Step	Description
1. Data Ingestion	Human Resources uploads JD and resumes or LinkedIn profile
2. Parsing	Groq Large Language Model does parsing for JD requirements
3. Structuring	Agent structuring individual resume/LinkedIn profile
4. Scoring	Rubric scoring by agent with Groq + embedding similarity
5. Candidate Ranking	Sort the candidates based on maximum score
6. Report Generation	Shortlist report generation in PDF/HTML/JSON format
7. Overriding	Human Resources override the score wit
---


📊 Grading Criteria
Aspect	Weight	Low (0)	Standard (5)	High (10)
Skill Alignment	30%	Low overlap	Moderate overlap	High overlap
Relevant Experience	25%	Irrelevant field	Similar field	Same field + seniority
Educational/Certification Standards	15%	Below requirement	Minimum requirement	Minimum + additional certifications
Portfolio	20%	No examples	1-2 examples	Very relevant portfolio
Communication Style	10%	Poor form/Accuracy	Form/Accuracy Moderate	Good form/Accuracy
---

🛠️ Tech Stack & Decision Log
LLM: llama-3.3-70b-versatile via Groq

Why Groq?

Groq was chosen for the following reasons:
Fast inference speeds
Low latency
Free API during prototyping
Structure JSON results
Inexpensive experimentation
Good at doing:
Resume extraction
Candidate screening
Scoring by rubrics
Reasoning explanation generation

Alternative Models:
Model	Reason Not Chosen
Claude Sonnet	Quality but costly API
GPT-4o	Reasoning abilities but costs more

Agent Framework: LangGraph:
Architecture Type
Plan-and-Execute (not ReAct)

Why LangGraph?
The HR process is deterministic and linear:
JD extraction
Profile parsing
Candidate scoring
Candidate ranking
Generating reports

LangGraph offers:
Type-safe state management
Clean node transitions
Easy debugging
Human-in-the-loop capability

Embedding Generation Model:
Why?
Inference locally
No cost API
Quick semantic similarity searching
Can be used to validate overlapping skills
Resume Parsing
Libraries Used
pdfplumber
python-docx
Why?

Capable of handling:

Complicated PDF layouts
DOCX resume parsing
Text extraction
LinkedIn profile text parsing
Frontend Interface
Framework

Streamlit

Why?
Faster UI development
File uploading native support
Live dashboard interface
Stateful session management
🔗 LinkedIn Profile Evaluation

This tool has LinkedIn profile evaluation capability that doesn't require resume uploads.

Capabilities
Paste your LinkedIn profile directly
Evaluate multiple LinkedIn profiles at once
Combine resumes with LinkedIn profiles
AI-driven candidate ranking
Multiple LinkedIn Profiles




Security & Risk Mitigation:

### Technical Disclosures

| Disclosure | Detail |
|-----------|--------|
| LLM Chosen | `claude-sonnet-4-20250514` (Anthropic). Chosen for structured output reliability, strong reasoning, competitive cost. |
| Agent Framework | Custom LangGraph pipeline (plan-and-execute). See architecture diagram above. |
| Prompt Design | System prompts enforce JSON-only output, explicit anti-hallucination rules, and bias-prevention instructions. See `src/parsers/` and `src/scoring/scorer.py`. |
| Security Mitigations | See table below |

### Security Risk Mitigations

| Risk | Description | Mitigation |
|------|-------------|------------|
| **Prompt Injection** | Malicious resume content manipulating LLM behaviour | Structured output schemas (Pydantic), output parsers with validation, max token limits, system prompt hardening |
| **Data Privacy / PII** | Resume/email data contains sensitive personal info | Local processing, API key env vars, no plaintext PII in prompts beyond scoring necessity, no persistent logging of candidate data |
| **API Key Exposure** | LLM API keys leaked in code or logs | `.env` + `python-dotenv`, `.env` in `.gitignore`, `.env.example` has no real keys, secrets manager recommended for production |
| **Hallucination Risk** | LLM generating false scores or wrong justifications | Pydantic validation on all outputs, structured JSON mode, score bounds checking (0-10), `max_retries=2` with re-prompting |
| **Unauthorised Access** | Anyone triggering the agent endpoint | In production: API key / OAuth on any exposed endpoint, rate limiting (see deployment guide) |
| **Bias Risk** | Unfair scoring based on name/gender/nationality | System prompts explicitly forbid protected characteristic scoring; rubric is skills/experience-based only |
| **Audit Trail** | No record of HR overrides | Immutable JSONL audit log for every override (`logs/overrides.jsonl`), includes timestamp, user, reason |

### Key Security Implementation Points

```python
# API key management — never hardcode
load_dotenv()
client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from environment

# Anti-bias prompt instruction (from scorer.py)
"Do NOT penalise for gender, name, nationality, age, or any protected characteristic."

# Pydantic validation catches LLM hallucinations
scores = RubricScores(**data)  # raises ValidationError if scores out of 0-10 range

# Immutable audit log for overrides
with open(self.override_log_path, "a") as f:
    f.write(log_entry.model_dump_json() + "\n")  # append-only
```

---

 Setup & Installation:

```bash
# 1. Clone the repo
git clone https://github.com/yourusername/hr-ai-agent
cd hr-ai-agent

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY

# 4a. Run the Streamlit UI
streamlit run app.py

# 4b. OR run via CLI
python run_agent.py \
    --jd sample_data/jd_ml_engineer.txt \
    --resumes sample_data/ \
    --output outputs/ \
    --format html
```

### Cost Optimisation (Development)

Enable SQLite caching to avoid redundant API calls:

```bash
# In .env:
ENABLE_LLM_CACHE=true
```

This uses LangChain's SQLite cache — identical prompts return cached responses, saving significant API cost during iterative testing.

---

## 🖥️ Running the UI

```bash
streamlit run app.py
```

Navigate to `http://localhost:8501`

1. Enter your Anthropic API key (or set in `.env`)
2. Paste or upload a Job Description
3. Upload one or more resumes (PDF, DOCX, JSON, TXT)
4. Click **Evaluate Candidates**
5. Review the ranked shortlist
6. Use the override controls to adjust any decisions
7. Download the report (HTML or JSON)

---

## Testing

The `sample_data/` directory contains:

| File | Expected Result |
|------|----------------|
| `jd_ml_engineer.txt` | Senior ML Engineer job description |
| `resume_1_strong_match.txt` | Priya Sharma — Strong hire (7-8/10) |
| `resume_2_partial_match.txt` | James Okafor — Maybe (4-5/10) |
| `resume_3_good_match.txt` | Amir Hassan — Hire (6-7/10) |
| `resume_4_no_match.txt` | Sophie Chen — No hire (2-3/10) |
| `resume_5_excellent_match.txt` | Marcus Albrecht — Strong hire (8-9/10) |

Run the full test batch:

```bash
python run_agent.py \
    --jd sample_data/jd_ml_engineer.txt \
    --resumes sample_data/ \
    --format html \
    --verbose
```

---

## 📁 Project Structure

```
hr-ai-agent/
├── app.py                    # Streamlit UI
├── run_agent.py              # CLI runner
├── requirements.txt
├── .env.example              # Environment template (commit this)
├── .env                      # Your actual keys (DO NOT COMMIT)
├── .gitignore
├── README.md
├── src/
│   ├── models.py             # Pydantic data models
│   ├── agents/
│   │   └── hr_agent.py       # Main orchestrator + HITL override
│   ├── parsers/
│   │   ├── jd_parser.py      # Job description parser
│   │   └── resume_parser.py  # Multi-format resume parser
│   ├── scoring/
│   │   └── scorer.py         # 5-dimension rubric scoring engine
│   └── utils/
│       └── report_generator.py  # HTML/JSON/PDF report generation
├── sample_data/              # Test JDs and resumes
├── outputs/                  # Generated reports (gitignored)
├── logs/                     # Override audit logs (gitignored)
└── cache/                    # LLM response cache (gitignored)
```

---

## 🔮 Observability (Bonus)

To enable LangSmith tracing for full prompt/response visibility:

```bash
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_key
LANGCHAIN_PROJECT=hr-ai-agent
```

---

##  Limitations & Responsible AI Notes

- AI scores are **recommendations**, not decisions. Always apply human judgement before final hire/no-hire decisions.
- The system scores candidates based on stated evidence only — it cannot verify claims.
- Confidence scores indicate how certain the model is; low confidence candidates should receive extra human review.
- The scoring rubric is objective but imperfect — edge cases should be handled via the override mechanism.

---

*Generated by HR AI Agent · Model: claude-sonnet-4-20250514*
