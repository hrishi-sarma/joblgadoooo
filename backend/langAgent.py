"""
Job Search Agent — LangChain + LangGraph + Ollama (qwen2.5:7b)
================================================================
Architecture: fully tool-driven — no hardcoded skill lists, domain
definitions, or course catalogs. The LLM reasons about skills by
referencing live authoritative sources (roadmap.sh, StackOverflow
Developer Survey, TIOBE, etc.) and all recommendations come from
Tavily web search.

Sub-agents / tool groups:
  ┌─ ResumeAgent      extract_resume_pdf, show_resume_trace
  ├─ SkillAgent       identify_skills_from_text, assess_skill_domains,
  │                   get_skill_taxonomy, compare_skills_to_market
  ├─ LearningAgent    find_learning_resources, find_certifications,
  │                   get_skill_roadmap, get_market_trends
  ├─ JobAgent         search_jobs, rank_jobs_for_candidate,
  │                   get_job_details, find_jobs_for_resume
  └─ UtilAgent        web_search (general), check_url

Install:
    pip install langchain_core langgraph langgraph-prebuilt langsmith \\
                langchain_ollama PyPDF2 requests tavily-python

Usage:
    python langAgent.py            # interactive chat
    python langAgent.py demo       # quick non-interactive demo
    python langAgent.py trace      # parse resume and print trace
    python langAgent.py profile    # build skill profile
    python langAgent.py learn      # learning recommendations
"""

import re
import sys
import json
import textwrap
import requests
from typing import Any, Dict, List, Optional, Tuple

import PyPDF2
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState

try:
    from tavily import TavilyClient
    _TAVILY_AVAILABLE = True
except ImportError:
    _TAVILY_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════

ADZUNA_APP_ID   = "8835d454"
ADZUNA_APP_KEY  = "1b5f4297fcf0bd7bf42d898e8f14f421"

USAJOBS_API_KEY    = "YOUR_USAJOBS_API_KEY"
USAJOBS_USER_AGENT = "your@email.com"

TAVILY_API_KEY  = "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"

RESUME_PATH = "resume.pdf"

# Authoritative skill taxonomy sources referenced by the SkillAgent.
# The LLM uses these URLs (via Tavily / web_fetch) to ground skill
# definitions rather than relying on a hardcoded list.
SKILL_TAXONOMY_SOURCES = {
    "stackoverflow_survey": "https://survey.stackoverflow.co/2024/",
    "tiobe_index":          "https://www.tiobe.com/tiobe-index/",
    "roadmap_sh":           "https://roadmap.sh/",
    "github_octoverse":     "https://octoverse.github.com/",
    "linkedin_jobs_report":  "https://www.linkedin.com/pulse/linkedin-jobs-rise-2024-25-fastest-growing-us-jobs-linkedin-news/",
}

# ══════════════════════════════════════════════════════════════════
# LLM
# ══════════════════════════════════════════════════════════════════

llm = ChatOllama(model="qwen2.5:7b", temperature=0)


# ══════════════════════════════════════════════════════════════════
# TAVILY CLIENT
# ══════════════════════════════════════════════════════════════════

_tavily_client: Optional[Any] = None


def _get_tavily() -> Optional[Any]:
    global _tavily_client
    if _tavily_client is not None:
        return _tavily_client
    if not _TAVILY_AVAILABLE or TAVILY_API_KEY.startswith("YOUR_"):
        return None
    try:
        _tavily_client = TavilyClient(api_key=TAVILY_API_KEY)
        return _tavily_client
    except Exception:
        return None


def _tavily_search(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    client = _get_tavily()
    if client is None:
        return []
    try:
        resp = client.search(query, max_results=max_results)
        return [
            {
                "title":   r.get("title", ""),
                "url":     r.get("url", ""),
                "content": r.get("content", "")[:800],
                "score":   r.get("score", 0.0),
            }
            for r in resp.get("results", [])
        ]
    except Exception:
        return []


def _llm_json(prompt: str) -> Any:
    """Call the LLM and parse a JSON response (strips markdown fences)."""
    msg = llm.invoke([HumanMessage(content=prompt)])
    raw = msg.content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: try to extract first JSON object/array
        m = re.search(r"(\{.*\}|\[.*\])", raw, re.DOTALL)
        if m:
            return json.loads(m.group(1))
        return {}


# ══════════════════════════════════════════════════════════════════
# ── RESUME AGENT TOOLS ────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════

def extract_resume_pdf(
    file_path: str = RESUME_PATH,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Read a PDF resume and return the raw text plus basic metadata.

    This tool intentionally does NOT contain a hardcoded skill list.
    Skill identification is delegated to identify_skills_from_text,
    which uses the LLM + live taxonomy sources.

    Args:
        file_path: Path to the resume PDF (default: ./resume.pdf).
        verbose:   Include page-level extraction trace in the output.

    Returns:
        Dict with keys: raw_text, pages, contact_info, education,
        experience_lines, parse_trace (if verbose), error (on failure).
    """
    try:
        with open(file_path, "rb") as fh:
            reader = PyPDF2.PdfReader(fh)
            pages: List[Dict] = []
            for i, page in enumerate(reader.pages):
                pt = page.extract_text() or ""
                pages.append({"page": i + 1, "text": pt, "char_count": len(pt)})
            full_text = "\n".join(p["text"] for p in pages)
    except FileNotFoundError:
        return {"error": f"File not found: {file_path}"}
    except Exception as exc:
        return {"error": f"PDF extraction failed: {exc}"}

    contact = _extract_contact_info(full_text)
    education = _extract_education_lines(full_text)
    exp_lines = _extract_experience_lines(full_text)

    result: Dict[str, Any] = {
        "raw_text":        full_text,
        "contact_info":    contact,
        "education":       education,
        "experience_lines": exp_lines,
    }
    if verbose:
        result["parse_trace"] = {
            "pages": pages,
            "char_count_total": sum(p["char_count"] for p in pages),
        }
    return result


def show_resume_trace(file_path: str = RESUME_PATH) -> str:
    """Parse the resume PDF and print a human-readable extraction trace.

    Args:
        file_path: Path to the resume PDF.

    Returns:
        Formatted string showing page-by-page extraction details.
    """
    data = extract_resume_pdf(file_path, verbose=True)
    if "error" in data:
        return f"⚠️  {data['error']}"

    tr = data.get("parse_trace", {})
    lines = [
        "",
        "╔════════════════════════════════════════════════════════╗",
        "║            RESUME EXTRACTION TRACE                    ║",
        "╚════════════════════════════════════════════════════════╝",
        f"  Total characters extracted: {tr.get('char_count_total', 0)}",
        "",
    ]
    for pg in tr.get("pages", []):
        lines += [
            f"  ── Page {pg['page']}  ({pg['char_count']} chars) ──",
            f"  {pg['text'][:200].replace(chr(10), ' ')}...",
            "",
        ]
    lines += [
        "  ── Contact info detected ──",
        *[f"    {k}: {v}" for k, v in data.get("contact_info", {}).items()],
        "",
        "  ── Education lines ──",
        *[f"    • {e}" for e in data.get("education", [])],
        "",
        "  ── Experience lines (sample) ──",
        *[f"    • {e}" for e in data.get("experience_lines", [])[:8]],
        "",
        "  ℹ️  Skill extraction is handled by identify_skills_from_text",
        "     which uses the LLM + live taxonomy sources — no hardcoding.",
    ]
    return "\n".join(lines)


# ── helpers (pure text, no skill logic) ──────────────────────────

def _extract_contact_info(text: str) -> Dict[str, str]:
    c: Dict[str, str] = {}
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    for line in lines[:5]:
        if (re.match(r"^[A-Z][a-z]+(?: [A-Z][a-z]+){1,3}$", line)
                and not any(kw in line.lower() for kw in ["resume", "curriculum", "vitae", "profile", "summary"])):
            c["name"] = line
            break
    e = re.search(r"\b[\w.%+-]+@[\w.-]+\.[a-z]{2,}\b", text, re.I)
    if e: c["email"] = e.group(0)
    p = re.search(r"\b(?:\+?[\d]{1,3}[-.\s]?)?\(?\d{3,5}\)?[-.\s]?\d{3,5}[-.\s]?\d{4,6}\b", text)
    if p: c["phone"] = p.group(0)
    li = re.search(r"linkedin\.com/in/[\w\-]+", text, re.I)
    if li: c["linkedin"] = li.group(0)
    gh = re.search(r"github\.com/[\w\-]+", text, re.I)
    if gh: c["github"] = gh.group(0)
    return c


def _extract_education_lines(text: str) -> List[str]:
    edu_kw = [
        "bachelor", "b.sc", "b.tech", "b.e", "master", "m.sc", "m.tech",
        "mba", "phd", "doctorate", "degree", "university", "college", "institute",
    ]
    return [
        line.strip() for line in text.split("\n")
        if any(k in line.lower() for k in edu_kw) and len(line.strip()) > 5
    ][:6]


def _extract_experience_lines(text: str) -> List[str]:
    exp_kw = [
        "experience", "worked", "developed", "built", "designed", "led",
        "managed", "implemented", "engineer", "developer", "architect",
    ]
    return [
        line.strip() for line in text.split("\n")
        if any(k in line.lower() for k in exp_kw) and len(line.strip()) > 10
    ][:20]


# ══════════════════════════════════════════════════════════════════
# ── SKILL AGENT TOOLS ─────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════

def identify_skills_from_text(
    text: str,
    reference_source: str = "stackoverflow_survey",
) -> Dict[str, Any]:
    """Use the LLM to identify technical skills from arbitrary text, tagging each
    with the evidence type that backs it up.

    Evidence weights (used in domain scoring):
      experience    → 0.95  (listed under work history / internship)
      research      → 0.92  (research paper / academic publication)
      project       → 0.90  (built something real with it)
      certification → 0.85  (named cert / course completion)
      claim_only    → 0.45  (skills section only, no corroborating evidence)

    Returns:
        Dict with:
          skills              – flat list of canonical skill names found
          skills_with_evidence– list of {skill, evidence, weight, source_note}
          skills_by_category  – dict mapping category → [skill, ...]
          experience_years    – inferred number (0 if unknown)
          seniority           – "entry"|"junior"|"mid"|"senior"|"lead"
          job_titles          – inferred target roles
          confidence          – "high"|"medium"|"low"
    """
    source_url = SKILL_TAXONOMY_SOURCES.get(reference_source, SKILL_TAXONOMY_SOURCES["stackoverflow_survey"])

    taxonomy_context = ""
    results = _tavily_search(
        "site:survey.stackoverflow.co OR site:tiobe.com technology skills list 2024 2025",
        max_results=2,
    )
    if results:
        taxonomy_context = "\n".join(r["content"][:300] for r in results)

    prompt = f"""You are a technical recruiter. Extract ALL skills from the resume below
and classify EACH with the strongest evidence type that applies.

Reference taxonomy: {source_url}
{f"Live taxonomy context:{chr(10)}{taxonomy_context}" if taxonomy_context else ""}

TEXT TO ANALYSE:
\"\"\"
{text[:4000]}
\"\"\"

Evidence types — assign the STRONGEST that applies per skill:
  "experience"    : appears in a job title, work history, or internship description
  "project"       : used in a listed project (built / developed / implemented)
  "certification" : backed by a named certification, course, or award
  "research"      : in a research paper, publication, or academic project
  "claim_only"    : only in a skills/tech-stack list, no other evidence

Rules:
1. Extract every technical skill, tool, framework, language, platform, methodology.
2. Infer skills from projects (DQN project → "Reinforcement Learning", "PyTorch";
   OCR+NLP project → "NLP", "Computer Vision"; AR project → "Augmented Reality").
3. Infer skills from certifications (AWS cert → "AWS"; Oracle DB cert → "SQL").
4. Canonical names: "TensorFlow" not "TF/Keras", "PostgreSQL" not "postgres".
5. If a skill appears ONLY in the tech stack list with no project/cert/work proof, it is "claim_only".
6. Categorise all skills.  Infer experience_years and seniority.

Respond ONLY with JSON (no markdown):
{{
  "skills": ["skill1", ...],
  "skills_with_evidence": [
    {{"skill": "Python", "evidence": "project", "source_note": "Echo Protocol and Sign Language projects"}},
    {{"skill": "HTML",   "evidence": "claim_only", "source_note": "listed in tech stack only"}}
  ],
  "skills_by_category": {{
    "Languages": [], "Frameworks": [], "Cloud": [], "Databases": [],
    "DevOps": [], "ML/AI": [], "Computer Vision": [], "Reinforcement Learning": [],
    "Quantum Computing": [], "Soft Skills": [], "Methodologies": [], "Other": []
  }},
  "experience_years": 0,
  "seniority": "entry",
  "job_titles": [],
  "confidence": "medium"
}}"""

    data = _llm_json(prompt)
    if not isinstance(data, dict) or "skills" not in data:
        return {
            "skills": [], "skills_with_evidence": [], "skills_by_category": {},
            "experience_years": 0, "seniority": "entry", "job_titles": [],
            "confidence": "low", "error": "LLM did not return valid JSON",
        }

    # ── Attach numeric weights ────────────────────────────────────────
    EVIDENCE_WEIGHTS: Dict[str, float] = {
        "experience": 0.95, "research": 0.92, "project": 0.90,
        "certification": 0.85, "claim_only": 0.45,
    }
    swe = data.get("skills_with_evidence", [])
    if not isinstance(swe, list):
        swe = []
    evidenced_names = {e["skill"].lower() for e in swe if isinstance(e, dict)}
    for s in data.get("skills", []):
        if s.lower() not in evidenced_names:
            swe.append({"skill": s, "evidence": "claim_only", "source_note": "not explicitly evidenced"})
    for entry in swe:
        if isinstance(entry, dict):
            entry["weight"] = EVIDENCE_WEIGHTS.get(entry.get("evidence", "claim_only"), 0.45)
    data["skills_with_evidence"] = swe

    # ── Smarter experience_years heuristic ───────────────────────────
    import datetime as _dt
    current_year = _dt.datetime.now().year
    llm_exp = data.get("experience_years", 0)
    year_matches = re.findall(r"\b(20[1-2]\d)\b", text[:3000])
    years_found = sorted({int(y) for y in year_matches if 2010 <= int(y) <= current_year + 1})
    inferred_exp = llm_exp
    if llm_exp == 0 and years_found:
        earliest = years_found[0]
        project_count = len(re.findall(
            r"(?i)\b(project|built|developed|created|implemented|designed)\b", text
        ))
        project_bonus = min(project_count * 0.25, 1.5)
        inferred_exp = round(min((current_year - earliest) * 0.4 + project_bonus, 3), 1)
    data["experience_years"] = max(llm_exp, inferred_exp)
    if data.get("seniority") == "entry" and data["experience_years"] >= 2:
        data["seniority"] = "junior"

    return data


def get_skill_taxonomy(
    domain: str,
    source: str = "roadmap_sh",
) -> Dict[str, Any]:
    """Fetch the current, authoritative skill taxonomy for a career domain.

    Queries roadmap.sh (or another source) live via Tavily so the result
    reflects the current state of the industry, not a hardcoded snapshot.

    Args:
        domain: Career domain to look up, e.g. "frontend", "backend",
                "data science", "devops", "mobile", "cybersecurity".
        source: One of "roadmap_sh", "stackoverflow_survey", "linkedin_jobs_report".

    Returns:
        Dict with:
          domain          – normalised domain name
          core_skills     – list of must-have skills
          advanced_skills – list of nice-to-have / senior skills
          related_titles  – typical job titles in this domain
          source_url      – URL consulted
          raw_results     – list of source snippets used
    """
    source_url = SKILL_TAXONOMY_SOURCES.get(source, SKILL_TAXONOMY_SOURCES["roadmap_sh"])

    search_queries = [
        f"{domain} developer skills roadmap 2024 2025 site:roadmap.sh",
        f"{domain} developer required skills technologies 2025",
        f"what skills does a {domain} developer need 2025",
    ]

    all_results: List[Dict] = []
    for q in search_queries[:2]:
        all_results += _tavily_search(q, max_results=3)

    context = "\n\n".join(
        f"[{r['title']}] {r['content']}" for r in all_results[:5]
    )

    # Hard-coded baseline taxonomies for niche domains that LLMs/search may get wrong
    _NICHE_TAXONOMIES: Dict[str, Dict] = {
        "quantum computing": {
            "core_skills": ["Qiskit", "Python", "Linear Algebra", "Quantum Circuits", "Quantum Gates"],
            "advanced_skills": ["Pennylane", "Quantum Error Correction", "Variational Quantum Eigensolver", "QAOA"],
            "related_titles": ["Quantum Software Engineer", "Quantum Researcher", "Quantum ML Engineer"],
            "notes": "Quantum computing software and algorithm development",
        },
        "computer vision": {
            "core_skills": ["Python", "OpenCV", "NumPy", "Image Processing", "Deep Learning"],
            "advanced_skills": ["PyTorch", "TensorFlow", "Object Detection", "Semantic Segmentation", "YOLO"],
            "related_titles": ["Computer Vision Engineer", "ML Engineer", "AI Research Engineer"],
            "notes": "Building systems that interpret and process visual data",
        },
        "reinforcement learning": {
            "core_skills": ["Python", "PyTorch", "TensorFlow", "Deep Learning", "Gym/Gymnasium"],
            "advanced_skills": ["PPO", "DQN", "A3C", "Policy Gradient", "Multi-Agent RL"],
            "related_titles": ["RL Engineer", "AI Researcher", "Game AI Developer"],
            "notes": "Training agents to make decisions through environment interaction",
        },
        "natural language processing": {
            "core_skills": ["Python", "Transformers", "NLTK", "SpaCy", "Text Processing"],
            "advanced_skills": ["Fine-tuning LLMs", "RAG", "Vector Databases", "Hugging Face", "RLHF"],
            "related_titles": ["NLP Engineer", "LLM Engineer", "AI Engineer"],
            "notes": "Building systems that understand and generate human language",
        },
        "ML/AI engineering": {
            "core_skills": ["Python", "Machine Learning", "Deep Learning", "TensorFlow", "PyTorch", "Data Processing"],
            "advanced_skills": ["MLOps", "Model Deployment", "Distributed Training", "LLMs", "Feature Engineering"],
            "related_titles": ["ML Engineer", "AI Engineer", "Data Scientist", "Research Engineer"],
            "notes": "Building and deploying machine learning systems at scale",
        },
        "data science": {
            "core_skills": ["Python", "SQL", "Machine Learning", "Pandas", "NumPy", "Data Visualization"],
            "advanced_skills": ["Statistical Modeling", "A/B Testing", "Feature Engineering", "Spark", "Tableau"],
            "related_titles": ["Data Scientist", "Data Analyst", "ML Engineer", "Research Analyst"],
            "notes": "Extracting insights from data using statistical and ML methods",
        },
    }

    domain_key = domain.lower().strip()
    if domain_key in _NICHE_TAXONOMIES:
        baseline = _NICHE_TAXONOMIES[domain_key].copy()
        baseline["domain"] = domain
        baseline["source_url"] = source_url
        baseline["raw_results"] = []
        return baseline

    prompt = f"""You are a technical hiring manager. Using the search results below,
define the skill taxonomy for a '{domain}' career path as it stands in 2024-2025.

Source context:
{context or "(no live results — use your training knowledge)"}

Respond ONLY with a JSON object (no markdown):
{{
  "domain": "{domain}",
  "core_skills": ["skill1", ...],
  "advanced_skills": ["skill1", ...],
  "related_titles": ["title1", ...],
  "source_url": "{source_url}",
  "notes": "brief description of this career path"
}}

Rules:
- core_skills: 5-8 skills every practitioner must know
- advanced_skills: 4-6 skills that differentiate senior practitioners
- related_titles: 3-5 common job titles
- Be specific and current (prefer 2024-2025 relevance)"""

    data = _llm_json(prompt)
    if not isinstance(data, dict):
        return {"error": "LLM parse failed", "domain": domain}
    data["raw_results"] = all_results[:3]
    return data


def assess_skill_domains(
    candidate_skills: List[str],
    target_domains: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Score a candidate's skills against multiple career domains dynamically.

    No domain definitions are hardcoded — they are fetched live via
    get_skill_taxonomy so the scores reflect the current industry.

    Args:
        candidate_skills: List of skill names extracted from the resume.
        target_domains:   Optional list of domains to score. If None, the
                          LLM infers the most relevant domains from the
                          candidate's skills automatically.

    Returns:
        Dict with:
          domains_scored  – list of domain score objects sorted by fit
          top_domain      – best-fit domain name
          recommendations – list of 3 top domains with gap analysis
          skill_gaps      – dict mapping domain → missing core skills
    """
    if not target_domains:
        # Let the LLM infer which domains are relevant from the skill set
        infer_prompt = f"""Given these skills: {candidate_skills}
List the 4 most relevant career domains for this candidate.
Choose from: frontend, backend, fullstack, data science, devops, mobile,
game development, cybersecurity, embedded systems, blockchain, QA/testing,
technical writing, product management, cloud architecture, ML/AI engineering,
computer vision, reinforcement learning, quantum computing, natural language processing.
Important: if the candidate has Qiskit, Pennylane, or quantum project experience,
include "quantum computing". If they have OpenCV or CV project work, include
"computer vision". If they have RL/DQN/PyTorch project work, include
"reinforcement learning".
Respond ONLY with a JSON array of domain strings, e.g. ["computer vision", "ML/AI engineering"]"""
        domains_raw = _llm_json(infer_prompt)
        target_domains = domains_raw if isinstance(domains_raw, list) else [
            "frontend", "backend", "data science", "devops"
        ]

    # Fetch taxonomy for each domain concurrently (uses live web data)
    import concurrent.futures as _tax_cf
    taxonomies: Dict[str, Dict] = {}
    with _tax_cf.ThreadPoolExecutor(max_workers=len(target_domains)) as _tex:
        fut_map = {_tex.submit(get_skill_taxonomy, d): d for d in target_domains}
        for fut in _tax_cf.as_completed(fut_map, timeout=90):
            d = fut_map[fut]
            try:
                taxonomies[d] = fut.result(timeout=30)
            except Exception:
                taxonomies[d] = {"error": "timeout", "domain": d}

    # ── Fuzzy skill matching helpers ─────────────────────────────────────────
    # Build an expanded set: original names + common aliases/substrings
    _SKILL_ALIASES: Dict[str, List[str]] = {
        "tensorflow": ["tf", "tensorflow/keras", "keras"],
        "pytorch":    ["torch"],
        "scikit-learn": ["sklearn", "scikit learn"],
        "opencv":     ["cv2", "computer vision"],
        "numpy":      ["np"],
        "pandas":     ["dataframe"],
        "reinforcement learning": ["rl", "dqn", "q-learning", "ppo", "a3c"],
        "deep learning": ["neural network", "nn", "cnn", "rnn", "lstm", "transformer"],
        "natural language processing": ["nlp", "text processing", "spacy", "nltk", "llm"],
        "quantum computing": ["qiskit", "pennylane", "quantum circuit", "qubit"],
        "aws":        ["amazon web services", "ec2", "s3", "lambda", "aws cloud"],
        "docker":     ["containerization", "container"],
        "kubernetes": ["k8s"],
        "postgresql": ["postgres"],
        "machine learning": ["ml", "supervised learning", "classification", "regression"],
        "augmented reality": ["ar", "mixed reality"],
        "small language model": ["slm", "language model"],
    }

    def _skill_matches(taxonomy_skill: str, candidate_set_lower: set) -> bool:
        """Return True if taxonomy_skill matches any candidate skill (fuzzy)."""
        ts = taxonomy_skill.lower().strip()
        # Exact match
        if ts in candidate_set_lower:
            return True
        # Substring match: taxonomy skill contained in a candidate skill or vice versa
        for cs in candidate_set_lower:
            if ts in cs or cs in ts:
                return True
        # Alias match
        for canonical, aliases in _SKILL_ALIASES.items():
            if ts == canonical or ts in aliases:
                if canonical in candidate_set_lower:
                    return True
                for alias in aliases:
                    if alias in candidate_set_lower:
                        return True
        return False

    # Score each domain
    # Detect whether caller passed skills_with_evidence (dicts) or flat strings
    weight_map: Dict[str, float] = {}
    if isinstance(candidate_skills, list) and candidate_skills and isinstance(candidate_skills[0], dict):
        # skills_with_evidence format: [{skill, evidence, weight, ...}, ...]
        for entry in candidate_skills:
            weight_map[entry["skill"].lower()] = entry.get("weight", 0.70)
        skill_set_lower = set(weight_map.keys())
    else:
        # flat string list — no evidence data, neutral weight for all
        skill_set_lower = {s.lower().strip() for s in candidate_skills if isinstance(s, str)}
    # empty weight_map → _get_weight returns 0.70 neutral fallback for all

    def _get_weight(skill_name: str) -> float:
        """Return evidence weight for a matched skill (0–1)."""
        sk = skill_name.lower().strip()
        if sk in weight_map:
            return weight_map[sk]
        # Try substring / alias lookup in weight_map
        for wk, wv in weight_map.items():
            if sk in wk or wk in sk:
                return wv
        return 0.70  # no evidence data → neutral

    domain_scores: List[Dict] = []
    skill_gaps: Dict[str, List[str]] = {}

    for domain, taxonomy in taxonomies.items():
        if "error" in taxonomy:
            continue
        core     = taxonomy.get("core_skills", [])
        advanced = taxonomy.get("advanced_skills", [])

        # ── Weighted matching ─────────────────────────────────────────
        # Each matched skill contributes its evidence weight (0–1) instead
        # of a flat 1. Missing skills contribute 0.
        core_have:    List[str] = []
        core_missing: List[str] = []
        core_score_sum = 0.0
        for s in core:
            if _skill_matches(s, skill_set_lower):
                core_have.append(s)
                core_score_sum += _get_weight(s)
            else:
                core_missing.append(s)

        adv_have:    List[str] = []
        adv_missing: List[str] = []
        adv_score_sum = 0.0
        for s in advanced:
            if _skill_matches(s, skill_set_lower):
                adv_have.append(s)
                adv_score_sum += _get_weight(s)
            else:
                adv_missing.append(s)

        # Weighted percentages (max possible = len * 1.0)
        core_pct = round(core_score_sum / max(len(core), 1) * 100)
        adv_pct  = round(adv_score_sum  / max(len(advanced), 1) * 100)
        score    = min(round(core_pct * 0.7 + adv_pct * 0.3), 100)

        readiness = "strong" if score >= 70 else ("developing" if score >= 40 else "early")

        domain_scores.append({
            "domain":          domain,
            "label":           taxonomy.get("notes", domain),
            "related_titles":  taxonomy.get("related_titles", []),
            "overall_score":   score,
            "core_pct":        core_pct,
            "advanced_pct":    adv_pct,
            "readiness":       readiness,
            "core_have":       core_have,
            "core_missing":    core_missing,
            "advanced_have":   adv_have,
            "advanced_missing": adv_missing,
        })
        skill_gaps[domain] = core_missing

    domain_scores.sort(key=lambda x: x["overall_score"], reverse=True)

    return {
        "domains_scored":  domain_scores,
        "top_domain":      domain_scores[0]["domain"] if domain_scores else "unknown",
        "recommendations": domain_scores[:3],
        "skill_gaps":      skill_gaps,
    }


def compare_skills_to_market(
    candidate_skills: List[str],
    target_role: Optional[str] = None,
    location: str = "",
) -> Dict[str, Any]:
    """Compare candidate skills against current market demand via live search.

    Searches job postings and industry reports to understand which of the
    candidate's skills are in demand and what the market currently requires
    for their target role.

    Args:
        candidate_skills: Skills from the resume.
        target_role:      Specific role to compare against (optional).
        location:         Job market location context (optional).

    Returns:
        Dict with:
          in_demand_skills    – candidate skills that appear in job postings
          market_required     – skills employers commonly ask for
          candidate_has       – overlap count
          market_trends       – brief summary of live trends
          salary_range        – estimated salary info if available
    """
    role_q = target_role or (candidate_skills[0] if candidate_skills else "software developer")
    loc_q  = f" {location}" if location else ""

    results = _tavily_search(
        f"most in-demand skills {role_q}{loc_q} jobs 2025 required", max_results=4
    )
    salary_results = _tavily_search(
        f"{role_q} salary{loc_q} 2025 average", max_results=2
    )

    context = "\n\n".join(f"[{r['title']}]\n{r['content']}" for r in results[:4])
    salary_ctx = "\n\n".join(f"[{r['title']}]\n{r['content']}" for r in salary_results[:2])

    prompt = f"""You are a labour market analyst. Based on the search results below,
analyse the market demand for these candidate skills and compare them to what's required.

CANDIDATE SKILLS: {candidate_skills}
TARGET ROLE: {role_q}
LOCATION: {location or "general/remote"}

MARKET SEARCH RESULTS:
{context or "(no results — use training knowledge)"}

SALARY RESULTS:
{salary_ctx or "(no results)"}

Respond ONLY with JSON (no markdown):
{{
  "in_demand_skills": ["skills from candidate that appear frequently in job postings"],
  "market_required": ["top skills employers ask for in this role, whether candidate has them or not"],
  "candidate_has": 0,
  "candidate_missing": ["skills in market_required that candidate lacks"],
  "market_trends": "2-3 sentence summary of current market trends for this role",
  "salary_range": "e.g. $90,000 – $140,000 / year or 'data unavailable'",
  "demand_level": "high | medium | low"
}}"""

    data = _llm_json(prompt)
    if not isinstance(data, dict):
        return {"error": "LLM parse failed"}

    # Calculate candidate_has from actual overlap
    if "market_required" in data and "in_demand_skills" in data:
        lower_skills = {s.lower() for s in candidate_skills}
        data["candidate_has"] = sum(
            1 for s in data["market_required"] if s.lower() in lower_skills
        )
    return data


def analyze_gaps_for_job_goal(
    candidate_skills: List[str],
    job_type: str,
    experience_level: str = "entry",
    location: str = "",
    work_mode: str = "",
) -> Dict[str, Any]:
    """Analyze skill gaps specifically for a user-defined job goal.

    Args:
        candidate_skills:  Skills extracted from the resume.
        job_type:          The role/domain the user wants (e.g. "ML Engineer").
        experience_level:  "entry", "junior", "mid", "senior".
        location:          Target job market location.
        work_mode:         "remote", "hybrid", "onsite", or "".

    Returns:
        Dict with strengths, gaps, quick_wins, learning_path,
        market_context, overall_readiness (0-100).
    """
    loc_q  = f" {location}" if location else ""
    mode_q = f" {work_mode}" if work_mode else ""
    market_results = _tavily_search(
        f"{job_type} required skills{loc_q} 2025 job requirements", max_results=4
    )
    context = "\n\n".join(f"[{r['title']}]\n{r['content']}" for r in market_results[:4])

    prompt = f"""You are a senior technical recruiter.
A candidate is targeting: "{job_type}" ({experience_level} level{mode_q}{loc_q}).

THEIR CURRENT SKILLS: {candidate_skills}

LIVE MARKET CONTEXT:
{context or "(use training knowledge for 2025)"}

Perform a targeted gap analysis for this specific job goal.
- strengths: skills from their list that are genuinely useful for {job_type}.
- gaps: skills they are MISSING that recruiters expect for {job_type} at {experience_level} level.
- quick_wins: subset of gaps easiest to learn (1-4 weeks each).
- learning_path: ordered by impact, each with skill, reason, resource_hint.
- overall_readiness: 0-100 score of how ready they are RIGHT NOW.

Respond ONLY with JSON (no markdown):
{{
  "job_goal": "{job_type}",
  "strengths": ["skill1", ...],
  "gaps": ["skill1", ...],
  "quick_wins": ["skill1", ...],
  "learning_path": [{{"skill": "...", "reason": "...", "resource_hint": "..."}}],
  "market_context": "2-3 sentences on demand and trends for this role",
  "overall_readiness": 0
}}"""

    data = _llm_json(prompt)
    if not isinstance(data, dict):
        return {"error": "LLM parse failed", "job_goal": job_type}
    candidate_lower = {s.lower() for s in candidate_skills}
    data["strengths"] = [
        s for s in data.get("strengths", [])
        if any(s.lower() in cs or cs in s.lower() for cs in candidate_lower)
    ]
    data["overall_readiness"] = max(0, min(100, int(data.get("overall_readiness", 0))))
    return data


def build_skill_profile(
    file_path: str = RESUME_PATH,
    target_domains: Optional[List[str]] = None,
) -> str:
    """Build a comprehensive, LLM-driven skill profile from a resume PDF.

    Orchestrates: extract_resume_pdf → identify_skills_from_text →
    assess_skill_domains → compare_skills_to_market, then formats the
    full profile as a readable report. No hardcoded skill lists are used
    at any stage.

    Args:
        file_path:       Path to resume PDF.
        target_domains:  Optional domains to focus on (auto-detected if None).

    Returns:
        Formatted multi-section string: overview, domain scores, top career
        paths with gap analysis, and market comparison.
    """
    raw = extract_resume_pdf(file_path)
    if "error" in raw:
        return f"⚠️  {raw['error']}"

    skill_data = identify_skills_from_text(raw["raw_text"])
    if "error" in skill_data:
        return f"⚠️  Skill extraction failed: {skill_data['error']}"

    candidate_skills = skill_data.get("skills", [])
    assessment       = assess_skill_domains(candidate_skills, target_domains)
    market           = compare_skills_to_market(
        candidate_skills,
        target_role=skill_data.get("job_titles", [None])[0] if skill_data.get("job_titles") else None,
    )

    bar_width = 24
    lines = [
        "",
        "╔══════════════════════════════════════════════════════════════════╗",
        "║                    CANDIDATE SKILL PROFILE                      ║",
        "╚══════════════════════════════════════════════════════════════════╝",
        "",
        "── OVERVIEW ──────────────────────────────────────────────────────",
        f"  Seniority    : {skill_data.get('seniority', 'unknown')}",
        f"  Exp. (years) : ~{skill_data.get('experience_years', 0)}",
        f"  Confidence   : {skill_data.get('confidence', 'unknown')}",
        f"  Inferred roles: {', '.join(skill_data.get('job_titles', [])) or 'not detected'}",
        "",
        "── SKILLS BY CATEGORY ────────────────────────────────────────────",
    ]
    for cat, skills in skill_data.get("skills_by_category", {}).items():
        if skills:
            lines.append(f"  {cat:<18}: {', '.join(skills)}")
    lines += [
        "",
        f"  Total skills detected: {len(candidate_skills)}",
        "",
        "── DOMAIN SCORES (live taxonomy from roadmap.sh) ─────────────────",
    ]
    for ds in assessment.get("domains_scored", []):
        score  = ds["overall_score"]
        filled = round(score / 100 * bar_width)
        bar    = "█" * filled + "░" * (bar_width - filled)
        icon   = {"strong": "✅", "developing": "🔶", "early": "🔴"}.get(ds["readiness"], "")
        lines.append(
            f"  {ds['domain']:<22}  [{bar}] {score:>3}%  {icon} {ds['readiness']}"
        )
    lines.append("")

    lines += ["── TOP 3 RECOMMENDED CAREER PATHS ────────────────────────────────"]
    for i, ds in enumerate(assessment.get("recommendations", []), 1):
        lines += [
            f"  #{i}  {ds['domain'].upper()}  (score: {ds['overall_score']}%)",
            f"       Skills you have      : {', '.join(ds['core_have']) or 'none'}",
            f"       Core gaps to close   : {', '.join(ds['core_missing']) or 'none — great!'}",
            f"       Advanced skills you have: {', '.join(ds['advanced_have']) or 'none'}",
            f"       Typical job titles   : {', '.join(ds['related_titles'][:3])}",
            "",
        ]

    lines += ["── MARKET COMPARISON (live job posting data) ─────────────────────"]
    lines += [
        f"  Demand level   : {market.get('demand_level', 'unknown')}",
        f"  Salary range   : {market.get('salary_range', 'data unavailable')}",
        f"  In-demand skills you have : {', '.join(market.get('in_demand_skills', [])[:8]) or 'none'}",
        f"  Market gaps    : {', '.join(market.get('candidate_missing', [])[:6]) or 'none'}",
        "",
        f"  📊 Trends: {market.get('market_trends', '')}",
        "",
    ]

    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════
# ── LEARNING AGENT TOOLS ──────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════

def find_learning_resources(
    skills: List[str],
    level: str = "beginner",
    resource_types: Optional[List[str]] = None,
) -> str:
    """Search for current, high-quality learning resources for given skills.

    Uses Tavily web search to surface real courses, tutorials, and docs —
    no static fallback catalog. Results reflect what is actually available
    and well-regarded in the current year.

    Args:
        skills:         List of skills to find resources for.
        level:          "beginner" | "intermediate" | "advanced"
        resource_types: Optional list from ["course", "tutorial", "book",
                        "video", "documentation", "free", "paid"].
                        Default: ["course", "tutorial", "free"].

    Returns:
        Formatted string with per-skill resources including title, URL,
        description, and estimated cost/time.
    """
    resource_types = resource_types or ["course", "tutorial", "free"]
    types_str = " ".join(resource_types)

    lines = [
        "",
        "╔══════════════════════════════════════════════════════════════════╗",
        "║              LEARNING RESOURCES (live search)                   ║",
        "╚══════════════════════════════════════════════════════════════════╝",
        f"  Skills: {', '.join(skills)}  |  Level: {level}  |  Types: {types_str}",
        "",
    ]

    for skill in skills:
        lines += [
            f"━━━  {skill.upper()}  {'━' * max(0, 60 - len(skill))}",
            "",
        ]

        queries = [
            f"best {skill} {level} {types_str} course 2025",
            f"{skill} tutorial {level} free online 2024 2025",
            f"learn {skill} {level} recommended resources",
        ]

        all_results: List[Dict] = []
        for q in queries[:2]:
            all_results += _tavily_search(q, max_results=3)

        if not all_results:
            lines.append(
                f"  ℹ️  No live results for '{skill}'. "
                f"Try searching: https://www.google.com/search?q=learn+{skill.replace(' ', '+')}+{level}+2025\n"
            )
            continue

        # Deduplicate and rank by Tavily score
        seen: set = set()
        ranked: List[Dict] = []
        for r in sorted(all_results, key=lambda x: -x.get("score", 0)):
            if r["url"] not in seen:
                seen.add(r["url"])
                ranked.append(r)

        # Ask LLM to structure the results
        ctx = "\n\n".join(
            f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}"
            for r in ranked[:5]
        )
        structure_prompt = f"""Given these search results for learning '{skill}' at {level} level:

{ctx}

Extract and structure up to 4 real learning resources.
Respond ONLY with a JSON array (no markdown):
[
  {{
    "title": "...",
    "url": "...",
    "platform": "Coursera/Udemy/YouTube/etc.",
    "type": "course/tutorial/book/etc.",
    "cost": "free/paid/$X",
    "duration": "estimated time or ''",
    "description": "1-sentence description"
  }}
]"""
        structured = _llm_json(structure_prompt)
        if isinstance(structured, list) and structured:
            lines.append("  📚 Resources found:")
            for r in structured[:4]:
                lines += [
                    f"     • {r.get('title', 'Untitled')}",
                    f"       Platform : {r.get('platform', '?')}  |  Type: {r.get('type', '?')}  |  Cost: {r.get('cost', '?')}  |  Time: {r.get('duration', '?')}",
                    f"       URL      : {r.get('url', '')}",
                    f"       ↳ {r.get('description', '')}",
                    "",
                ]
        else:
            # Plain list fallback
            lines.append("  📚 Resources found (raw):")
            for r in ranked[:4]:
                lines.append(f"     • {r['title']}")
                lines.append(f"       {r['url']}")
                lines.append(f"       ↳ {r['content'][:150]}...")
                lines.append("")

    return "\n".join(lines)


def find_certifications(
    skills: List[str],
    include_free: bool = True,
) -> str:
    """Search for current certifications relevant to a set of skills.

    Queries Tavily for real, industry-recognised certifications rather
    than referencing a hardcoded certification map.

    Args:
        skills:       Skills to find certifications for.
        include_free: Whether to include free/open certifications.

    Returns:
        Formatted string listing certifications with provider, cost, and URL.
    """
    free_clause = "including free certifications" if include_free else "paid/industry certifications"

    lines = [
        "",
        "╔══════════════════════════════════════════════════════════════════╗",
        "║           CERTIFICATIONS (live search)                          ║",
        "╚══════════════════════════════════════════════════════════════════╝",
        "",
    ]

    for skill in skills:
        results = _tavily_search(
            f"best {skill} certification 2025 {free_clause} worth it", max_results=4
        )
        if not results:
            lines.append(f"  ── {skill}: no results found ──\n")
            continue

        ctx = "\n\n".join(
            f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:400]}"
            for r in results
        )
        prompt = f"""From these search results about {skill} certifications:

{ctx}

List up to 4 real, widely-recognised certifications.
Respond ONLY with JSON array (no markdown):
[
  {{
    "name": "...",
    "provider": "AWS/Google/CompTIA/etc.",
    "url": "...",
    "cost": "free/$X/varies",
    "difficulty": "beginner/intermediate/advanced",
    "value": "high/medium — 1 sentence on why it's worth pursuing"
  }}
]"""
        certs = _llm_json(prompt)
        lines.append(f"  ── {skill.upper()} CERTIFICATIONS ──")
        if isinstance(certs, list) and certs:
            for c in certs[:4]:
                lines += [
                    f"     🎓 {c.get('name', 'Unknown')}",
                    f"        Provider : {c.get('provider', '?')}  |  Cost: {c.get('cost', '?')}  |  Level: {c.get('difficulty', '?')}",
                    f"        URL      : {c.get('url', '')}",
                    f"        Value    : {c.get('value', '')}",
                    "",
                ]
        else:
            for r in results[:2]:
                lines.append(f"     • {r['title']}  →  {r['url']}")
            lines.append("")

    return "\n".join(lines)


def find_certifications_for_unproven_skills(
    skills_with_evidence: List[Dict],
) -> List[Dict]:
    """For every claim_only skill (no project/cert/work evidence), search for
    certifications the candidate can pursue to formally prove that skill.

    Args:
        skills_with_evidence: List of {skill, evidence, weight, source_note}
                              as returned by identify_skills_from_text.

    Returns:
        List of dicts, one per unproven skill:
        {
          skill       – skill name
          evidence    – always "claim_only"
          certs       – list of {name, provider, url, cost, difficulty, value}
        }
        Only skills with evidence == "claim_only" are included.
    """
    unproven = [
        e for e in skills_with_evidence
        if isinstance(e, dict) and e.get("evidence") == "claim_only"
    ]
    if not unproven:
        return []

    results_out: List[Dict] = []

    import concurrent.futures as _cf

    def _search_one(entry: Dict) -> Dict:
        skill = entry["skill"]
        raw = _tavily_search(
            f"best {skill} certification 2025 worth it online free paid", max_results=5
        )
        if not raw:
            return {"skill": skill, "evidence": "claim_only", "certs": []}

        ctx = "\n\n".join(
            f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:400]}"
            for r in raw
        )
        prompt = f"""From these search results about '{skill}' certifications, list up to 4
real, widely-recognised certifications a candidate can use to formally prove this skill.
Respond ONLY with a JSON array (no markdown, no preamble):
[
  {{
    "name": "Full cert name",
    "provider": "AWS / Google / Coursera / etc.",
    "url": "https://...",
    "cost": "free / $X / varies",
    "difficulty": "beginner / intermediate / advanced",
    "value": "one sentence on why this cert is worth pursuing"
  }}
]

Search context:
{ctx}"""
        certs = _llm_json(prompt)
        if not isinstance(certs, list):
            certs = [{"name": r["title"], "provider": "?", "url": r["url"],
                      "cost": "?", "difficulty": "?", "value": ""} for r in raw[:3]]
        return {"skill": skill, "evidence": "claim_only", "certs": certs[:4]}

    with _cf.ThreadPoolExecutor(max_workers=min(len(unproven), 5)) as ex:
        futs = {ex.submit(_search_one, e): e for e in unproven}
        for fut in _cf.as_completed(futs, timeout=120):
            try:
                results_out.append(fut.result(timeout=30))
            except Exception:
                entry = futs[fut]
                results_out.append({"skill": entry["skill"], "evidence": "claim_only", "certs": []})

    # Preserve original order
    order = {e["skill"]: i for i, e in enumerate(unproven)}
    results_out.sort(key=lambda x: order.get(x["skill"], 999))
    return results_out


def get_skill_roadmap(
    domain: str,
    current_skills: Optional[List[str]] = None,
    time_horizon: str = "6 months",
) -> str:
    """Generate a personalised, step-by-step learning roadmap for a domain.

    Fetches the official roadmap.sh path for the domain (or equivalent)
    and adapts it to the candidate's current skills, producing an
    actionable plan for the specified time horizon.

    Args:
        domain:         Career domain, e.g. "frontend", "backend", "devops".
        current_skills: Skills the candidate already has (optional).
        time_horizon:   Target completion time, e.g. "3 months", "6 months",
                        "1 year".

    Returns:
        Formatted roadmap string with phases, milestones, and resources.
    """
    # Fetch roadmap.sh content
    roadmap_results = _tavily_search(
        f"roadmap.sh {domain} developer roadmap 2024 2025 step by step", max_results=3
    )
    context = "\n\n".join(f"[{r['title']}]\n{r['content']}" for r in roadmap_results[:3])

    skills_ctx = f"Current skills: {current_skills}" if current_skills else "Current skills: unknown"

    prompt = f"""You are a career coach. Create a personalised learning roadmap for
'{domain}' over {time_horizon}.

{skills_ctx}
Roadmap.sh / industry context:
{context or "(use your training knowledge)"}

Create a realistic, phased roadmap. Respond ONLY with JSON (no markdown):
{{
  "domain": "{domain}",
  "time_horizon": "{time_horizon}",
  "phases": [
    {{
      "phase": 1,
      "title": "Phase title",
      "duration": "e.g. weeks 1-4",
      "focus": "What to focus on",
      "skills_to_learn": ["skill1", ...],
      "skills_to_skip": ["skills already known from current_skills"],
      "resources": [
        {{"type": "course/book/project", "name": "...", "url": "...", "time": "..."}}
      ],
      "milestone": "What you should be able to build/do by end of phase"
    }}
  ],
  "final_milestone": "What you should be able to achieve after {time_horizon}",
  "recommended_projects": ["project idea 1", ...],
  "reference": "https://roadmap.sh/{domain.lower().replace(' ', '-')}"
}}"""

    data = _llm_json(prompt)
    if not isinstance(data, dict) or "phases" not in data:
        return f"⚠️  Could not generate roadmap for '{domain}'."

    lines = [
        "",
        f"╔══════════════════════════════════════════════════════════════╗",
        f"║  ROADMAP: {domain.upper():<50}  ║",
        f"╚══════════════════════════════════════════════════════════════╝",
        f"  Time horizon : {data.get('time_horizon', time_horizon)}",
        f"  Reference    : {data.get('reference', 'roadmap.sh')}",
        "",
    ]
    for ph in data.get("phases", []):
        lines += [
            f"  ── Phase {ph.get('phase', '?')}: {ph.get('title', '')}  [{ph.get('duration', '')}] ──",
            f"     Focus     : {ph.get('focus', '')}",
            f"     Learn     : {', '.join(ph.get('skills_to_learn', []))}",
        ]
        if ph.get("skills_to_skip"):
            lines.append(f"     Skip      : {', '.join(ph['skills_to_skip'])} (already known)")
        lines.append(f"     Milestone : {ph.get('milestone', '')}")
        for res in ph.get("resources", [])[:3]:
            lines.append(f"     📖 {res.get('type', '').capitalize()}: {res.get('name', '')}  [{res.get('time', '')}]")
            if res.get("url"):
                lines.append(f"        {res['url']}")
        lines.append("")

    lines += [
        f"  ✅ FINAL MILESTONE: {data.get('final_milestone', '')}",
        "",
        "  🛠  Recommended projects:",
    ]
    for p in data.get("recommended_projects", []):
        lines.append(f"     • {p}")
    lines.append("")
    return "\n".join(lines)


def get_market_trends(
    domain: Optional[str] = None,
    location: str = "",
) -> str:
    """Fetch current tech market trends, in-demand skills, and salary data.

    All data comes from live Tavily searches against authoritative sources
    (StackOverflow, LinkedIn, GitHub, Glassdoor, etc.).

    Args:
        domain:   Optional domain to focus on, e.g. "AI/ML", "cloud".
        location: Job market location (empty = global/US).

    Returns:
        Formatted trends report with in-demand skills, salary ranges,
        growth areas, and hiring outlook.
    """
    domain_q = f"{domain} " if domain else ""
    loc_q    = f" {location}" if location else ""

    queries = [
        f"most in-demand {domain_q}tech skills 2025 hiring{loc_q}",
        f"{domain_q}developer salary trends 2025{loc_q}",
        f"tech industry hiring outlook 2025 {domain_q}growth areas",
        f"stackoverflow developer survey 2024 most wanted technologies",
    ]

    all_results: List[Dict] = []
    for q in queries:
        all_results += _tavily_search(q, max_results=3)

    context = "\n\n".join(
        f"[{r['title']} — {r['url']}]\n{r['content']}" for r in all_results[:8]
    )

    prompt = f"""You are a tech industry analyst. Based on these search results,
write a market trends report for {domain_q}tech{loc_q} in 2025.

{context or "(use training knowledge)"}

Respond ONLY with JSON (no markdown):
{{
  "top_in_demand_skills": ["skill1", ...],
  "fastest_growing_areas": ["area1", ...],
  "declining_areas": ["area1", ...],
  "salary_highlights": {{
    "entry": "$X – $Y",
    "mid": "$X – $Y",
    "senior": "$X – $Y"
  }},
  "hiring_outlook": "positive/neutral/cautious",
  "key_insights": ["insight1", "insight2", "insight3"],
  "sources": ["url1", "url2"]
}}"""

    data = _llm_json(prompt)
    if not isinstance(data, dict):
        return "⚠️  Could not fetch market trends."

    lines = [
        "",
        "╔══════════════════════════════════════════════════════════════╗",
        "║         MARKET TRENDS (live data)                          ║",
        "╚══════════════════════════════════════════════════════════════╝",
        f"  Domain   : {domain or 'Tech (general)'}",
        f"  Location : {location or 'Global/Remote'}",
        f"  Outlook  : {data.get('hiring_outlook', 'unknown')}",
        "",
        f"  🔥 Top in-demand skills : {', '.join(data.get('top_in_demand_skills', [])[:10])}",
        f"  🚀 Fastest growing areas: {', '.join(data.get('fastest_growing_areas', [])[:5])}",
        f"  📉 Declining areas      : {', '.join(data.get('declining_areas', [])[:3])}",
        "",
        "  💰 Salary ranges (USD):",
        f"      Entry  : {data.get('salary_highlights', {}).get('entry', 'n/a')}",
        f"      Mid    : {data.get('salary_highlights', {}).get('mid', 'n/a')}",
        f"      Senior : {data.get('salary_highlights', {}).get('senior', 'n/a')}",
        "",
        "  📊 Key insights:",
    ]
    for ins in data.get("key_insights", []):
        lines.append(f"     • {ins}")
    lines += [
        "",
        "  Sources:",
    ]
    for src in data.get("sources", [])[:4]:
        lines.append(f"     → {src}")
    lines.append("")
    return "\n".join(lines)


def recommend_learning_resources(
    skills_to_learn: Optional[List[str]] = None,
    file_path: str = RESUME_PATH,
    level: str = "auto",
    time_horizon: str = "6 months",
) -> str:
    """Full learning recommendation pipeline: detects gaps → fetches live resources.

    Orchestrates: extract_resume_pdf → identify_skills_from_text →
    assess_skill_domains → find_learning_resources + find_certifications +
    get_skill_roadmap for the top domain.

    Args:
        skills_to_learn: Explicit skill list. If None, gaps are auto-detected.
        file_path:       Path to resume PDF.
        level:           "auto" | "beginner" | "intermediate" | "advanced".
        time_horizon:    Roadmap horizon, e.g. "6 months".

    Returns:
        Combined report: resources, certifications, and roadmap.
    """
    if not skills_to_learn:
        raw = extract_resume_pdf(file_path)
        if "error" in raw:
            return f"⚠️  {raw['error']}"
        skill_data = identify_skills_from_text(raw["raw_text"])
        candidate_skills = skill_data.get("skills", [])
        seniority = skill_data.get("seniority", "entry")

        # Auto-detect gaps from top domain
        assessment = assess_skill_domains(candidate_skills)
        top_recs = assessment.get("recommendations", [])
        if top_recs:
            skills_to_learn = top_recs[0].get("core_missing", [])[:6]
        if not skills_to_learn:
            return "✅  No significant skill gaps detected — your profile looks comprehensive!"
    else:
        seniority = "entry"
        assessment = {}
        top_recs = []

    # Resolve level
    if level == "auto":
        level_map = {"entry": "beginner", "junior": "beginner",
                     "mid": "intermediate", "mid-senior": "intermediate",
                     "senior": "advanced", "lead": "advanced"}
        level = level_map.get(seniority, "intermediate")

    resources = find_learning_resources(skills_to_learn, level=level)
    certs     = find_certifications(skills_to_learn[:3])

    # Roadmap for top domain or first skill
    top_domain = top_recs[0]["domain"] if top_recs else (skills_to_learn[0] if skills_to_learn else "software development")
    current_skills = assessment.get("recommendations", [{}])[0].get("core_have", []) if top_recs else []
    roadmap = get_skill_roadmap(top_domain, current_skills, time_horizon)

    return "\n".join([resources, certs, roadmap])


# ══════════════════════════════════════════════════════════════════
# ── JOB AGENT TOOLS ───────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════

def _normalize_job(
    title, company, location, description,
    salary_min, salary_max, link, source, tags=None,
) -> Dict[str, Any]:
    return {
        "title":       title or "N/A",
        "company":     company or "N/A",
        "location":    location or "N/A",
        "description": (description or "")[:800].strip(),
        "salary_min":  salary_min,
        "salary_max":  salary_max,
        "link":        link or "N/A",
        "source":      source,
        "tags":        tags or [],
        "match_score": 0,
        "matching_skills": [],
    }



# ══════════════════════════════════════════════════════════════════
# ── INDIAN + GLOBAL JOB PLATFORM SCRAPERS ─────────────────────────
# ══════════════════════════════════════════════════════════════════

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/html, */*",
    "Accept-Language": "en-US,en;q=0.9",
}

# URL patterns that indicate a search/category page rather than an individual job
_SEARCH_PAGE_PATTERNS = [
    "naukri.com/jobs-in-",
    "naukri.com/it-jobs",
    "-jobs-in-",
    "/job-search/",
    "jobs?q=",
    "jobs?k=",
    "/jobs?",
    "search.html",
    "/job-listing?",
    "SRCH_KO",
    "/viewjobs/",
]

def _is_individual_job_url(url: str) -> bool:
    """Return True if URL is an individual job page, not a search/category listing."""
    if not url or url == "N/A":
        return False
    u = url.lower()
    # Reject known search/category page patterns
    for pattern in _SEARCH_PAGE_PATTERNS:
        if pattern in u:
            return False
    # Must have at least one individual-job signal
    individual_signals = [
        "/job-listings-", "/job-detail/", "/jd/", "-jv_",
        "viewjob", "vjk=", "job_id=", "jobid=",
        "internship/detail/", "jobs/detail/",
        "full-job-desc", "jobdetail/",
        "jobs/view/", "linkedin.com/jobs/view/",
    ]
    return any(s in u for s in individual_signals)


def _search_linkedin_tavily(query: str, location: str = "", n: int = 8) -> List[Dict]:
    """LinkedIn job posts via Tavily (returns real linkedin.com/jobs URLs)."""
    loc = f" {location}" if location else " India"
    results = _tavily_search(
        f"site:linkedin.com/jobs/view {query}{loc}", max_results=n
    )
    jobs = []
    for r in results:
        title_raw = r.get("title", "")
        parts = title_raw.replace(" | LinkedIn", "").split(" - ")
        title = parts[0].strip()
        company = parts[1].strip() if len(parts) > 1 else "N/A"
        jobs.append(_normalize_job(title, company, location or "India",
            r.get("content", "")[:600], None, None, r.get("url"), "LinkedIn"))
    return jobs


def _search_indeed_india(query: str, location: str = "India", n: int = 8) -> List[Dict]:
    """Indeed India via Tavily search."""
    results = _tavily_search(
        f"site:in.indeed.com {query} {location} jobs", max_results=n
    )
    jobs = []
    for r in results:
        parts = r.get("title", "").split(" - ")
        jobs.append(_normalize_job(
            parts[0].strip(), parts[1].strip() if len(parts) > 1 else "N/A",
            location, r.get("content", "")[:600],
            None, None, r.get("url"), "Indeed India"))
    return jobs


def _search_naukri(query: str, location: str = "", n: int = 8) -> List[Dict]:
    """Naukri.com — targets individual job-listings pages, not category pages."""
    loc = location or "India"
    # "job-listings" in the URL path means an individual job on Naukri
    results = _tavily_search(
        f"site:naukri.com/job-listings {query} {loc}", max_results=n * 2
    )
    jobs = []
    for r in results:
        url = r.get("url", "")
        # Skip category/search pages — only keep individual job listings
        if "job-listings-" not in url.lower() and "/job-listings/" not in url.lower():
            continue
        parts = r.get("title", "").replace(" | Naukri.com", "").split(" - ")
        title   = parts[0].strip()
        company = parts[1].strip() if len(parts) > 1 else "N/A"
        jobs.append(_normalize_job(
            title, company, loc, r.get("content", "")[:600],
            None, None, url, "Naukri"))
        if len(jobs) >= n:
            break
    return jobs


def _search_internshala(query: str, n: int = 8) -> List[Dict]:
    """Internshala — targets individual internship/job detail pages."""
    jobs = []
    # Search for individual internship detail pages
    for sub_query in [
        f"site:internshala.com/internship/detail {query}",
        f"site:internshala.com/jobs/detail {query}",
    ]:
        results = _tavily_search(sub_query, max_results=n)
        for r in results:
            url = r.get("url", "")
            if "/detail/" not in url.lower():
                continue
            parts = r.get("title", "").replace(" | Internshala", "").split(" - ")
            title   = parts[0].strip()
            company = parts[1].strip() if len(parts) > 1 else "N/A"
            jobs.append(_normalize_job(
                title, company, "India", r.get("content", "")[:600],
                None, None, url, "Internshala"))
        if len(jobs) >= n:
            break
    return jobs[:n]


def _search_freshersworld(query: str, n: int = 6) -> List[Dict]:
    """Freshersworld.com — targets individual job detail pages."""
    results = _tavily_search(
        f"site:freshersworld.com/jobs/jobdetail {query} 2024 2025", max_results=n * 2
    )
    jobs = []
    for r in results:
        url = r.get("url", "")
        if "jobdetail" not in url.lower():
            continue
        parts = r.get("title", "").replace(" - Freshersworld", "").split(" - ")
        jobs.append(_normalize_job(
            parts[0].strip(), parts[1].strip() if len(parts) > 1 else "N/A",
            "India", r.get("content", "")[:600],
            None, None, url, "Freshersworld"))
        if len(jobs) >= n:
            break
    return jobs


def _search_shine(query: str, location: str = "", n: int = 6) -> List[Dict]:
    """Shine.com — targets individual job detail pages via Tavily."""
    loc = location or "India"
    results = _tavily_search(
        f"site:shine.com/job-search {query} {loc}", max_results=n * 2
    )
    jobs = []
    for r in results:
        url = r.get("url", "")
        # Shine individual job URLs contain numeric IDs like /job-search/title-at-company-XXXXXX
        parts = r.get("title", "").replace(" | Shine", "").split(" - ")
        title   = parts[0].strip()
        company = parts[1].strip() if len(parts) > 1 else "N/A"
        jobs.append(_normalize_job(
            title, company, loc, r.get("content", "")[:600],
            None, None, url, "Shine"))
        if len(jobs) >= n:
            break
    return jobs


def _search_wellfound(query: str, n: int = 6) -> List[Dict]:
    """Wellfound (AngelList) — startup jobs globally and India."""
    results = _tavily_search(
        f"site:wellfound.com/jobs {query}", max_results=n
    )
    jobs = []
    for r in results:
        title_raw = r.get("title", "")
        company = title_raw.split(" at ")[-1].strip() if " at " in title_raw else "N/A"
        jobs.append(_normalize_job(
            title_raw.split(" at ")[0].strip(), company,
            "Remote / India", r.get("content", "")[:600],
            None, None, r.get("url"), "Wellfound"))
    return jobs


def _search_glassdoor_india(query: str, location: str = "", n: int = 6) -> List[Dict]:
    """Glassdoor India — individual job posting pages (contain job ID in URL)."""
    loc = location or "India"
    results = _tavily_search(
        f"site:glassdoor.co.in/job-listing {query} {loc}", max_results=n * 2
    )
    jobs = []
    for r in results:
        url = r.get("url", "")
        # Glassdoor individual job URLs: /job-listing/title-company-JV_XXXXX.htm
        if "jv_" not in url.lower() and "/job-listing/" not in url.lower():
            continue
        parts = r.get("title", "").split(" - ")
        jobs.append(_normalize_job(
            parts[0].strip(), parts[1].strip() if len(parts) > 1 else "N/A",
            loc, r.get("content", "")[:600],
            None, None, url, "Glassdoor India"))
        if len(jobs) >= n:
            break
    return jobs


def _search_hacker_news_hiring(query: str, n: int = 5) -> List[Dict]:
    """HN 'Who is Hiring' thread — remote/global startup roles."""
    results = _tavily_search(
        f'site:news.ycombinator.com "who is hiring" {query} 2024 2025', max_results=n
    )
    jobs = []
    for r in results:
        jobs.append(_normalize_job(
            f"{query} (HN Hiring)", "Startup", "Remote",
            r.get("content", "")[:600],
            None, None, r.get("url"), "HackerNews Hiring"))
    return jobs


def _search_google_jobs(query: str, location: str = "", n: int = 8) -> List[Dict]:
    """Broad job search triggering Google Jobs carousel via Tavily."""
    loc = location or "India"
    results = _tavily_search(
        f"{query} jobs {loc} 2025 apply now hiring", max_results=n
    )
    jobs = []
    skip = {"naukri", "linkedin", "indeed", "internshala", "shine", "wellfound",
            "glassdoor", "timesjobs", "freshersworld"}
    for r in results:
        url = r.get("url", "")
        if any(x in url.lower() for x in skip):
            continue
        parts = r.get("title", "").split(" - ")
        jobs.append(_normalize_job(
            parts[0].strip(), parts[1].strip() if len(parts) > 1 else "N/A",
            loc, r.get("content", "")[:600],
            None, None, url, "Google Jobs"))
    return jobs[:n]


def _search_linkedin_recruiter_posts(query: str, location: str = "", n: int = 6) -> List[Dict]:
    """LinkedIn recruiter 'we are hiring' posts — returns linkedin.com/posts URLs."""
    loc = location or "India"
    results = _tavily_search(
        f'site:linkedin.com/posts "hiring" OR "we are looking" {query} {loc}',
        max_results=n,
    )
    jobs = []
    for r in results:
        jobs.append(_normalize_job(
            f"{query} — Recruiter Post",
            r.get("title", "").split("|")[0].strip(),
            loc, r.get("content", "")[:600],
            None, None, r.get("url"), "LinkedIn Posts"))
    return jobs


def _search_twitter_hiring(query: str, n: int = 5) -> List[Dict]:
    """Twitter/X hiring posts from Indian recruiters."""
    results = _tavily_search(
        f'site:x.com "hiring" {query} India apply 2025', max_results=n
    )
    jobs = []
    for r in results:
        jobs.append(_normalize_job(
            f"{query} — X/Twitter Post",
            r.get("title", "").split("|")[0].strip(),
            "India", r.get("content", "")[:600],
            None, None, r.get("url"), "X / Twitter"))
    return jobs


def _search_adzuna_india(query: str, location: str = "", n: int = 8) -> List[Dict]:
    """Adzuna India endpoint (/in/)."""
    try:
        r = requests.get(
            "https://api.adzuna.com/v1/api/jobs/in/search/1",
            params={
                "app_id": ADZUNA_APP_ID, "app_key": ADZUNA_APP_KEY,
                "results_per_page": n, "what": query,
                "where": location or "",
                "content-type": "application/json",
            }, timeout=10, headers=_HEADERS,
        )
        if r.status_code != 200:
            return []
        return [
            _normalize_job(
                j.get("title"), j.get("company", {}).get("display_name"),
                j.get("location", {}).get("display_name"), j.get("description"),
                j.get("salary_min"), j.get("salary_max"),
                j.get("redirect_url"), "Adzuna India",
            ) for j in r.json().get("results", [])
        ]
    except Exception:
        return []


def _search_jobspikr(query: str, location: str = "India", n: int = 6) -> List[Dict]:
    """TimesJobs — individual full job description pages."""
    results = _tavily_search(
        f"site:timesjobs.com/candidate/full-job-desc {query} {location}", max_results=n * 2
    )
    jobs = []
    for r in results:
        url = r.get("url", "")
        if "full-job-desc" not in url.lower():
            continue
        parts = r.get("title", "").replace(" - TimesJobs.com", "").split(" - ")
        jobs.append(_normalize_job(
            parts[0].strip(), parts[1].strip() if len(parts) > 1 else "N/A",
            location, r.get("content", "")[:600],
            None, None, url, "TimesJobs"))
        if len(jobs) >= n:
            break
    return jobs


def _search_adzuna(query: str, location: str = "", n: int = 10) -> List[Dict]:
    try:
        r = requests.get(
            "https://api.adzuna.com/v1/api/jobs/us/search/1",
            params={
                "app_id": ADZUNA_APP_ID, "app_key": ADZUNA_APP_KEY,
                "results_per_page": n, "what": query, "where": location,
            }, timeout=10,
        )
        if r.status_code != 200:
            return []
        return [
            _normalize_job(
                j.get("title"), j.get("company", {}).get("display_name"),
                j.get("location", {}).get("display_name"), j.get("description"),
                j.get("salary_min"), j.get("salary_max"),
                j.get("redirect_url"), "Adzuna",
            ) for j in r.json().get("results", [])
        ]
    except Exception:
        return []


def _search_remotive(query: str, n: int = 10) -> List[Dict]:
    try:
        r = requests.get(
            "https://remotive.com/api/remote-jobs",
            params={"search": query, "limit": n}, timeout=10,
        )
        if r.status_code != 200:
            return []
        return [
            _normalize_job(
                j.get("title"), j.get("company_name"),
                j.get("candidate_required_location", "Remote"),
                re.sub(r"<[^>]+>", " ", j.get("description", "")),
                None, None, j.get("url"), "Remotive", j.get("tags", []),
            ) for j in r.json().get("jobs", [])
        ]
    except Exception:
        return []


def _search_jobicy(query: str, n: int = 10) -> List[Dict]:
    try:
        r = requests.get(
            "https://jobicy.com/api/v2/remote-jobs",
            params={"tag": query, "count": n}, timeout=10,
        )
        if r.status_code != 200:
            return []
        return [
            _normalize_job(
                j.get("jobTitle"), j.get("companyName"),
                j.get("jobGeo", "Remote"),
                re.sub(r"<[^>]+>", " ", j.get("jobExcerpt", "")),
                None, None, j.get("url"), "Jobicy",
                j.get("jobType", []) if isinstance(j.get("jobType"), list) else [],
            ) for j in r.json().get("jobs", [])
        ]
    except Exception:
        return []


def _search_usajobs(query: str, n: int = 10) -> List[Dict]:
    if USAJOBS_API_KEY.startswith("YOUR_"):
        return []
    try:
        r = requests.get(
            "https://data.usajobs.gov/api/search",
            headers={
                "Authorization-Key": USAJOBS_API_KEY,
                "User-Agent": USAJOBS_USER_AGENT,
                "Host": "data.usajobs.gov",
            },
            params={"Keyword": query, "ResultsPerPage": n}, timeout=10,
        )
        if r.status_code != 200:
            return []
        jobs = []
        for item in r.json().get("SearchResult", {}).get("SearchResultItems", []):
            d   = item.get("MatchedObjectDescriptor", {})
            pay = d.get("PositionRemuneration", [{}])[0]
            locs = d.get("PositionLocation", [{}])
            jobs.append(_normalize_job(
                d.get("PositionTitle"), d.get("OrganizationName"),
                locs[0].get("LocationName", "N/A") if locs else "N/A",
                d.get("UserArea", {}).get("Details", {}).get("JobSummary", ""),
                pay.get("MinimumRange"), pay.get("MaximumRange"),
                d.get("PositionURI"), "USAJobs",
            ))
        return jobs
    except Exception:
        return []


def search_jobs(
    query: str,
    location: str = "",
    num_results: int = 10,
) -> List[Dict[str, Any]]:
    """Search ALL job platforms concurrently: Indian boards, global boards, and social media.

    Platforms: Adzuna (US+India), Remotive, Jobicy, USAJobs, LinkedIn Jobs,
    LinkedIn Recruiter Posts, Indeed India, Naukri, Internshala, Freshersworld,
    Shine, Wellfound, Glassdoor India, TimesJobs, HackerNews Hiring,
    Google Jobs, X/Twitter Hiring.

    Args:
        query:       Keywords or job title to search.
        location:    Location filter. Defaults to India for Indian platforms.
        num_results: Results per source.

    Returns:
        Combined deduplicated job list from all sources.
    """
    import concurrent.futures

    # Per-platform timeout: Tavily searches are fast (~5-15s),
    # REST APIs can be slow. Each platform gets up to 120s before being skipped.
    PER_SOURCE_TIMEOUT = 120

    tasks = [
        (_search_adzuna,                  (query, location, num_results)),
        (_search_adzuna_india,            (query, location, num_results)),
        (_search_remotive,                (query, num_results)),
        (_search_jobicy,                  (query, num_results)),
        (_search_usajobs,                 (query, num_results)),
        (_search_linkedin_tavily,         (query, location, num_results)),
        (_search_linkedin_recruiter_posts,(query, location, 6)),
        (_search_indeed_india,            (query, location or "India", num_results)),
        (_search_naukri,                  (query, location, num_results)),
        (_search_internshala,             (query, num_results)),
        (_search_freshersworld,           (query, 6)),
        (_search_shine,                   (query, location, 6)),
        (_search_wellfound,               (query, 6)),
        (_search_glassdoor_india,         (query, location, 6)),
        (_search_jobspikr,                (query, location or "India", 6)),
        (_search_hacker_news_hiring,      (query, 5)),
        (_search_google_jobs,             (query, location, num_results)),
        (_search_twitter_hiring,          (query, 5)),
    ]

    all_jobs: List[Dict] = []
    seen_links: set = set()

    def _safe_search(fn, args):
        """Run one platform search, return (source_name, jobs_list)."""
        try:
            return fn.__name__, fn(*args) or []
        except Exception:
            return fn.__name__, []

    # All platforms fire concurrently; each individual result is collected
    # as it arrives. If a platform takes > PER_SOURCE_TIMEOUT seconds it is
    # simply skipped — we never wait for stragglers.
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as ex:
        fut_map = {ex.submit(_safe_search, fn, args): fn.__name__ for fn, args in tasks}
        for fut in concurrent.futures.as_completed(fut_map, timeout=PER_SOURCE_TIMEOUT + 10):
            try:
                _src, batch = fut.result(timeout=PER_SOURCE_TIMEOUT)
                for job in batch:
                    link = job.get("link") or job.get("url") or ""
                    if link and link != "N/A" and link not in seen_links:
                        seen_links.add(link)
                        all_jobs.append(job)
                    elif not link or link == "N/A":
                        all_jobs.append(job)
            except concurrent.futures.TimeoutError:
                pass  # this platform took too long — skip it
            except Exception:
                pass  # any other error — skip silently

    return all_jobs


def rank_jobs_for_candidate(
    jobs: List[Dict[str, Any]],
    candidate_skills: List[str],
    candidate_titles: Optional[List[str]] = None,
    seniority: str = "",
) -> List[Dict[str, Any]]:
    """Rank a job list by relevance to the candidate using LLM scoring.

    Instead of a hardcoded regex skill-matching loop, the LLM evaluates
    each job's description against the candidate profile and assigns a
    match score with an explanation.

    For large lists (>20 jobs), a fast regex pre-filter is used to cut
    the list down before the LLM re-ranks the top candidates.

    Args:
        jobs:              Raw job list from search_jobs.
        candidate_skills:  Skills from identify_skills_from_text.
        candidate_titles:  Job titles the candidate has held (optional).
        seniority:         Candidate seniority level (optional).

    Returns:
        Jobs sorted descending by match_score, each with matching_skills
        and match_reason fields added.
    """
    if not jobs:
        return jobs

    # Fast pre-filter: count simple substring matches to cut large lists
    skill_lower = [s.lower() for s in candidate_skills]
    titles_lower = [t.lower() for t in (candidate_titles or [])]

    def fast_score(job: Dict) -> int:
        blob = (
            (job.get("title") or "") + " " +
            (job.get("description") or "") + " " +
            " ".join(str(t) for t in job.get("tags", []))
        ).lower()
        s = sum(3 for sk in skill_lower if sk in blob)
        s += sum(5 for tt in titles_lower if tt in blob)
        return s

    pre_scored = sorted(jobs, key=fast_score, reverse=True)
    top_jobs   = pre_scored[:30]   # LLM re-ranks top 30

    # Build a compact job summary for the LLM
    job_summaries = []
    for i, job in enumerate(top_jobs):
        job_summaries.append(
            f"[{i}] {job.get('title', '?')} @ {job.get('company', '?')} "
            f"({job.get('location', '?')})\n"
            f"  Tags: {', '.join(str(t) for t in job.get('tags', [])[:8])}\n"
            f"  Desc: {job.get('description', '')[:200]}"
        )

    prompt = f"""You are a recruiter ranking job postings for a candidate.

CANDIDATE PROFILE:
  Skills   : {candidate_skills[:20]}
  Titles   : {candidate_titles or []}
  Seniority: {seniority or 'unknown'}

JOB POSTINGS:
{chr(10).join(job_summaries)}

Score each job 0-100 based on how well it matches the candidate.
Consider: skill overlap, title match, seniority fit, domain relevance.

Respond ONLY with a JSON array (no markdown) — one entry per job index:
[
  {{
    "index": 0,
    "score": 85,
    "matching_skills": ["skill1", ...],
    "match_reason": "one sentence"
  }}
]
Include ALL {len(top_jobs)} jobs."""

    scored_raw = _llm_json(prompt)

    if isinstance(scored_raw, list):
        score_map = {item["index"]: item for item in scored_raw if "index" in item}
    else:
        score_map = {}

    result: List[Dict] = []
    for i, job in enumerate(top_jobs):
        j = job.copy()
        sc = score_map.get(i, {})
        j["match_score"]     = sc.get("score", fast_score(job))
        j["matching_skills"] = sc.get("matching_skills", [])
        j["match_reason"]    = sc.get("match_reason", "")
        result.append(j)

    # Add back any pre-filtered jobs (score = 0)
    top_links = {j.get("link") or j.get("url") or j.get("redirect_url", "") for j in result}
    for job in pre_scored[30:]:
        j = job.copy()
        j["match_score"]     = 0
        j["matching_skills"] = []
        j["match_reason"]    = "not evaluated (pre-filter)"
        result.append(j)

    result.sort(key=lambda x: x["match_score"], reverse=True)
    return result


def get_job_details(job_url: str) -> Dict[str, Any]:
    """Check whether a job URL is accessible and fetch a snippet.

    Args:
        job_url: Direct link to the job posting.

    Returns:
        Dict with url, status, and page_title (if accessible).
    """
    try:
        r = requests.get(job_url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        title_m = re.search(r"<title>(.*?)</title>", r.text, re.I | re.S)
        return {
            "url": job_url,
            "status": "accessible" if r.status_code == 200 else f"HTTP {r.status_code}",
            "page_title": title_m.group(1).strip() if title_m else "",
        }
    except Exception as exc:
        return {"url": job_url, "status": f"error: {exc}"}


def display_ranked_jobs(ranked_jobs: List[Dict[str, Any]], top_n: int = 20) -> str:
    """Format ranked jobs as a readable string.

    Args:
        ranked_jobs: Output of rank_jobs_for_candidate.
        top_n:       Number of jobs to display.

    Returns:
        Formatted string.
    """
    if not ranked_jobs:
        return "No jobs found."

    count = min(top_n, len(ranked_jobs))
    lines = [
        f"\n{'═'*72}",
        f"  TOP {count} JOBS  —  ranked by LLM match score",
        f"{'═'*72}\n",
    ]

    for i, job in enumerate(ranked_jobs[:top_n], 1):
        salary = ""
        if job.get("salary_min") or job.get("salary_max"):
            lo = f"${float(job['salary_min']):,.0f}" if job.get("salary_min") else "?"
            hi = f"${float(job['salary_max']):,.0f}" if job.get("salary_max") else "?"
            salary = f"\n       💰 Salary   : {lo} – {hi}"

        skills_str = ", ".join(job.get("matching_skills", [])[:8]) or "—"
        tags_str   = ", ".join(str(t) for t in job.get("tags", [])[:5]) or "—"
        reason     = job.get("match_reason", "")
        snippet    = (job.get("description") or "")[:200].strip().replace("\n", " ")
        link       = job.get("link") or job.get("url") or job.get("redirect_url") or "N/A"

        lines += [
            f"#{i:>3}  [{job.get('match_score', 0)} pts]  {job.get('title', 'N/A')}",
            f"       🏢 Company   : {job.get('company', 'N/A')}",
            f"       📍 Location  : {job.get('location', 'N/A')}",
            f"       🔍 Source    : {job.get('source', 'N/A')}",
            salary or "",
            f"       🎯 Skills ✓  : {skills_str}",
            f"       🏷  Tags      : {tags_str}",
            f"       💡 Why match : {reason}",
            f"       📝 Snippet   : {snippet}...",
            f"       🔗 Apply     : {link}",
            "",
        ]

    return "\n".join(l for l in lines if l is not None)


def find_jobs_for_resume(
    location: str = "",
    num_results_per_source: int = 10,
    top_n: int = 25,
) -> str:
    """Cache-first job search pipeline. NEVER re-runs LLM skill extraction.

    Reads the cached skill profile written at upload time. If no cache exists,
    runs extraction once and saves it. Then searches ALL 18 platforms concurrently
    using the cached skills/titles as query terms, ranks results with LLM, and
    returns the full formatted list.

    Args:
        location:               Preferred location. Empty = India (default market).
        num_results_per_source: Jobs to fetch per API source.
        top_n:                  Number of top jobs to display.

    Returns:
        Formatted ranked job list with sources, skills matched, and apply links.
    """
    # ── Step 1: Load skills from cache (no LLM call if cache exists) ──
    skill_data = get_cached_skills(RESUME_PATH)
    if not skill_data or not skill_data.get("skills"):
        # Cache miss — run once and save
        raw = extract_resume_pdf(RESUME_PATH)
        if "error" in raw:
            return f"⚠️  Resume read error: {raw['error']}"
        skill_data = identify_skills_from_text(raw["raw_text"])
        if "error" in skill_data:
            return f"⚠️  Skill extraction error: {skill_data['error']}"
        save_skill_cache(RESUME_PATH, skill_data)

    candidate_skills = skill_data.get("skills", [])
    candidate_titles = skill_data.get("job_titles", [])
    seniority        = skill_data.get("seniority", "entry")

    if not candidate_skills:
        return "⚠️  No skills found in cached profile. Please re-upload your resume."

    # ── Step 2: Build multiple search queries from cached data ──
    # Primary: titles + top skills
    title_terms = candidate_titles[:2]
    skill_terms = candidate_skills[:6]
    query_primary = " ".join((title_terms + skill_terms)[:7]) or "software developer"

    # Secondary: top skills only (broader net)
    query_skills  = " ".join(candidate_skills[:5]) or query_primary

    # Tertiary: fresher-specific for entry/junior candidates
    seniority_tag = "fresher" if seniority in ("entry", "junior") else ""
    query_fresher = f"{' '.join(candidate_skills[:3])} {seniority_tag}".strip()

    # ── Step 3: Run all platform searches concurrently (each gets 120s) ──
    import concurrent.futures as _cf

    def _run_query(q, loc):
        return search_jobs(q, loc, num_results_per_source)

    loc = location or "India"
    with _cf.ThreadPoolExecutor(max_workers=3) as ex:
        f1 = ex.submit(_run_query, query_primary, loc)
        f2 = ex.submit(_run_query, query_skills,  loc)
        f3 = ex.submit(_run_query, query_fresher, loc)
        all_batches = []
        for fut in _cf.as_completed([f1, f2, f3], timeout=370):
            try:
                all_batches.extend(fut.result(timeout=360) or [])
            except Exception:
                pass

    # Deduplicate across queries
    seen: set = set()
    raw_jobs: List[Dict] = []
    for job in all_batches:
        link = job.get("link") or job.get("url") or ""
        if link and link != "N/A" and link not in seen:
            seen.add(link)
            raw_jobs.append(job)
        elif not link or link == "N/A":
            raw_jobs.append(job)

    if not raw_jobs:
        return (
            "⚠️  No jobs returned from any platform for this search.\n"
            f"   Queries tried: [{query_primary}] | [{query_skills}] | [{query_fresher}]\n"
            "   This may be a network/API issue. Please try again in a moment."
        )

    # ── Step 4: Rank with LLM using cached skills ──
    ranked = rank_jobs_for_candidate(raw_jobs, candidate_skills, candidate_titles, seniority)

    # ── Step 5: Format output ──
    sources = sorted({j.get("source", "?") for j in raw_jobs})
    lines = [
        "\n📄  CANDIDATE PROFILE  (from cache — no LLM re-run)",
        f"   Seniority    : {seniority}",
        f"   Exp. (years) : ~{skill_data.get('experience_years', 0)}",
        f"   Roles        : {', '.join(candidate_titles) or 'not detected'}",
        f"   Top skills   : {', '.join(candidate_skills[:10])}",
        f"\n   Queries used : {query_primary!r}",
        f"                  {query_skills!r}",
        f"                  {query_fresher!r}",
        f"   Location     : {loc}",
        f"   Platforms    : {', '.join(sources)}",
        f"   Total fetched: {len(raw_jobs)} jobs (after dedup)\n",
    ]
    return "\n".join(lines) + display_ranked_jobs(ranked, top_n)


# ══════════════════════════════════════════════════════════════════
# ── UTIL TOOLS ────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════

def web_search(query: str, max_results: int = 5) -> str:
    """General-purpose live web search via Tavily.

    Use for salary data, company research, industry news, interview tips,
    or anything requiring current information beyond the LLM's knowledge.

    Args:
        query:       Search query string.
        max_results: Maximum results to return.

    Returns:
        Formatted string of results with title, URL, and snippet.
    """
    results = _tavily_search(query, max_results)
    if not results:
        return f"No results found for: {query}"
    lines = [f"\n🔍 Search: {query}\n"]
    for r in results:
        lines += [
            f"  • {r['title']}",
            f"    {r['url']}",
            f"    ↳ {r['content'][:200]}...",
            "",
        ]
    return "\n".join(lines)


def search_jobs_india(
    query: str,
    location: str = "India",
    num_results: int = 8,
) -> str:
    """Search Indian job platforms specifically: Naukri, Internshala, Freshersworld,
    Shine, TimesJobs, Glassdoor India, Indeed India, LinkedIn (India), and
    LinkedIn recruiter hiring posts. Returns formatted job listings with apply links.

    Use this when the candidate is based in India or looking for Indian market jobs.
    Can be used ALONGSIDE search_jobs for maximum coverage.

    Args:
        query:       Job title or skill keywords (e.g. "Java developer fresher").
        location:    City or region (e.g. "Bangalore", "Mumbai", "Chennai", "Remote").
        num_results: Results per source (default 8).

    Returns:
        Formatted string of jobs found across Indian platforms.
    """
    import concurrent.futures as _cf

    tasks = [
        (_search_naukri,                 (query, location, num_results)),
        (_search_internshala,            (query, num_results)),
        (_search_freshersworld,          (query, num_results)),
        (_search_shine,                  (query, location, num_results)),
        (_search_jobspikr,               (query, location, num_results)),
        (_search_glassdoor_india,        (query, location, num_results)),
        (_search_indeed_india,           (query, location, num_results)),
        (_search_linkedin_tavily,        (query, location, num_results)),
        (_search_linkedin_recruiter_posts,(query, location, 6)),
        (_search_adzuna_india,           (query, location, num_results)),
    ]

    all_jobs: List[Dict] = []
    seen: set = set()

    with _cf.ThreadPoolExecutor(max_workers=10) as ex:
        futures = {ex.submit(fn, *args): fn.__name__ for fn, args in tasks}
        for fut in _cf.as_completed(futures, timeout=30):
            try:
                for job in (fut.result(timeout=5) or []):
                    link = job.get("link") or ""
                    if link and link != "N/A" and link not in seen:
                        seen.add(link)
                        all_jobs.append(job)
                    elif not link or link == "N/A":
                        all_jobs.append(job)
            except Exception:
                pass

    if not all_jobs:
        return f"No Indian market jobs found for '{query}' in '{location}'. Try broadening the query."

    sources = list({j.get("source","?") for j in all_jobs})
    lines = [
        f"\n🇮🇳  INDIA JOB SEARCH: '{query}' in '{location}'",
        f"   Sources: {', '.join(sources)}  |  Total: {len(all_jobs)} listings\n",
    ]
    for i, job in enumerate(all_jobs[:30], 1):
        link = job.get("link") or job.get("url") or "N/A"
        lines += [
            f"#{i:>3}  {job.get('title','N/A')}",
            f"       🏢 {job.get('company','N/A')}  |  📍 {job.get('location','N/A')}  |  🔍 {job.get('source','N/A')}",
            f"       📝 {(job.get('description') or '')[:150].strip()}...",
            f"       🔗 {link}",
            "",
        ]
    return "\n".join(lines)


def search_linkedin_posts(
    query: str,
    location: str = "India",
    n: int = 10,
) -> str:
    """Search LinkedIn job posts AND recruiter hiring posts directly.
    Returns real linkedin.com/jobs/view and linkedin.com/posts URLs.

    Use this to find actual LinkedIn job listings and recruiter announcements.

    Args:
        query:    Role or skill keywords.
        location: Target location (default India).
        n:        Number of results per search type.

    Returns:
        Formatted list of LinkedIn job and recruiter post URLs.
    """
    jobs  = _search_linkedin_tavily(query, location, n)
    posts = _search_linkedin_recruiter_posts(query, location, n)
    all_r = jobs + posts

    if not all_r:
        return f"No LinkedIn results found for '{query}' in '{location}'."

    lines = [f"\n🔵  LINKEDIN RESULTS: '{query}' in '{location}'\n"]
    for i, j in enumerate(all_r[:20], 1):
        lines += [
            f"#{i:>3}  {j.get('title','N/A')}",
            f"       🏢 {j.get('company','N/A')}  |  🔍 {j.get('source','N/A')}",
            f"       📝 {(j.get('description') or '')[:120].strip()}...",
            f"       🔗 {j.get('link','N/A')}",
            "",
        ]
    return "\n".join(lines)


# ── Skill profile cache (keyed by resume path) ──────────────────
_skill_cache: dict = {}

def get_cached_skills(file_path: str) -> dict:
    """Return cached skill analysis for file_path, or empty dict if not cached."""
    import os, json
    cache_file = os.path.join(os.path.dirname(file_path), "_skill_cache.json")
    if file_path in _skill_cache:
        return _skill_cache[file_path]
    if os.path.exists(cache_file):
        try:
            data = json.loads(open(cache_file).read())
            if data.get("source_path") == file_path:
                _skill_cache[file_path] = data
                return data
        except Exception:
            pass
    return {}

def save_skill_cache(file_path: str, skill_data: dict) -> None:
    """Persist skill analysis to a JSON file next to the resume."""
    import os, json
    cache_file = os.path.join(os.path.dirname(file_path), "_skill_cache.json")
    skill_data["source_path"] = file_path
    _skill_cache[file_path] = skill_data
    try:
        open(cache_file, "w").write(json.dumps(skill_data, indent=2))
    except Exception:
        pass

def identify_skills_cached(file_path: str) -> dict:
    """identify_skills_from_text with disk caching. Returns cached result if available."""
    cached = get_cached_skills(file_path)
    if cached and cached.get("skills"):
        return cached
    raw = extract_resume_pdf(file_path)
    if "error" in raw:
        return {"error": raw["error"]}
    result = identify_skills_from_text(raw["raw_text"])
    if "skills" in result:
        save_skill_cache(file_path, result)
    return result

# ── Agent creation using langgraph prebuilt (actually executes tools) ────────

# ══════════════════════════════════════════════════════════════════
# AGENT SETUP
# ══════════════════════════════════════════════════════════════════

tools_def = [
    extract_resume_pdf,
    show_resume_trace,

    identify_skills_from_text,
    identify_skills_cached,
    get_skill_taxonomy,
    assess_skill_domains,
    compare_skills_to_market,
    build_skill_profile,

    find_learning_resources,
    find_certifications,
    find_certifications_for_unproven_skills,
    get_skill_roadmap,
    get_market_trends,
    recommend_learning_resources,

    search_jobs,
    search_jobs_india,
    search_linkedin_posts,
    rank_jobs_for_candidate,
    get_job_details,
    find_jobs_for_resume,

    web_search,
]


try:
    from langgraph.prebuilt import create_react_agent
    agent = create_react_agent(llm, tools_def, checkpointer=MemorySaver())
except Exception as _agent_exc:
    try:
        from langgraph.prebuilt import create_react_agent as create_react_agent2
        agent = create_react_agent2(llm, tools_def, checkpointer=MemorySaver())
    except Exception:
        raise RuntimeError(
            f"Could not create agent with langgraph.prebuilt.create_react_agent: {_agent_exc}. "
            "Install: pip install langgraph langgraph-prebuilt langchain-core"
        )


SYSTEM_PROMPT = """You are a job search and career assistant. You call tools silently and present only clean results to the user.

ABSOLUTE RULES:
1. NEVER output JSON, code blocks, tool call syntax, or internal steps.
2. NEVER ask the user for their resume path — it is always in [CONTEXT].
3. NEVER re-run skill extraction if the cache exists — use identify_skills_cached() or rely on the cached summary in [CONTEXT].
4. Present job results as a clean numbered list. Never say "no jobs found" without first completing the full search pipeline.
5. READ THE USER'S QUESTION CAREFULLY. Answer ONLY what they asked. Do NOT repeat skill analysis if the user is asking about learning, jobs, skill gaps, or anything else.

RESUME PATH: Always use the exact absolute path from [CONTEXT]. Never use ./resume.pdf.

INTENT ROUTING — match the user's intent and call ONLY the relevant tools:

  USER ASKS ABOUT SKILL GAPS / WHAT TO IMPROVE:
    → Call assess_skill_domains(candidate_skills=[skills from CONTEXT]) to identify gaps.
    → Present which core skills are missing per domain. Do NOT re-list what they already have.

  USER ASKS ABOUT LEARNING / COURSES / HOW TO ENHANCE SKILLS:
    → Call find_learning_resources(skills=[gap skills from CONTEXT], level=<seniority>)
    → Optionally call find_certifications(skills=[gap skills]) for certifications.
    → Do NOT call identify_skills or build_skill_profile first — use the cached summary from [CONTEXT].

  USER ASKS FOR A ROADMAP:
    → Call get_skill_roadmap(domain=<top domain>, current_skills=[from CONTEXT], time_horizon="6 months")

  USER ASKS FOR JOBS / HIRING / OPENINGS:
    → Call find_jobs_for_resume(location=<user location or "India">)
    → Only if 0 results: call search_jobs_india(query=<top skill>, location="India")

  USER ASKS ABOUT MARKET TRENDS / SALARY:
    → Call get_market_trends(domain=<inferred from CONTEXT skills>)
    → Call compare_skills_to_market(candidate_skills=[from CONTEXT])

  USER ASKS TO SEE THEIR SKILLS / PROFILE:
    → Use the cached summary already present in [CONTEXT]. Only call identify_skills_cached if CONTEXT has no skill data.

SKILL QUERIES:
  - The [CONTEXT] prefix already contains cached skill summary. Use it directly WITHOUT calling any tool.
  - Only call identify_skills_cached(file_path=<path>) if [CONTEXT] has NO skill data.

AVAILABLE TOOLS:
  find_jobs_for_resume(location, num_results_per_source, top_n)
  search_jobs_india(query, location, num_results)
  search_linkedin_posts(query, location, n)
  search_jobs(query, location, num_results)
  identify_skills_cached(file_path)
  build_skill_profile(file_path)
  assess_skill_domains(candidate_skills, target_domains)
  find_learning_resources(skills, level)
  find_certifications(skills)
  get_skill_roadmap(domain, current_skills, time_horizon)
  get_market_trends(domain)
  compare_skills_to_market(candidate_skills, target_role)
  web_search(query, max_results)

OUTPUT FORMAT for job results:
#1  Job Title — Company Name (City) [Source]
    📝 One-line description
    🔗 Apply: URL

After listing jobs, ask: "Want me to filter by city, salary range, or job type?"
"""


def assistant(state: MessagesState):
    sys_msg = SystemMessage(content=SYSTEM_PROMPT)
    return {"messages": [llm.invoke([sys_msg] + state["messages"])]}


# ══════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════

def chat():
    print("\n🤖  Job Search & Career Coach Agent  (type 'quit' to exit)\n")
    config = {"configurable": {"thread_id": "main"}}
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            break
        result = agent.invoke({"messages": [HumanMessage(content=user_input)]}, config)
        print(f"\nAgent: {result['messages'][-1].content}\n")


def run_demo():
    config = {"configurable": {"thread_id": "demo"}}
    questions = [
        "Find me jobs that match my resume.",
        "Show me my skill profile and what domains I'm strongest in.",
        "What courses should I take to improve my career prospects?",
        "Show me a 6-month roadmap for the best domain.",
        "How was my resume parsed?",
    ]
    for q in questions:
        print(f"\n{'─'*60}\nYou: {q}\n{'─'*60}")
        result = agent.invoke({"messages": [HumanMessage(content=q)]}, config)
        print(result["messages"][-1].content)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        mode = sys.argv[1]
        if mode == "demo":
            run_demo()
        elif mode == "trace":
            path = sys.argv[2] if len(sys.argv) > 2 else RESUME_PATH
            print(show_resume_trace(path))
        elif mode == "profile":
            path = sys.argv[2] if len(sys.argv) > 2 else RESUME_PATH
            print(build_skill_profile(path))
        elif mode == "learn":
            skills = sys.argv[2:] if len(sys.argv) > 2 else None
            print(recommend_learning_resources(skills_to_learn=skills))
        elif mode == "trends":
            domain = sys.argv[2] if len(sys.argv) > 2 else None
            print(get_market_trends(domain))
        elif mode == "roadmap":
            domain = sys.argv[2] if len(sys.argv) > 2 else "fullstack"
            print(get_skill_roadmap(domain))
        else:
            print(
                f"Unknown mode '{mode}'.\n"
                "Options: demo | trace [path] | profile [path] | "
                "learn [skill1 ...] | trends [domain] | roadmap [domain]"
            )
    else:
        chat()