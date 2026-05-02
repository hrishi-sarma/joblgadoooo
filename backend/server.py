import os
import sys
import json
import threading
import traceback
from pathlib import Path
from flask import Flask, request, jsonify, Response, stream_with_context
from flask_cors import CORS
from werkzeug.utils import secure_filename

UPLOAD_FOLDER = Path(__file__).parent / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True)

sys.path.insert(0, str(Path(__file__).parent))

app = Flask(__name__)
CORS(app, origins="*")
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

_agent_module = None
_agent_error = None
_agent_lock = threading.Lock()


def _load_agent():
    global _agent_module, _agent_error
    try:
        import importlib.util
        agent_path = Path(__file__).parent / "langAgent.py"
        if not agent_path.exists():
            _agent_error = f"langAgent.py not found at {agent_path}"
            return
        spec = importlib.util.spec_from_file_location("langAgent", agent_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _agent_module = mod
    except Exception as e:
        _agent_error = f"Failed to load langAgent.py: {traceback.format_exc()}"


_load_agent()


def _require_agent():
    if _agent_error:
        raise RuntimeError(_agent_error)
    if _agent_module is None:
        raise RuntimeError("Agent not loaded")
    return _agent_module


@app.route("/api/health", methods=["GET"])
def health():
    status = {
        "status": "ok",
        "agent_loaded": _agent_module is not None,
        "agent_error": _agent_error,
    }
    return jsonify(status)


@app.route("/api/resume/upload", methods=["POST"])
def upload_resume():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    f = request.files["file"]
    if not f.filename or not f.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported"}), 400

    filename = secure_filename(f.filename)
    save_path = UPLOAD_FOLDER / "resume.pdf"
    f.save(str(save_path))

    try:
        mod = _require_agent()
        mod.RESUME_PATH = str(save_path)
        result = mod.extract_resume_pdf(str(save_path), verbose=True)
        if "error" in result:
            return jsonify({"error": result["error"]}), 422
        # Kick off background skill profiling so the cache is ready
        # before the user asks for jobs — runs in a daemon thread, never blocks upload.
        def _bg_profile(path_str, agent_mod):
            try:
                cached = agent_mod.get_cached_skills(path_str)
                if not cached or not cached.get("skills"):
                    raw2 = agent_mod.extract_resume_pdf(path_str)
                    if "error" not in raw2:
                        skill_data = agent_mod.identify_skills_from_text(raw2["raw_text"])
                        if skill_data.get("skills"):
                            agent_mod.save_skill_cache(path_str, skill_data)
            except Exception:
                pass  # background — never crash the upload response

        import threading as _thr
        _thr.Thread(target=_bg_profile, args=(str(save_path), mod), daemon=True).start()

        return jsonify({
            "success": True,
            "filename": filename,
            "path": str(save_path),
            "contact_info": result.get("contact_info", {}),
            "education": result.get("education", []),
            "experience_lines": result.get("experience_lines", []),
            "char_count": result.get("parse_trace", {}).get("char_count_total", 0),
            "pages": len(result.get("parse_trace", {}).get("pages", [])),
            "profiling_started": True,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/resume/status", methods=["GET"])
def resume_status():
    save_path = UPLOAD_FOLDER / "resume.pdf"
    if not save_path.exists():
        return jsonify({"uploaded": False})
    try:
        mod = _require_agent()
        result = mod.extract_resume_pdf(str(save_path))
        if "error" in result:
            return jsonify({"uploaded": True, "valid": False, "error": result["error"]})
        return jsonify({
            "uploaded": True,
            "valid": True,
            "contact_info": result.get("contact_info", {}),
            "education": result.get("education", []),
        })
    except Exception as e:
        return jsonify({"uploaded": True, "valid": False, "error": str(e)})


@app.route("/api/resume/cache_status", methods=["GET"])
def cache_status():
    """Check if skill profiling cache is ready for the uploaded resume."""
    save_path = UPLOAD_FOLDER / "resume.pdf"
    if not save_path.exists():
        return jsonify({"cached": False, "reason": "no_resume"})
    try:
        mod = _require_agent()
        cached = mod.get_cached_skills(str(save_path.resolve()))
        if cached and cached.get("skills"):
            return jsonify({
                "cached": True,
                "skills_count": len(cached.get("skills", [])),
                "seniority": cached.get("seniority", "unknown"),
                "job_titles": cached.get("job_titles", []),
                "top_skills": cached.get("skills", [])[:8],
            })
        return jsonify({"cached": False, "reason": "profiling_in_progress"})
    except Exception as e:
        return jsonify({"cached": False, "reason": str(e)})


@app.route("/api/profile/build", methods=["POST"])
def build_profile():
    save_path = UPLOAD_FOLDER / "resume.pdf"
    if not save_path.exists():
        return jsonify({"error": "No resume uploaded yet"}), 400
    try:
        mod = _require_agent()
        data = request.get_json(silent=True) or {}
        target_domains = data.get("target_domains") or None
        force_refresh  = data.get("force_refresh", False)

        # Use disk-cached skill data if available and not forcing refresh
        cached = {}
        if hasattr(mod, "get_cached_skills") and not force_refresh:
            cached = mod.get_cached_skills(str(save_path))

        if cached and cached.get("skills"):
            skill_data = cached
        else:
            raw = mod.extract_resume_pdf(str(save_path))
            if "error" in raw:
                return jsonify({"error": raw["error"]}), 422
            skill_data = mod.identify_skills_from_text(raw["raw_text"])
            if "error" in skill_data:
                return jsonify({"error": skill_data["error"]}), 422
            # Persist to disk cache
            if hasattr(mod, "save_skill_cache"):
                mod.save_skill_cache(str(save_path), skill_data)

        candidate_skills = skill_data.get("skills", [])
        skills_with_evidence = skill_data.get("skills_with_evidence", [])
        # Pass evidence-weighted skill list to scoring if available
        scoring_input = skills_with_evidence if skills_with_evidence else candidate_skills
        assessment = mod.assess_skill_domains(scoring_input, target_domains)
        market = mod.compare_skills_to_market(
            candidate_skills,
            target_role=(skill_data.get("job_titles") or [None])[0],
        )

        return jsonify({
            "skill_data": skill_data,
            "assessment": assessment,
            "market": market,
            "from_cache": bool(cached and cached.get("skills")),
        })
    except Exception as e:
        return jsonify({"error": traceback.format_exc()}), 500


@app.route("/api/profile/skills", methods=["POST"])
def extract_skills():
    save_path = UPLOAD_FOLDER / "resume.pdf"
    if not save_path.exists():
        return jsonify({"error": "No resume uploaded yet"}), 400
    try:
        mod = _require_agent()
        raw = mod.extract_resume_pdf(str(save_path))
        if "error" in raw:
            return jsonify({"error": raw["error"]}), 422
        skill_data = mod.identify_skills_from_text(raw["raw_text"])
        return jsonify(skill_data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/profile/domains", methods=["POST"])
def assess_domains():
    save_path = UPLOAD_FOLDER / "resume.pdf"
    if not save_path.exists():
        return jsonify({"error": "No resume uploaded yet"}), 400
    try:
        mod = _require_agent()
        data = request.get_json(silent=True) or {}
        candidate_skills = data.get("skills")
        target_domains = data.get("target_domains") or None

        if not candidate_skills:
            raw = mod.extract_resume_pdf(str(save_path))
            if "error" in raw:
                return jsonify({"error": raw["error"]}), 422
            skill_data = mod.identify_skills_from_text(raw["raw_text"])
            candidate_skills = skill_data.get("skills", [])

        result = mod.assess_skill_domains(candidate_skills, target_domains)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": traceback.format_exc()}), 500


@app.route("/api/profile/market", methods=["POST"])
def market_compare():
    try:
        mod = _require_agent()
        data = request.get_json(silent=True) or {}
        skills = data.get("skills", [])
        target_role = data.get("target_role")
        location = data.get("location", "")
        result = mod.compare_skills_to_market(skills, target_role, location)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/profile/cert_suggestions", methods=["POST"])
def cert_suggestions():
    """Return certification suggestions for all claim_only skills."""
    save_path = UPLOAD_FOLDER / "resume.pdf"
    if not save_path.exists():
        return jsonify({"error": "No resume uploaded yet"}), 400
    try:
        mod = _require_agent()
        cached = {}
        if hasattr(mod, "get_cached_skills"):
            cached = mod.get_cached_skills(str(save_path)) or {}
        # If cache lacks evidence data, re-extract
        if not cached.get("skills_with_evidence"):
            raw = mod.extract_resume_pdf(str(save_path))
            if "error" in raw:
                return jsonify({"error": raw["error"]}), 422
            cached = mod.identify_skills_from_text(raw["raw_text"])
            if hasattr(mod, "save_skill_cache"):
                mod.save_skill_cache(str(save_path), cached)
        swe = cached.get("skills_with_evidence", [])
        result = mod.find_certifications_for_unproven_skills(swe)
        return jsonify({"cert_suggestions": result})
    except Exception as e:
        return jsonify({"error": traceback.format_exc()}), 500


@app.route("/api/profile/job_gaps", methods=["POST"])
def job_gaps():
    """Analyze skill gaps for a user-defined job goal."""
    save_path = UPLOAD_FOLDER / "resume.pdf"
    if not save_path.exists():
        return jsonify({"error": "No resume uploaded yet"}), 400
    try:
        mod = _require_agent()
        data = request.get_json(silent=True) or {}
        job_type         = data.get("job_type", "").strip()
        experience_level = data.get("experience_level", "entry")
        location         = data.get("location", "")
        work_mode        = data.get("work_mode", "")
        if not job_type:
            return jsonify({"error": "job_type is required"}), 400
        cached = {}
        if hasattr(mod, "get_cached_skills"):
            cached = mod.get_cached_skills(str(save_path)) or {}
        if not cached.get("skills"):
            raw = mod.extract_resume_pdf(str(save_path))
            if "error" in raw:
                return jsonify({"error": raw["error"]}), 422
            cached = mod.identify_skills_from_text(raw["raw_text"])
            if hasattr(mod, "save_skill_cache"):
                mod.save_skill_cache(str(save_path), cached)
        candidate_skills = cached.get("skills", [])
        result = mod.analyze_gaps_for_job_goal(
            candidate_skills, job_type, experience_level, location, work_mode
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": traceback.format_exc()}), 500


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    message = data.get("message", "").strip()
    if not message:
        return jsonify({"error": "No message provided"}), 400

    try:
        mod = _require_agent()
        save_path = UPLOAD_FOLDER / "resume.pdf"
        resume_path_str = str(save_path.resolve())

        if save_path.exists():
            mod.RESUME_PATH = resume_path_str

            # Patch __defaults__ on every function whose default file_path
            # still points to the old module-level constant
            fns_to_patch = [
                "extract_resume_pdf", "show_resume_trace", "build_skill_profile",
                "recommend_learning_resources", "find_jobs_for_resume",
            ]
            for fn_name in fns_to_patch:
                fn = getattr(mod, fn_name, None)
                if fn is None or not fn.__defaults__:
                    continue
                defaults = list(fn.__defaults__)
                changed = False
                for i, d in enumerate(defaults):
                    if isinstance(d, str) and d.endswith("resume.pdf"):
                        defaults[i] = resume_path_str
                        changed = True
                if changed:
                    fn.__defaults__ = tuple(defaults)

            # Pull cached skill summary to give agent instant context
            cached_skills_ctx = ""
            if hasattr(mod, "get_cached_skills"):
                cached = mod.get_cached_skills(resume_path_str)
                if cached and cached.get("skills"):
                    titles = ", ".join(cached.get("job_titles", [])[:3]) or "unknown"
                    top_skills = ", ".join(cached.get("skills", [])[:15])
                    seniority = cached.get("seniority", "unknown")
                    cached_skills_ctx = (
                        f" Cached skill summary — titles: [{titles}], "
                        f"seniority: {seniority}, top skills: [{top_skills}]. "
                        f"Use identify_skills_cached(\"{resume_path_str}\") for full data."
                    )

            # Inject the real path + cached context so the agent never guesses
            augmented = (
                f"[CONTEXT: The resume PDF is at: {resume_path_str}."
                f"{cached_skills_ctx}"
                f" Use this exact absolute path for ALL file_path arguments."
                f" Do NOT use ./resume.pdf or any relative path."
                f" IMPORTANT: Answer ONLY the user's specific question below."
                f" Do NOT repeat skill extraction or profile analysis unless explicitly asked.] "
                f"{message}"
            )
        else:
            augmented = (
                f"[CONTEXT: No resume has been uploaded yet.] {message}"
            )

        from langchain_core.messages import HumanMessage
        import concurrent.futures as _cf
        import time as _time

        msg_lower = message.lower()

        # ── Intent detection: bypass agent for learning/gap queries ──────
        # These intents are reliably served by calling tools directly,
        # avoiding the LLM's tendency to default back to skill listing.
        LEARNING_KEYWORDS = [
            "learn", "course", "tutorial", "video", "resource", "study",
            "improve", "enhance", "bridge", "upskill", "skill gap", "gap",
            "certif", "roadmap", "how to get better", "how can i improve",
            "what should i learn", "ways to", "methods", "how do i bridge",
            "recommendations", "suggest", "what to learn",
        ]
        GAP_KEYWORDS = [
            "skill gap", "gap", "missing", "what am i lacking", "what do i need",
            "what skills", "weaknesses", "where am i weak",
        ]
        is_learning_request = any(w in msg_lower for w in LEARNING_KEYWORDS)
        is_gap_request      = any(w in msg_lower for w in GAP_KEYWORDS)
        is_job_request      = any(w in msg_lower for w in
            ["job", "hiring", "work", "position", "role", "recruit",
             "opening", "vacancy", "apply", "opportunity", "find me"])

        # Direct tool dispatch — skip the agent for deterministic intents
        if (is_learning_request or is_gap_request) and not is_job_request:
            cached = mod.get_cached_skills(resume_path_str) if hasattr(mod, "get_cached_skills") else {}
            if not cached or not cached.get("skills"):
                raw2 = mod.extract_resume_pdf(resume_path_str)
                cached = mod.identify_skills_from_text(raw2.get("raw_text", "")) if "error" not in raw2 else {}
                if cached.get("skills"):
                    mod.save_skill_cache(resume_path_str, cached)

            candidate_skills = cached.get("skills", [])
            seniority = cached.get("seniority", "entry")
            level_map = {"entry": "beginner", "junior": "beginner", "mid": "intermediate",
                         "mid-senior": "intermediate", "senior": "advanced", "lead": "advanced"}
            level = level_map.get(seniority, "beginner")

            import concurrent.futures as _cf2

            # Run assess_skill_domains with a 60s timeout
            with _cf2.ThreadPoolExecutor(max_workers=1) as _ex2:
                _af = _ex2.submit(mod.assess_skill_domains, candidate_skills)
                try:
                    assessment = _af.result(timeout=60)
                except Exception:
                    assessment = {"recommendations": [], "domains_scored": []}

            top_rec    = assessment.get("recommendations", [{}])[0] if assessment.get("recommendations") else {}
            gap_skills = top_rec.get("core_missing", [])[:5]
            if not gap_skills:
                gap_skills = top_rec.get("advanced_missing", [])[:4] or candidate_skills[:5]
            top_domain = top_rec.get("domain", gap_skills[0] if gap_skills else "software development")

            if is_gap_request and not is_learning_request:
                lines = ["Here are the skill gaps identified across your strongest career domains:\n"]
                for ds in assessment.get("recommendations", [])[:3]:
                    missing = ds.get("core_missing", [])
                    domain  = ds.get("domain", "").upper()
                    score   = ds.get("overall_score", 0)
                    lines.append(f"**{domain}** (fit score: {score}%)")
                    if missing:
                        lines.append("Core skills to add: " + ", ".join(missing))
                    else:
                        lines.append("No major core gaps — focus on advanced skills.")
                    lines.append("")
                return jsonify({"reply": "\n".join(lines)})
            else:
                # Run resources, certs, roadmap concurrently with a shared 120s timeout
                def _get_resources():
                    return mod.find_learning_resources(gap_skills, level=level)
                def _get_certs():
                    return mod.find_certifications(gap_skills[:3])
                def _get_roadmap():
                    return mod.get_skill_roadmap(
                        top_domain,
                        current_skills=top_rec.get("core_have", []),
                        time_horizon="6 months",
                    )
                with _cf2.ThreadPoolExecutor(max_workers=3) as _ex3:
                    _rf = _ex3.submit(_get_resources)
                    _cf3 = _ex3.submit(_get_certs)
                    _rmf = _ex3.submit(_get_roadmap)
                    resources = _rf.result(timeout=120) if not _rf.exception() else ""
                    certs     = _cf3.result(timeout=120) if not _cf3.exception() else ""
                    roadmap   = _rmf.result(timeout=120) if not _rmf.exception() else ""
                reply = "\n\n".join(filter(None, [resources, certs, roadmap]))
                if not reply.strip():
                    reply = "⚠️ Could not fetch learning resources right now. Please try again in a moment."
                return jsonify({"reply": reply})
        # ── End direct dispatch ──────────────────────────────────────────

        config = {"configurable": {"thread_id": data.get("thread_id", "ui-main")}}

        TIMEOUT_SECS = 420 if is_job_request else 90

        def _invoke():
            return mod.agent.invoke(
                {"messages": [HumanMessage(content=augmented)]}, config
            )

        def _extract_reply(result):
            """Extract the last non-empty AI text message from the agent result.
            
            The agent can end its loop with a ToolMessage (tool result) as the
            final message rather than an AIMessage — in that case .content is
            either empty or raw tool output. We scan backwards to find the last
            AIMessage with real text content.
            """
            from langchain_core.messages import AIMessage, ToolMessage
            messages = result.get("messages", [])
            
            # Walk backwards looking for a non-empty AIMessage
            for msg in reversed(messages):
                if isinstance(msg, AIMessage):
                    text = (msg.content or "").strip()
                    if text:
                        return text
                    # AIMessage with empty text but has tool_calls — agent called
                    # a tool as its last action without producing a text summary.
                    # Fall through to synthesise from tool results below.
            
            # Fallback: collect all tool results and build a summary reply
            tool_outputs = []
            for msg in messages:
                if isinstance(msg, ToolMessage):
                    c = (msg.content or "").strip()
                    if c and len(c) > 20:
                        tool_outputs.append(c)
            
            if tool_outputs:
                # Return the last (most recent) substantial tool output directly
                return tool_outputs[-1]
            
            # Nothing usable found
            return None

        start = _time.time()
        with _cf.ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(_invoke)
            try:
                result = fut.result(timeout=TIMEOUT_SECS)
                reply = _extract_reply(result)
                
                if not reply:
                    # Agent completed but produced no output — run the job search
                    # directly as a fallback so the user always gets something
                    try:
                        direct = mod.find_jobs_for_resume(location="India")
                        reply = direct if direct.strip() else "⚠️ The agent completed but produced no output. Please try again."
                    except Exception as fallback_err:
                        reply = f"⚠️ Agent produced no output. Fallback error: {fallback_err}"

            except _cf.TimeoutError:
                elapsed = round(_time.time() - start)
                mins = TIMEOUT_SECS // 60
                if is_job_request:
                    # On timeout, try to get partial results directly
                    try:
                        direct = mod.find_jobs_for_resume(location="India")
                        if direct and "Total fetched" in direct and "0 jobs" not in direct:
                            reply = f"⏱ Agent timed out after {elapsed}s — here are direct search results:\n\n{direct}"
                        else:
                            raise ValueError("no results")
                    except Exception:
                        reply = (
                            f"⏱ Job search hit the {mins}-minute limit ({elapsed}s elapsed).\n\n"
                            f"All 18 platforms were queried but responses were too slow.\n\n"
                            f"Try:\n"
                            f"• Ask again — platforms cache and respond faster on retry\n"
                            f"• Add a city: \"Find me jobs in Bangalore\"\n"
                            f"• Be specific: \"Find Java developer fresher jobs\""
                        )
                else:
                    reply = f"⏱ Request timed out after {elapsed}s. Please try again."
        return jsonify({"reply": reply})
    except Exception as e:
        return jsonify({"error": traceback.format_exc()}), 500


@app.route("/api/jobs/search", methods=["POST"])
def search_jobs():
    try:
        mod = _require_agent()
        data = request.get_json(silent=True) or {}
        location = data.get("location", "")
        num_results = data.get("num_results", 10)
        top_n = data.get("top_n", 20)
        save_path = UPLOAD_FOLDER / "resume.pdf"
        if not save_path.exists():
            return jsonify({"error": "No resume uploaded yet"}), 400

        mod.RESUME_PATH = str(save_path)
        raw = mod.extract_resume_pdf(str(save_path))
        if "error" in raw:
            return jsonify({"error": raw["error"]}), 422

        skill_data = mod.identify_skills_from_text(raw["raw_text"])
        candidate_skills = skill_data.get("skills", [])
        candidate_titles = skill_data.get("job_titles", [])
        seniority = skill_data.get("seniority", "entry")

        query = " ".join((candidate_titles[:2] + candidate_skills[:5])[:6]) or "software developer"
        raw_jobs = mod.search_jobs(query, location, num_results)
        ranked = mod.rank_jobs_for_candidate(raw_jobs, candidate_skills, candidate_titles, seniority)

        return jsonify({
            "jobs": ranked[:top_n],
            "total": len(raw_jobs),
            "query": query,
        })
    except Exception as e:
        return jsonify({"error": traceback.format_exc()}), 500


@app.route("/api/learning/recommend", methods=["POST"])
def recommend_learning():
    try:
        mod = _require_agent()
        data = request.get_json(silent=True) or {}
        skills = data.get("skills")
        level = data.get("level", "auto")
        time_horizon = data.get("time_horizon", "6 months")
        save_path = UPLOAD_FOLDER / "resume.pdf"
        result = mod.recommend_learning_resources(
            skills_to_learn=skills,
            file_path=str(save_path) if save_path.exists() else mod.RESUME_PATH,
            level=level,
            time_horizon=time_horizon,
        )
        return jsonify({"result": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/trends", methods=["POST"])
def market_trends():
    try:
        mod = _require_agent()
        data = request.get_json(silent=True) or {}
        domain = data.get("domain")
        location = data.get("location", "")
        result = mod.get_market_trends(domain, location)
        return jsonify({"result": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting Job Search Agent API on port {port}")
    print(f"Agent loaded: {_agent_module is not None}")
    if _agent_error:
        print(f"Agent error: {_agent_error}")
    app.run(host="0.0.0.0", port=port, debug=False)