import os
import json
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from graph.state import RecruitmentState
from tools.recruitment_tools import (
    parse_job_description_llm,
    get_resume_count,
    search_matching_resumes,
    rewrite_job_description_llm,
    generate_interview_questions,
    search_salary_benchmarks
)

load_dotenv()

ROUTE_KEYWORDS = {
    "parse_jd": [
        "parse", "read jd", "load jd", "job description", "jd text",
        "extract jd", "analyse jd", "analyze jd", "jd"
    ],
    "count_candidates": [
        "how many", "count", "total resumes", "number of candidates",
        "how much", "applicants count", "resume count"
    ],
    "retrieve_candidates": [
        "top candidates", "best candidates", "matching resumes",
        "find candidates", "search resumes", "rank", "shortlist candidates",
        "who matches", "retrieve", "resumes", "resume"
    ],
    "rewrite_jd": [
        "rewrite", "rephrase", "startup style", "enterprise style",
        "remote style", "remote-first", "change tone", "modify jd"
    ],
    "interview_questions": [
        "interview questions", "questions for", "generate questions",
        "ask candidate", "interview", "technical questions", "about",
        "tell me about", "info on", "profile of"
    ],
    "salary_search": [
        "salary", "pay", "compensation", "ctc", "package",
        "how much does", "salary range", "salary benchmark"
    ],
    "finalize_shortlist": [
        "finalize", "final list", "confirm shortlist", "approve candidates",
        "select candidates", "shortlist done", "lock candidates"
    ]
}

def classify_query_llm(query: str) -> str:
    api_key = os.getenv("GEMINI_KEY")
    if not api_key:
        return "unknown"
        
    prompt = f"""
    You are a classification assistant for a recruitment chatbot.
    Classify the user's query into exactly one of these 7 workflow actions, or "unknown":
    
    - parse_jd: The user explicitly wants to parse, read, extract, or analyze a job description (JD) (e.g., "parse jd", "please read the jd").
    - count_candidates: The user wants to know the number of resumes or count candidates in the database (e.g., "how many candidates", "count resumes").
    - retrieve_candidates: The user explicitly wants to search, retrieve, rank, or find the top matching candidates/resumes (e.g., "find top candidates", "retrieve matching resumes").
      Note: Conversational statements/acknowledgments like "Here's the JD and resumes" or "I have uploaded the files" do NOT ask to find/retrieve/search candidates yet, so they should be classified as "unknown".
    - rewrite_jd: The user wants to rewrite or rephrase the job description (e.g., "rewrite in startup style", "rephrase jd").
    - interview_questions: The user wants to generate interview questions for a candidate (e.g., "generate interview questions for Priya").
    - salary_search: The user wants to search for salary benchmarks or ranges for a role (e.g., "salary for Software Engineer").
    - finalize_shortlist: The user wants to finalize, confirm, or approve the current shortlist (e.g., "finalize shortlist", "approve candidates").
    - unknown: The query does not ask for any of the above actions, or is a statement, greeting, or general question (e.g., "Hello", "Here's the JD and resumes.", "Who are you?", "Ok", "Sure").
    
    User Query: "{query}"
    
    Response format: Return ONLY the action name from the list above. Do not include any other text, punctuation, or explanation.
    """
    
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        action = response.text.strip().lower()
        valid_actions = {
            "parse_jd", "count_candidates", "retrieve_candidates", 
            "rewrite_jd", "interview_questions", "salary_search", 
            "finalize_shortlist", "unknown"
        }
        if action in valid_actions:
            return action
    except Exception:
        pass
    return "unknown"


def classify_query(query: str) -> str:
    llm_action = classify_query_llm(query)
    if llm_action != "unknown":
        return llm_action

    query_lower = query.lower()
    candidate_synonyms = ["candidate", "resume", "applicant", "cv", "profile", "people"]
    
    has_parse_verb = any(w in query_lower for w in ["parse", "extract", "analyse", "analyze", "read", "load"])
    has_jd_noun = any(w in query_lower for w in ["jd", "job description", "job"])
    if has_parse_verb and has_jd_noun:
        return "parse_jd"
        
    # count_candidates
    has_count_verb = any(w in query_lower for w in ["how many", "count", "total", "number of"])
    has_resume_noun = any(w in query_lower for w in candidate_synonyms)
    if has_count_verb and (has_resume_noun or query_lower.strip() in ["how many", "count"]):
        return "count_candidates"
        
    # retrieve_candidates
    has_retrieve_verb = any(w in query_lower for w in ["find", "search", "rank", "shortlist", "retrieve", "get", "match", "best", "top"])
    has_candidate_noun = any(w in query_lower for w in candidate_synonyms)
    if has_retrieve_verb and has_candidate_noun:
        return "retrieve_candidates"
        
    # rewrite_jd
    has_rewrite_verb = any(w in query_lower for w in ["rewrite", "rephrase", "modify", "change"])
    has_rewrite_noun = any(w in query_lower for w in ["jd", "job description", "style", "startup", "enterprise", "remote"])
    has_style_direct = any(w in query_lower for w in ["startup style", "enterprise style", "remote style", "remote-first"])
    if (has_rewrite_verb and has_rewrite_noun) or has_style_direct:
        return "rewrite_jd"
        
    # interview_questions
    if any(w in query_lower for w in ["interview", "question", "ask candidate"]):
        return "interview_questions"
        
    # salary_search
    if any(w in query_lower for w in ["salary", "pay", "compensation", "ctc", "package"]):
        return "salary_search"
        
    # finalize_shortlist
    if any(w in query_lower for w in ["finalize", "confirm", "approve", "lock"]):
        return "finalize_shortlist"
        
    return "unknown"


def router_node(state: RecruitmentState):
    action = classify_query(state.query)
    return {"current_action": action}


def parse_jd_node(state: RecruitmentState):
    jd_path = os.path.join("data", "software_engineer_jd.txt")
    if not os.path.exists(jd_path):
        raise FileNotFoundError(f"Job Description file not found at '{jd_path}'. Please create it first.")
    
    with open(jd_path, "r", encoding="utf-8") as f:
        jd_text = f.read().strip()
    
    if not jd_text:
        raise ValueError(f"Job Description file at '{jd_path}' is empty. Please add job requirements.")

    result = parse_job_description_llm(jd_text)
    parsed = json.loads(result)
    
    if "error" in parsed:
        raise RuntimeError(f"Gemini JD Parser failed: {parsed['error']}")

    print(f"[Parse JD] Role parsed: {parsed.get('role')}")
    return {"job_description": parsed, "response": result}


def count_candidates_node(state: RecruitmentState):
    count = get_resume_count()
    response = f"Total resumes in the database: {count}"
    print(f"[Count] {response}")
    return {"response": response}


def retrieve_candidates_node(state: RecruitmentState):
    if state.job_description:
        jd_text = json.dumps(state.job_description)
    else:
        jd_text = state.query

    matches = search_matching_resumes(jd_text, top_n=5)
    response = f"Found {len(matches)} matching candidates."
    return {"candidates": matches, "shortlist": matches, "response": response}


def rewrite_jd_node(state: RecruitmentState):
    jd = state.job_description
    if not jd:
        raise ValueError("No parsed Job Description available to rewrite. Please run 'parse jd' first.")

    style = state.style
    valid_styles = ["Startup", "Enterprise", "Remote-first"]
    if style not in valid_styles:
        raise ValueError(f"Invalid company style '{style}'. Choose one of: {valid_styles}")

    result = rewrite_job_description_llm(jd, style)
    print(f"[Rewrite JD] Style applied: {style}")
    return {"response": result}


def interview_questions_node(state: RecruitmentState):
    jd = state.job_description
    if not jd:
        jd = {"role": "Software Engineer", "required_skills": [], "experience": "Not specified"}

    resume = ""
    candidate_name = ""

    # Check if a specific candidate name is in the user query
    resumes_dir = "resumes"
    if os.path.exists(resumes_dir):
        files = [f for f in os.listdir(resumes_dir) if f.endswith(".txt")]
        for file in files:
            file_path = os.path.join(resumes_dir, file)
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            
            # Extract first line (Name: <Name>)
            first_line = content.split("\n")[0]
            name = first_line.replace("Name:", "").strip() if "Name:" in first_line else file.replace(".txt", "")
            
            # If the candidate's name is mentioned in the query, use this resume
            if name.lower() in state.query.lower():
                resume = content
                candidate_name = name
                print(f"[Interview Questions] Matching query name found: {candidate_name}")
                break

    if not resume:
        if state.shortlist:
            resume = state.shortlist[0].get("document", "")
            candidate_name = state.shortlist[0].get("name", "top candidate")
            print(f"[Interview Questions] Generating for top candidate: {candidate_name}")
        else:
            if not os.path.exists(resumes_dir):
                raise FileNotFoundError(f"Resumes directory '{resumes_dir}' not found.")
            files = [f for f in os.listdir(resumes_dir) if f.endswith(".txt")]
            if not files:
                raise ValueError("No candidate resumes found in the resumes folder to generate questions.")
            resume_path = os.path.join(resumes_dir, files[0])
            with open(resume_path, "r", encoding="utf-8") as f:
                resume = f.read()
            candidate_name = files[0]
            print(f"[Interview Questions] Generating for candidate in file: {files[0]}")

    result = generate_interview_questions(jd, resume)
    return {"response": f"Interview Questions for {candidate_name}:\n\n{result}"}


def get_jd_file_role() -> str:
    import os
    jd_path = os.path.join("data", "software_engineer_jd.txt")
    if os.path.exists(jd_path):
        try:
            with open(jd_path, "r", encoding="utf-8") as f:
                first_line = f.readline().strip()
            if first_line.lower().startswith("role:"):
                return first_line[5:].strip()
        except Exception:
            pass
    return "Software Engineer"


def extract_role_from_query(query: str, current_jd_role: str = "") -> str:
    query_lower = query.lower()
    
    referring_to_current = any(phrase in query_lower for phrase in ["this role", "this job", "this position", "the role", "the job", "the position", "current role", "current job"])
    if referring_to_current and current_jd_role:
        return current_jd_role
        
    stop_phrases = [
        "salary expectations for", "salary expectations of", "salary expectation for", "salary expectation of",
        "salary range for", "salary range of", "salary benchmark for", "salary benchmark of",
        "salary for", "salary of", "salary details for", "salary details of",
        "pay for", "pay of", "compensation for", "compensation of",
        "ctc for", "ctc of", "package for", "package of",
        "what is the salary for", "what is the salary of", "what is the pay for",
        "what is the compensation for", "average salary for", "average salary of",
        "average pay for", "salary expectations", "salary benchmark",
        "salary range", "salary details", "average salary", "average pay",
        "salary", "pay", "compensation", "ctc", "package"
    ]
    stop_phrases.sort(key=len, reverse=True)
    
    cleaned = query_lower
    for phrase in stop_phrases:
        if phrase in cleaned:
            cleaned = cleaned.replace(phrase, "")
            
    cleaned = cleaned.replace("?", "").replace(".", "").replace("!", "").strip()
    words = cleaned.split()
    
    stop_words = {"for", "of", "the", "a", "in", "about", "to", "expectations", "range", "benchmark", "expected", "expecting", "what", "is", "what's", "are", "show", "get", "find", "give", "me", "tell", "search", "about"}
    words = [w for w in words if w not in stop_words]
    
    extracted_role = " ".join(words).strip()
    if len(extracted_role) > 2:
        return extracted_role.title()
        
    return current_jd_role if current_jd_role else "Software Engineer"


def salary_search_node(state: RecruitmentState):
    current_role = ""
    if state.job_description:
        current_role = state.job_description.get("role", "")
    if not current_role:
        current_role = get_jd_file_role()
        
    role = extract_role_from_query(state.query, current_role)
    result = search_salary_benchmarks(role)
    response = result.get("extracted_info", "Salary data not available.")
    return {"response": response}


def human_approval_node(state: RecruitmentState):
    if not state.shortlist:
        raise ValueError("No candidate shortlist available. Please search candidates first (e.g. 'find top candidates').")

    print("\n[Human Approval] Review the current shortlist:")
    print("----------------------------------------------")
    for i, c in enumerate(state.shortlist, 1):
        score = c.get('similarity_score', 0)
        name = c.get('name', 'Unknown')
        filename = c.get('filename', '')
        print(f"  {i}. {name} ({filename}) | Match Score: {score:.4f}")
    print("----------------------------------------------")

    user_input = input("\nDo you want to finalize this shortlist? (yes/no): ").strip().lower()
    if user_input not in ["yes", "y", "no", "n"]:
        raise ValueError("Invalid choice. Please answer exactly with 'yes' or 'no'.")

    approved = user_input in ["yes", "y"]
    if approved:
        print("[Human Approval] Shortlist finalized successfully.")
    else:
        print("[Human Approval] Shortlist rejected. Returning to candidate selection...")

    return {
        "human_approved": approved,
        "response": "Shortlist finalized." if approved else "Shortlist rejected."
    }


def after_approval_route(state: RecruitmentState):
    if state.human_approved:
        return END
    return "retrieve_candidates"


def decide_next_node(state: RecruitmentState):
    action_map = {
        "parse_jd": "parse_jd",
        "count_candidates": "count_candidates",
        "retrieve_candidates": "retrieve_candidates",
        "rewrite_jd": "rewrite_jd",
        "interview_questions": "interview_questions",
        "salary_search": "salary_search",
        "finalize_shortlist": "human_approval",
        "unknown": "unknown"
    }
    return action_map.get(state.current_action, END)


def check_setup_status() -> str:
    import os
    jd_path = os.path.join("data", "software_engineer_jd.txt")
    if os.path.exists(jd_path):
        try:
            with open(jd_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
            if content:
                jd_status = "Loaded successfully (non-empty)"
            else:
                jd_status = "Found, but it is empty (data/software_engineer_jd.txt)"
        except Exception:
            jd_status = "Found, but could not read (data/software_engineer_jd.txt)"
    else:
        jd_status = "Missing (data/software_engineer_jd.txt)"

    resumes_dir = "resumes"
    if os.path.exists(resumes_dir):
        try:
            files = [f for f in os.listdir(resumes_dir) if f.endswith(".txt")]
            resumes_status = f"{len(files)} resume(s) found in 'resumes' folder"
        except Exception:
            resumes_status = "Folder exists, but could not list files"
    else:
        resumes_status = "Missing ('resumes' folder)"

    return f"- Job Description: {jd_status}\n- Resumes: {resumes_status}"


def find_candidate_resume(query: str) -> tuple[str, str] | None:
    import os
    import difflib
    
    resumes_dir = "resumes"
    if not os.path.exists(resumes_dir):
        return None
        
    query_lower = query.lower()
    query_words = [w.strip(".,?!;:") for w in query_lower.split()]
    
    candidates = []
    
    for file in os.listdir(resumes_dir):
        if file.endswith(".txt"):
            file_path = os.path.join(resumes_dir, file)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                if not content:
                    continue
                first_line = content.split("\n")[0]
                name = first_line.replace("Name:", "").strip() if "Name:" in first_line else file.replace(".txt", "")
                candidates.append((name, content))
            except Exception:
                pass
    for name, content in candidates:
        name_lower = name.lower()
        if name_lower in query_lower:
            return name, content
    for name, content in candidates:
        name_parts = name.lower().split()
        for part in name_parts:
            if len(part) > 2 and part in query_words:
                return name, content
    for name, content in candidates:
        name_parts = name.lower().split()
        for part in name_parts:
            if len(part) > 2:
                matches = difflib.get_close_matches(part, query_words, n=1, cutoff=0.75)
                if matches:
                    return name, content
                    
    return None


def unknown_node(state: RecruitmentState):
    candidate_info = find_candidate_resume(state.query)
    
    api_key = os.getenv("GEMINI_KEY")
    if api_key:
        try:
            from google import genai
            client = genai.Client(api_key=api_key)
            
            if candidate_info:
                candidate_name, resume_content = candidate_info
                prompt = f"""
                You are a helpful recruitment chatbot assistant.
                The user sent the following query: "{state.query}"
                
                We found the following resume for the candidate {candidate_name}:
                {resume_content}
                
                Based ONLY on the candidate's resume above, provide a helpful, direct, and concise response to the user's query.
                Do not perform any other recruitment tasks. Just answer their query about the candidate directly.
                """
            else:
                prompt = f"""
                You are a helpful recruitment chatbot assistant.
                The user sent the following query: "{state.query}"
                
                Provide a helpful, direct, and concise response to the user's query.
                Do not perform any recruitment tasks (like parsing JDs, retrieving candidates, generating questions, etc.) unless requested.
                Just respond to their message directly and let them know what commands they can use if they want to perform an action.
                """
                
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            return {"response": response.text}
        except Exception:
            pass

    query_lower = state.query.lower()
    
    if candidate_info:
        candidate_name, resume_content = candidate_info
        response = (
            f"Here are the details from {candidate_name}'s resume:\n"
            "--------------------------------------------------\n"
            f"{resume_content}\n"
            "--------------------------------------------------"
        )
        return {"response": response}
        
    words = [w.strip(".,?!;:") for w in query_lower.split()]
    greetings = ["hi", "hello", "hey", "greetings", "good morning", "good afternoon"]
    if any(w in greetings for w in words):
        response = (
            "Hi there! I am your Recruitment Assistant Chatbot.\n"
            "How can I help you today? Type 'help' to see the list of available commands."
        )
        return {"response": response}
        
    setup_keywords = ["jd", "resume", "resumes", "candidate", "candidates", "file", "files", "folder", "arrange", "ready", "done", "upload"]
    if any(kw in query_lower for kw in setup_keywords):
        status_info = check_setup_status()
        response = (
            "I have verified your local files and setup:\n"
            f"{status_info}\n\n"
            "To proceed, you can use these commands:\n"
            "- 'parse jd'\n"
            "- 'find top candidates'\n"
            "- 'how many candidates'"
        )
        return {"response": response}

    response = (
        "I did not understand that command.\n"
        "Type 'help' to see the list of available commands."
    )
    return {"response": response}



builder = StateGraph(RecruitmentState)

builder.add_node("router", router_node)
builder.add_node("parse_jd", parse_jd_node)
builder.add_node("count_candidates", count_candidates_node)
builder.add_node("retrieve_candidates", retrieve_candidates_node)
builder.add_node("rewrite_jd", rewrite_jd_node)
builder.add_node("interview_questions", interview_questions_node)
builder.add_node("salary_search", salary_search_node)
builder.add_node("human_approval", human_approval_node)
builder.add_node("unknown", unknown_node)

builder.add_edge(START, "router")

builder.add_conditional_edges(
    "router",
    decide_next_node,
    {
        "parse_jd": "parse_jd",
        "count_candidates": "count_candidates",
        "retrieve_candidates": "retrieve_candidates",
        "rewrite_jd": "rewrite_jd",
        "interview_questions": "interview_questions",
        "salary_search": "salary_search",
        "human_approval": "human_approval",
        "unknown": "unknown",
        END: END
    }
)

builder.add_edge("parse_jd", END)
builder.add_edge("count_candidates", END)
builder.add_edge("rewrite_jd", END)
builder.add_edge("interview_questions", END)
builder.add_edge("salary_search", END)
builder.add_edge("unknown", END)

builder.add_edge("retrieve_candidates", END)

builder.add_conditional_edges(
    "human_approval",
    after_approval_route,
    {
        END: END,
        "retrieve_candidates": "retrieve_candidates"
    }
)

chatbot_graph = builder.compile()
