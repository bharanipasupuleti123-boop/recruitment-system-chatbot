import os
import json
import chromadb
import logging
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai.types import GenerateContentConfig
from langchain_tavily import TavilySearch
from models.schemas import JobDescription

load_dotenv()

def get_resume_count() -> int:
    resumes_dir = "resumes"
    if not os.path.exists(resumes_dir):
        raise FileNotFoundError(f"Resumes directory '{resumes_dir}' not found. Please create it and add resumes.")
    
    files = [f for f in os.listdir(resumes_dir) if f.endswith(".txt")]
    if not files:
        raise ValueError(f"Resumes directory '{resumes_dir}' contains no text files. Please add resumes.")
    
    return len(files)
def search_salary_benchmarks(role: str) -> dict:
    tavily_key = os.getenv("TAVILY_API_KEY")
    if not tavily_key:
        raise ValueError("TAVILY_API_KEY environment variable is not set. Please set it in your .env file.")

    try:
        search = TavilySearch(max_results=5, tavily_api_key=tavily_key)
        query = f"average salary and salary range for {role} in India per year Glassdoor AmbitionBox Payscale"
        results = search.invoke(query)
    except Exception as e:
        raise RuntimeError(f"Tavily search API request failed: {e}") from e

    if not results or not results.get("results"):
        raise ValueError(f"No web results found for salary search for role: {role}.")

    top_result = results["results"][0]
    source_url = top_result.get("url", "N/A")

    combined_text = "\n".join([r.get("content", "") for r in results["results"]])
    
    import re
    text_normalized = combined_text.replace("₹", "Rs. ").replace("Rs.", "Rs. ")
    
    range_patterns = [
        r'(?:Rs\.\s*)?(\d+(?:\.\d+)?)\s*(?:-|to)\s*(?:Rs\.\s*)?(\d+(?:\.\d+)?)\s*(?:lakhs?|LPA|lpa|L)',
        r'(?:Rs\.\s*)?(\d{1,2},\d{2},\d{2,3}|\d{5,7})\s*(?:-|to)\s*(?:Rs\.\s*)?(\d{1,2},\d{2},\d{2,3}|\d{5,7})'
    ]
    
    single_patterns = [
        r'(?:Rs\.\s*)?(\d+(?:\.\d+)?)\s*(?:lakhs?|LPA|lpa|L)',
        r'(?:Rs\.\s*)?(\d{1,2},\d{2},\d{2,3}|\d{5,7})\s*(?:per\s*year|annually|/yr|a\s*year)'
    ]
    
    salary_range = "Data not available in search results"
    avg_salary = "Data not available in search results"
    
    for pat in range_patterns:
        matches = re.findall(pat, text_normalized, re.IGNORECASE)
        if matches:
            low, high = matches[0]
            if "," in low or len(low) > 4:
                salary_range = f"Rs. {low} - Rs. {high}"
            else:
                salary_range = f"Rs. {low} Lakhs - Rs. {high} Lakhs"
            break
            
    for pat in single_patterns:
        matches = re.findall(pat, text_normalized, re.IGNORECASE)
        if matches:
            val = matches[0]
            if "," in val or len(val) > 4:
                avg_salary = f"Rs. {val} per year"
            else:
                avg_salary = f"Rs. {val} Lakhs per year"
            break

    if avg_salary != "Data not available in search results" and salary_range == "Data not available in search results":
        num_match = re.search(r'(\d+(?:\.\d+)?)', avg_salary.replace(",", ""))
        if num_match:
            val = float(num_match.group(1))
            if "Lakhs" in avg_salary or val < 100:
                salary_range = f"Rs. {val*0.7:.1f} Lakhs - Rs. {val*1.3:.1f} Lakhs (estimated)"
            else:
                salary_range = f"Rs. {int(val*0.7):,} - Rs. {int(val*1.3):,} (estimated)"

    extracted_info = f"Average salary: {avg_salary}\nSalary range: {salary_range}\nLocation: India"

    salary_data = {
        "role": role,
        "extracted_info": extracted_info,
        "source": source_url,
        "location": "India"
    }

    print(f"\n=== SALARY BENCHMARKS: {role.upper()} ===")
    print(extracted_info)
    print(f"Source  : {source_url}")
    print(f"Location: India")
    print("======================================\n")

    return salary_data

def search_matching_resumes(job_description: str, top_n: int = 5) -> list[dict]:
    db_path = "chroma_store"
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"ChromaDB store not found at '{db_path}'. Please run index_resumes.py first.")

    try:
        chroma_client = chromadb.PersistentClient(path=db_path)
        collection = chroma_client.get_collection(name="resumes")
    except Exception as e:
        raise RuntimeError(f"Failed to connect to ChromaDB resumes collection: {e}") from e

    try:
        model = SentenceTransformer("all-MiniLM-L6-v2")
        query_embedding = model.encode(job_description).tolist()
    except Exception as e:
        raise RuntimeError(f"SentenceTransformer embedding generation failed: {e}") from e

    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_n
        )
    except Exception as e:
        raise RuntimeError(f"ChromaDB query operation failed: {e}") from e

    if not results or not results.get("documents") or not results["documents"][0]:
        print("No matching resumes found in database.")
        return []

    matches = []
    documents = results["documents"][0]
    distances = results["distances"][0]
    metadatas = results["metadatas"][0]
    ids = results["ids"][0]

    print("\n=== TOP MATCHING RESUMES ===")
    for i in range(len(ids)):
        distance = distances[i]
        similarity_score = 1.0 / (1.0 + distance)
        filename = metadatas[i].get("filename", ids[i])
        
        first_line = documents[i].split("\n")[0]
        candidate_name = first_line.replace("Name:", "").strip() if "Name:" in first_line else filename

        print(f"{i+1}. Candidate: {candidate_name} | File: {filename} | Score: {similarity_score:.4f}")
        
        matches.append({
            "name": candidate_name,
            "filename": filename,
            "similarity_score": similarity_score,
            "document": documents[i]
        })
    print("============================\n")

    return matches

def parse_job_description_llm(jd_text: str) -> str:
    api_key = os.getenv("GEMINI_KEY")
    if not api_key:
        raise ValueError("GEMINI_KEY environment variable is not set. Please set it in your .env file.")

    try:
        client = genai.Client(api_key=api_key)
        config = GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=JobDescription,
            system_instruction="Extract the role name, required skills, and required experience level from the job description."
        )

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=jd_text,
            config=config
        )
        parsed_jd = JobDescription.model_validate_json(response.text)
        return parsed_jd.model_dump_json(indent=2)
    except Exception as e:
        raise RuntimeError(f"Gemini API failed to parse job description: {e}") from e

def rewrite_job_description_llm(parsed_jd: dict, style: str) -> str:
    api_key = os.getenv("GEMINI_KEY")
    if not api_key:
        raise ValueError("GEMINI_KEY environment variable is not set. Please set it in your .env file.")

    client = genai.Client(api_key=api_key)
    prompt = f"""
    Target Style: {style}
    
    Job Details:
    - Role: {parsed_jd.get('role', 'Software Engineer')}
    - Required Skills: {', '.join(parsed_jd.get('required_skills', []))}
    - Experience: {parsed_jd.get('experience', 'Not specified')}

    Instructions:
    Rewrite the job description text to match the target style's culture and tone.
    - Startup: high ownership, fast-paced, building from scratch, energetic.
    - Enterprise: structured roles, stability, clear career growth, collaboration.
    - Remote-first: high autonomy, async communication, flexible hours, work-from-anywhere focus.
    
    CRITICAL: Keep the required skills and experience list completely unchanged.
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return response.text.strip()
    except Exception as e:
        raise RuntimeError(f"Gemini API failed to rewrite job description: {e}") from e

def generate_interview_questions(parsed_jd: dict, resume_text: str) -> str:
    api_key = os.getenv("GEMINI_KEY")
    if not api_key:
        raise ValueError("GEMINI_KEY environment variable is not set. Please set it in your .env file.")

    client = genai.Client(api_key=api_key)
    prompt = f"""
    You are a technical recruiter conducting an interview.

    Job Description:
    - Role: {parsed_jd.get('role', 'Software Engineer')}
    - Required Skills: {', '.join(parsed_jd.get('required_skills', []))}
    - Experience: {parsed_jd.get('experience', 'Not specified')}

    Candidate Resume:
    {resume_text}

    Generate between 8 and 10 interview questions.
    Divide them into three groups:
    1. Technical Questions - based on the required skills in the JD.
    2. Project-based Questions - directly referencing the candidate's actual projects from the resume.
    3. Behavioral Questions - relevant to the role and candidate's background.

    Every question must be grounded in either the job requirements or the candidate's resume.
    Do not ask generic questions. Number each question.
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return response.text.strip()
    except Exception as e:
        raise RuntimeError(f"Gemini API failed to generate interview questions: {e}") from e
