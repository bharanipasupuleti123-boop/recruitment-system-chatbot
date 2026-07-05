# Recruitment Assistant Chatbot

A terminal-based chatbot designed to simplify recruitment workflows. It parses job descriptions, searches candidate resumes, suggests salary benchmarks, and generates interview questions. Built using python, LangGraph, and Google Gemini APIs.

---

## Features
- **Job Description Parsing**: Extracts key details (role, skills, experience) from a raw text file using Google Gemini.
- **Applicant Counter**: Counts resume text files stored in the local resumes folder using simple Python logic.
- **Semantic Candidate Matching**: Ranks candidate resumes using SentenceTransformers and retrieves matches from a persistent ChromaDB database.
- **Job Description Rewriter**: Rewrites job descriptions for different corporate styles (Startup, Enterprise, Remote-first) while keeping key requirements locked.
- **Custom Interview Questions**: Generates candidate-specific technical, behavioral, and project-based questions.
- **Live Salary Benchmarking**: Searches live salary benchmarks using the Tavily API and parses values with Python regex.
- **Human Approval Loop**: Prompts the user to approve or reject the final candidate shortlist in the terminal.

---

## Folder Structure
```text
recruitment_chatbot/
│
├── data/                       # Contains raw job descriptions
│   └── software_engineer_jd.txt
│
├── resumes/                    # Candidate resumes (Plain Text files)
│   ├── resume_1.txt
│   └── ...
│
├── models/                     # Pydantic schemas for data validation
│   └── schemas.py
│
├── graph/                      # LangGraph state machine and routing logic
│   ├── state.py
│   └── workflow.py
│
├── tools/                      # Core backend recruitment operations
│   └── recruitment_tools.py
│
├── chroma_store/               # Persistent ChromaDB vector database directory
│
├── index_resumes.py            # Script to parse and index resumes into ChromaDB
├── main.py                     # Entry point for the terminal chatbot interface
├── requirements.txt            # Python dependencies
└── .env                        # Private API credentials
```

---

## Installation & Setup

1. **Clone or Open the Project Directory**
   Ensure your shell is inside the `recruitment_chatbot/` folder:
   ```powershell
   cd recruitment_chatbot
   ```

2. **Create and Activate Virtual Environment**
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Install Required Packages**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Set Up Environment Variables**
   Create a `.env` file in the root folder and add your Gemini and Tavily keys:
   ```text
   GEMINI_KEY=your_google_gemini_api_key_here
   TAVILY_API_KEY=your_tavily_search_api_key_here
   ```

---

## Running the Project

### 1. Index Candidate Resumes
Before starting the chatbot, index your resumes into the local vector store:
```powershell
python index_resumes.py
```
*Expected output: `Successfully indexed 15 resumes in ChromaDB.`*

### 2. Start the Chatbot
Launch the terminal chatbot session:
```powershell
python main.py
```

---

## Example Chatbot Commands

Once the chatbot starts, type any of the following commands in the prompt:

* **Count candidates database size:**
  ```text
  how many candidates
  ```
* **Parse raw job description:**
  ```text
  parse jd
  ```
* **Retrieve top matching resumes:**
  ```text
  find top candidates
  ```
* **Rewrite job description (Startup style):**
  ```text
  rewrite jd startup
  ```
* **Generate candidate interview questions:**
  ```text
  interview questions
  ```
* **Lookup live salary benchmarking:**
  ```text
  salary for Data Analyst
  ```
* **Finalize the shortlist:**
  ```text
  finalize shortlist
  ```
* **Display help menu:**
  ```text
  help
  ```
* **Close the session:**
  ```text
  exit
  ```
