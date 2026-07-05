# main.py
import sys
import subprocess

def auto_use_venv():
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    venv_dir = os.path.join(script_dir, ".venv")
    if not os.path.exists(venv_dir):
        return

    real_prefix = os.path.normcase(os.path.normpath(sys.prefix))
    real_venv = os.path.normcase(os.path.normpath(venv_dir))
    
    if real_prefix != real_venv:
        if sys.platform == "win32":
            venv_python = os.path.join(venv_dir, "Scripts", "python.exe")
        else:
            venv_python = os.path.join(venv_dir, "bin", "python")
            
        if os.path.exists(venv_python):
            sys.exit(subprocess.call([venv_python] + sys.argv))

auto_use_venv()
import os
import warnings
import logging
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HUGGINGFACE_HUB_VERBOSITY"] = "error"
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore")

from dotenv import load_dotenv
from graph.workflow import chatbot_graph
from graph.state import RecruitmentState

load_dotenv()

BANNER = """
============================================================
          RECRUITMENT ASSISTANT CHATBOT
           Powered by LangGraph + Gemini
============================================================"""

COMMANDS = """
  AVAILABLE COMMANDS
  ------------------
  parse jd                    Parse the job description
  how many candidates         Count resumes in the database
  find top candidates         Search and shortlist matching resumes
  rewrite jd startup          Rewrite JD in Startup style
  rewrite jd enterprise       Rewrite JD in Enterprise style
  rewrite jd remote           Rewrite JD in Remote-first style
  interview questions         Generate interview questions
  salary for <role>           Search salary for a specific role
  finalize shortlist          Review and approve shortlist
  help                        Show this help message
  exit                        Exit the chatbot
------------------------------------------------------------"""

def separator():
    print("------------------------------------------------------------")

def section(title: str):
    print(f"\n[ {title.upper()} ]")
    print("-" * 40)

def build_state(query: str, session: dict) -> RecruitmentState:
    style = "Startup"
    if "enterprise" in query.lower():
        style = "Enterprise"
    elif "remote" in query.lower():
        style = "Remote-first"

    return RecruitmentState(
        query=query,
        response="",
        job_description=session.get("job_description", {}),
        candidates=session.get("candidates", []),
        shortlist=session.get("shortlist", []),
        current_action="",
        resume_text=session.get("resume_text", ""),
        style=style,
        human_approved=False
    )

def update_session(session: dict, result: dict):
    if result.get("job_description"):
        session["job_description"] = result["job_description"]
    if result.get("candidates"):
        session["candidates"] = result["candidates"]
    if result.get("shortlist"):
        session["shortlist"] = result["shortlist"]

def main():
    print(BANNER)
    print(COMMANDS)
    print("  TIP: Type the role after 'salary for' e.g. 'salary for Data Analyst'")
    print("============================================================\n")

    session = {}

    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ["exit", "quit"]:
                separator()
                print("  Thank you for using the Recruitment Chatbot. Goodbye!")
                separator()
                break

            if user_input.lower() == "help":
                print(COMMANDS)
                continue

            separator()

            state = build_state(user_input, session)

            result = chatbot_graph.invoke(state)

            update_session(session, result)

            response = result.get("response", "").strip()
            if response:
                section("Chatbot Response")
                print(response)

            separator()
            print()

        except KeyboardInterrupt:
            print("\n")
            separator()
            print("  Session ended. Goodbye!")
            separator()
            break
        except FileNotFoundError as e:
            separator()
            print("\n[FILE ERROR]")
            print(f"Details: {e}")
            print("Action Needed: Please check if the requested file/directory exists.")
            separator()
            print()
        except ValueError as e:
            separator()
            print("\n[VALIDATION / INPUT ERROR]")
            print(f"Details: {e}")
            print("Action Needed: Please provide valid parameters or initialize the data.")
            separator()
            print()
        except RuntimeError as e:
            separator()
            print("\n[API / RUNTIME FAILURE]")
            if "quota exceeded" in str(e).lower() or "429" in str(e) or "resource_exhausted" in str(e).lower():
                print("Details: Your Gemini API Key has exceeded its daily free tier quota limit.")
                print("Action Needed: Please use a different Gemini API key, upgrade your plan, or wait for the quota to reset in '.env'.")
            else:
                print(f"Details: {e}")
                print("Action Needed: Check internet connectivity, check API keys in .env, or try again later.")
            separator()
            print()
        except Exception as e:
            separator()
            print("\n[UNEXPECTED SYSTEM ERROR]")
            print(f"Error Type: {type(e).__name__}")
            print(f"Details: {e}")
            separator()
            print()

if __name__ == "__main__":
    main()
