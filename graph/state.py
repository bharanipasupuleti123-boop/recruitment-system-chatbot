# state.py
from pydantic import BaseModel
from typing import List, Dict, Any

class RecruitmentState(BaseModel):
    query: str
    response: str
    job_description: Dict[str, Any] = {}
    candidates: List[Dict[str, Any]] = []
    shortlist: List[Dict[str, Any]] = []
    current_action: str = ""
    resume_text: str = ""
    style: str = "Startup"
    human_approved: bool = False
