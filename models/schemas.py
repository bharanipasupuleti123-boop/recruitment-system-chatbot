# schemas.py
from pydantic import BaseModel
from typing import List

class JobDescription(BaseModel):
    role: str
    required_skills: List[str]
    experience: str
