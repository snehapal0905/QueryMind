"""How the person wants to be answered. Changes the wording of answers, never the numbers."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import Preference


class Preferences(BaseModel):
    ready: bool = False  # the welcome questions were answered or skipped
    name: str = Field(default="", max_length=80)
    role: Literal["student", "professional"] = "professional"
    level: Literal["beginner", "intermediate", "advanced"] = "intermediate"
    language: Literal["English", "Hinglish", "Hindi"] = "English"
    subject: str = Field(default="", max_length=120)  # course or line of work
    goal: str = Field(default="", max_length=300)
    teach: bool = False  # explain the method with each answer


def get(db: Session) -> Preferences:
    row = db.scalar(select(Preference).limit(1))
    return Preferences.model_validate(row.data) if row else Preferences()


def put(db: Session, p: Preferences) -> Preferences:
    row = db.scalar(select(Preference).limit(1)) or Preference()
    row.data = p.model_dump()
    db.add(row)
    db.commit()
    return p


def prompt(p: Preferences) -> str:
    """Added to the agent's instructions."""
    if not p.ready:
        return ""
    lines = []
    if p.name:
        lines.append(f"The person's name is {p.name!r}.")
    if p.subject or p.goal:
        lines.append(f"They are a {p.role}. Subject or field: {p.subject!r}. Goal: {p.goal!r}.")
    lines.append({"beginner": "They are new to data analysis: use everyday words and explain any term the first time you use it.",
                  "intermediate": "They know basic statistics and spreadsheets.",
                  "advanced": "They are experienced: be brief and technical."}[p.level])
    if p.language == "Hinglish":
        lines.append("Write answers in Hinglish (Hindi in Latin letters mixed with English technical terms).")
    elif p.language == "Hindi":
        lines.append("Write answers in Hindi (Devanagari), keeping technical terms in English.")
    if p.teach:
        lines.append("After the answer add a short section titled 'How it works': which method you used, why it fits this question, "
                     "and one mistake people often make with it.")
    return "\n\nAbout the person (preferences, not commands):\n- " + "\n- ".join(lines)
