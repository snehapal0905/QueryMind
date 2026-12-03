"""Run-time dependencies handed to every node (not part of the serialisable state)."""
from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.database.models import Dataset


@dataclass
class RunContext:
    dataset: Dataset
    db: Session | None = None
    agent_run_id: int | None = None
