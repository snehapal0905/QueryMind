"""Whose data a request may touch.

Every table with user data inherits `Owned`. One session hook adds "owner_id = current owner" to every
query on those tables, including lookups by id, and new rows get the owner automatically. Routes and
tools therefore cannot forget the check. With accounts on and nobody signed in, queries match nothing
and writes fail.
"""
from __future__ import annotations

from contextvars import ContextVar

from sqlalchemy import Integer, event
from sqlalchemy.orm import Mapped, ORMExecuteState, Session, mapped_column, with_loader_criteria

from app.config import settings

LOCAL = 0  # the only owner when accounts are off
_owner: ContextVar[int | None] = ContextVar("querymind_owner", default=None)


def owner() -> int | None:
    return _owner.get() if settings.accounts else LOCAL


def _required_owner() -> int:
    who = owner()
    if who is None:
        raise PermissionError("No signed-in user for this change.")
    return who


class act_as:
    """`with act_as(user_id): ...`"""

    def __init__(self, user_id: int | None):
        self.user_id = user_id

    def __enter__(self):
        self.token = _owner.set(self.user_id)

    def __exit__(self, *exc):
        _owner.reset(self.token)


class Owned:
    owner_id: Mapped[int] = mapped_column(Integer, default=_required_owner, server_default="0", index=True)


@event.listens_for(Session, "do_orm_execute")
def _only_own_rows(state: ORMExecuteState) -> None:
    if state.is_column_load:  # refreshing a row this session already loaded
        return
    who = owner()
    who = -1 if who is None else who
    state.statement = state.statement.options(
        with_loader_criteria(Owned, lambda cls: cls.owner_id == who, include_aliases=True))
