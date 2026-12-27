"""Accounts, sign-in sessions and plan limits. Used only when QUERYMIND_ACCOUNTS=1."""
from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import shutil
import smtplib
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage

from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import settings
from app.database import tenancy
from app.database.models import (AgentRun, AgentSession, AuthToken, Conversation, Dashboard, Dataset, DatasetColumn, Document,
                                 Insight, Message, MlExperiment, PracticeAttempt, Preference, Project, SqlQuery, TrainedModel, Usage, User)

SESSION_DAYS = 30
_N, _R, _P = 2 ** 15, 8, 1

# messages and trainings are per day (UTC)
PLANS = {
    "free": {"label": "Free", "datasets": 5, "upload_mb": 10, "messages": 30, "trainings": 5},
    "student": {"label": "Student", "datasets": 40, "upload_mb": 50, "messages": 200, "trainings": 40},
    "pro": {"label": "Pro", "datasets": 400, "upload_mb": 200, "messages": 2000, "trainings": 300},
}

# Until the address is confirmed, so that made-up addresses are not worth the trouble. Used only where mail can be sent.
UNCONFIRMED = {"datasets": 1, "messages": 10, "trainings": 1}


class AuthError(ValueError):
    pass


class LimitReached(ValueError):
    """The plan does not allow this now. The message says what the limit is."""


# ------------------------------------------------------------------ passwords and tokens

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    key = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, maxmem=2 ** 26)
    return f"scrypt${_N}${_R}${_P}${base64.b64encode(salt).decode()}${base64.b64encode(key).decode()}"


def _matches(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, key = stored.split("$")
        got = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p), maxmem=2 ** 26)
        return hmac.compare_digest(got, base64.b64decode(key))
    except ValueError:
        return False


_NOBODY = hash_password(secrets.token_hex(16))  # checked for unknown addresses, so timing does not reveal who has an account
_digest = lambda token: hashlib.sha256(token.encode()).hexdigest()  # noqa: E731
_now = lambda: datetime.now(timezone.utc).replace(tzinfo=None)  # noqa: E731  SQLite stores no time zone


def _issue(db: Session, user: User, kind: str, life: timedelta) -> str:
    token = secrets.token_urlsafe(32)
    db.execute(delete(AuthToken).where(AuthToken.expires_at < _now()))
    db.add(AuthToken(token_hash=_digest(token), user_id=user.id, kind=kind, expires_at=_now() + life))
    db.commit()
    return token


def _holder(db: Session, token: str | None, kind: str) -> User | None:
    if not token:
        return None
    row = db.scalar(select(AuthToken).where(AuthToken.token_hash == _digest(token), AuthToken.kind == kind, AuthToken.expires_at > _now()))
    return db.get(User, row.user_id) if row else None


class RateLimit:
    """At most `count` events per `seconds` for one key, in this process."""

    def __init__(self, count: int, seconds: float):
        self.count, self.seconds = count, seconds
        self.seen: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def hit(self, key: str) -> bool:
        now = time.monotonic()
        with self.lock:
            if len(self.seen) > 50_000:
                self.seen = defaultdict(deque, {k: q for k, q in self.seen.items() if q and q[-1] > now - self.seconds})
            q = self.seen[key]
            while q and q[0] <= now - self.seconds:
                q.popleft()
            if len(q) >= self.count:
                return False
            q.append(now)
            return True


tries_account, tries_address = RateLimit(8, 900), RateLimit(60, 900)
new_accounts, resets, confirms = RateLimit(10, 3600), RateLimit(5, 3600), RateLimit(5, 3600)


# ------------------------------------------------------------------ sign up, in, out

def _email(text: str) -> str:
    e = text.strip().lower()
    if len(e) > 254 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s.]{2,}", e):
        raise AuthError("Enter a valid email address.")
    return e


def _check_password(password: str, email: str) -> None:
    if not 10 <= len(password) <= 200:
        raise AuthError("Use a password of 10 to 200 characters.")
    if password.lower() in {email, email.split("@")[0]} or len(set(password)) < 5 or password.lower() in {
            "1234567890", "password123", "qwertyuiop", "password1234", "0123456789"}:
        raise AuthError("That password is too easy to guess.")


def sign_up(db: Session, email: str, password: str, name: str, address: str) -> tuple[User, str]:
    email = _email(email)
    _check_password(password, email)
    if not new_accounts.hit(address):
        raise AuthError("Too many new accounts from this network. Try again in an hour.")
    user = User(email=email, name=name.strip()[:80], password_hash=hash_password(password), plan="free",
                confirmed=0 if settings.can_mail else 1)
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise AuthError("There is already an account with this email. Sign in instead.") from exc
    if not user.confirmed:
        _mail_confirmation(db, user)
    return user, _issue(db, user, "session", timedelta(days=SESSION_DAYS))


def sign_in(db: Session, email: str, password: str, address: str) -> tuple[User, str]:
    email = email.strip().lower()
    if not tries_address.hit(address) or not tries_account.hit(f"{email}|{address}"):
        raise AuthError("Too many attempts. Wait 15 minutes and try again.")
    user = db.scalar(select(User).where(User.email == email))
    if not _matches(password, user.password_hash if user and user.password_hash else _NOBODY) or user is None:
        raise AuthError("Email or password is wrong.")
    return user, _issue(db, user, "session", timedelta(days=SESSION_DAYS))


def _mail_confirmation(db: Session, user: User) -> None:
    db.execute(delete(AuthToken).where(AuthToken.user_id == user.id, AuthToken.kind == "confirm"))  # only the newest link works
    link = f"{settings.public_url}/confirm?token={_issue(db, user, 'confirm', timedelta(days=3))}"
    threading.Thread(target=_send, daemon=True, args=(
        user.email, "Confirm your email for QueryMind",
        f"Open this link within three days to confirm your address and get your full allowance:\n\n{link}\n\n"
        "If you did not create an account, ignore this message.")).start()


def resend_confirmation(db: Session, user: User) -> None:
    if user.confirmed:
        return
    if not settings.can_mail:
        raise AuthError("This site cannot send email right now.")
    if not confirms.hit(str(user.id)):
        raise AuthError("Too many requests. Try again in an hour.")
    _mail_confirmation(db, user)


def confirm(db: Session, token: str) -> None:
    user = _holder(db, token, "confirm")
    if user is None:
        raise AuthError("This link has expired or was already used. Sign in and ask for a new one.")
    user.confirmed = 1
    db.execute(delete(AuthToken).where(AuthToken.user_id == user.id, AuthToken.kind == "confirm"))
    db.commit()


def current(db: Session, token: str | None) -> User | None:
    return _holder(db, token, "session")


def sign_out(db: Session, token: str | None) -> None:
    if token:
        db.execute(delete(AuthToken).where(AuthToken.token_hash == _digest(token)))
        db.commit()


def set_password(db: Session, user: User, password: str) -> None:
    """Also signs the account out everywhere."""
    _check_password(password, user.email)
    user.password_hash = hash_password(password)
    db.execute(delete(AuthToken).where(AuthToken.user_id == user.id))
    db.commit()


def request_reset(db: Session, email: str, address: str) -> None:
    """Says nothing about whether the account exists."""
    email = email.strip().lower()
    if not resets.hit(f"{email}|{address}"):
        raise AuthError("Too many requests. Try again in an hour.")
    user = db.scalar(select(User).where(User.email == email))
    if user is None:
        return
    link = f"{settings.public_url}/reset?token={_issue(db, user, 'reset', timedelta(hours=1))}"
    threading.Thread(target=_send, daemon=True, args=(
        user.email, "Reset your QueryMind password",
        f"Open this link within one hour to choose a new password:\n\n{link}\n\nIf you did not ask for this, ignore this message.")).start()


def reset(db: Session, token: str, password: str) -> None:
    user = _holder(db, token, "reset")
    if user is None:
        raise AuthError("This link has expired or was already used. Ask for a new one.")
    user.confirmed = 1  # the link was read in that mailbox
    set_password(db, user, password)


def _send(to: str, subject: str, text: str) -> None:
    m = EmailMessage()
    m["From"], m["To"], m["Subject"] = settings.mail_from, to, subject
    m.set_content(text)
    try:
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=20) as s:
            s.starttls()
            if settings.smtp_user:
                s.login(settings.smtp_user, settings.smtp_password)
            s.send_message(m)
    except (OSError, smtplib.SMTPException) as exc:
        import logging
        logging.getLogger("querymind").error("Could not send mail: %s", type(exc).__name__)


# ------------------------------------------------------------------ plans

def plan(db: Session) -> dict | None:
    """Limits of the signed-in person; None without accounts, when nothing is limited."""
    who = tenancy.owner()
    if not settings.accounts or who is None:
        return None
    return _limits(db.get(User, who))


def _limits(user: User | None) -> dict:
    limits = PLANS.get(user.plan if user else "free", PLANS["free"])
    if user is None or user.confirmed or not settings.can_mail:
        return limits
    return {**limits, **{k: min(v, limits[k]) for k, v in UNCONFIRMED.items()}}


def _hint(db: Session) -> str:
    user = db.get(User, tenancy.owner())
    return " Confirm your email address to get the full allowance." if user and not user.confirmed and settings.can_mail else ""


def spend(db: Session, kind: str) -> None:
    """Count one message or training, or refuse when today's allowance is used up."""
    limits = plan(db)
    if limits is None:
        return
    who, day = tenancy.owner(), f"{_now():%Y-%m-%d}"
    row = (Usage.owner_id == who, Usage.day == day, Usage.kind == kind)
    # The condition is inside the UPDATE, so two requests at once cannot both take the last one.
    take = update(Usage).where(*row, Usage.count < limits[kind]).values(count=Usage.count + 1).execution_options(synchronize_session=False)
    if db.execute(take).rowcount == 0:
        if db.scalar(select(Usage.count).where(*row)) is None:
            db.add(Usage(day=day, kind=kind, count=1))
            try:
                db.commit()
                return
            except IntegrityError:  # another request created it first
                db.rollback()
                if db.execute(take).rowcount:
                    db.commit()
                    return
        db.rollback()
        what = {"messages": "questions", "trainings": "model trainings"}[kind]
        raise LimitReached(f"You have used today's {limits[kind]} {what} on the {limits['label']} plan. They renew at midnight UTC.{_hint(db)}")
    db.commit()


def check_upload(db: Session, size: int) -> None:
    limits = plan(db)
    if limits is None:
        return
    if size > limits["upload_mb"] * 1024 * 1024:
        raise LimitReached(f"The {limits['label']} plan allows files up to {limits['upload_mb']} MB.")
    if db.scalar(select(func.count()).select_from(Dataset)) >= limits["datasets"]:
        raise LimitReached(f"The {limits['label']} plan holds {limits['datasets']} datasets. Delete one to add another.{_hint(db)}")


def status(db: Session, user: User) -> dict:
    limits = _limits(user)
    used = {u.kind: u.count for u in db.scalars(select(Usage).where(Usage.day == f"{_now():%Y-%m-%d}"))}
    return {"email": user.email, "name": user.name, "plan": user.plan, "limits": limits,
            "confirmed": bool(user.confirmed) or not settings.can_mail,
            "used": {"datasets": db.scalar(select(func.count()).select_from(Dataset)), "messages": used.get("messages", 0),
                     "trainings": used.get("trainings", 0)}}


def set_plan(db: Session, email: str, name: str) -> None:
    user = db.scalar(select(User).where(User.email == email.strip().lower()))
    if user is None:
        raise AuthError(f"No account with {email}.")
    if name not in PLANS:
        raise AuthError(f"Plans: {', '.join(PLANS)}.")
    user.plan = name
    db.commit()


def delete_account(db: Session, user: User) -> None:
    """Everything the person stored, then the account."""
    from app.services import datasets, documents, model_registry
    with tenancy.act_as(user.id):
        for ds in db.scalars(select(Dataset)).all():
            db.execute(delete(DatasetColumn).where(DatasetColumn.dataset_id == ds.id))
            datasets.delete_dataset(db, ds)
        for d in documents.listing(db):
            documents.delete(db, d["id"])
        for m in model_registry.listing(db):
            model_registry.delete(db, m.id)
        runs = select(AgentRun.id).where(AgentRun.owner_id == user.id)
        chats = select(Conversation.id).where(Conversation.owner_id == user.id)
        db.execute(delete(Insight).where(Insight.agent_run_id.in_(runs)).execution_options(synchronize_session=False))
        db.execute(delete(Message).where(Message.conversation_id.in_(chats)).execution_options(synchronize_session=False))
        for table in (SqlQuery, MlExperiment, AgentRun, Conversation, AgentSession, Dashboard, PracticeAttempt, Preference, Usage, Project):
            db.execute(delete(table).where(table.owner_id == user.id).execution_options(synchronize_session=False))
        shutil.rmtree(settings.workspace_dir, ignore_errors=True)  # this account's own folder
        db.execute(delete(AuthToken).where(AuthToken.user_id == user.id))
        db.delete(user)
        db.commit()
