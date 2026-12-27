"""Sign up, sign in, plan status and preferences."""
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.services import accounts, preferences

COOKIE = "querymind_session"
router = APIRouter(prefix="/api", tags=["account"])


class SignUp(BaseModel):
    email: str = Field(max_length=300)
    password: str = Field(max_length=300)
    name: str = Field(default="", max_length=80)


class SignIn(BaseModel):
    email: str = Field(max_length=300)
    password: str = Field(max_length=300)


class Forgot(BaseModel):
    email: str = Field(max_length=300)


class Reset(BaseModel):
    token: str = Field(max_length=200)
    password: str = Field(max_length=300)


class Token(BaseModel):
    token: str = Field(max_length=200)


class ChangePassword(BaseModel):
    current: str = Field(max_length=300)
    new: str = Field(max_length=300)


class Confirm(BaseModel):
    password: str = Field(max_length=300)


def _on() -> None:
    if not settings.accounts:
        raise HTTPException(status_code=404, detail="Accounts are not used on this installation.")


def _address(request: Request) -> str:
    return request.client.host if request.client else "?"


def _cookie(response: Response, token: str) -> None:
    response.set_cookie(COOKIE, token, max_age=accounts.SESSION_DAYS * 86400, httponly=True, samesite="lax",
                        secure=settings.public_url.startswith("https://"), path="/")


def _user(request: Request, db: Session):
    user = accounts.current(db, request.cookies.get(COOKIE))
    if user is None:
        raise HTTPException(status_code=401, detail="Sign in first.")
    return user


def _try(fn, *args):
    try:
        return fn(*args)
    except accounts.AuthError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/auth/me")
def me(request: Request, db: Session = Depends(get_db)) -> dict:
    """What the web app needs before it shows anything."""
    if not settings.accounts:
        return {"accounts": False, "user": None}
    user = accounts.current(db, request.cookies.get(COOKIE))
    return {"accounts": True, "can_reset": settings.can_mail, "plans": accounts.PLANS,
            "user": accounts.status(db, user) if user else None}


@router.post("/auth/signup", dependencies=[Depends(_on)])
def signup(body: SignUp, request: Request, response: Response, db: Session = Depends(get_db)) -> dict:
    user, token = _try(accounts.sign_up, db, body.email, body.password, body.name, _address(request))
    _cookie(response, token)
    return {"email": user.email}


@router.post("/auth/signin", dependencies=[Depends(_on)])
def signin(body: SignIn, request: Request, response: Response, db: Session = Depends(get_db)) -> dict:
    user, token = _try(accounts.sign_in, db, body.email, body.password, _address(request))
    _cookie(response, token)
    return {"email": user.email}


@router.post("/auth/signout", dependencies=[Depends(_on)])
def signout(request: Request, response: Response, db: Session = Depends(get_db)) -> dict:
    accounts.sign_out(db, request.cookies.get(COOKIE))
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}


@router.post("/auth/forgot", dependencies=[Depends(_on)])
def forgot(body: Forgot, request: Request, db: Session = Depends(get_db)) -> dict:
    if not settings.can_mail:
        raise HTTPException(status_code=400, detail="This site cannot send email yet. Ask its administrator to reset your password.")
    _try(accounts.request_reset, db, body.email, _address(request))
    return {"ok": True}


@router.post("/auth/reset", dependencies=[Depends(_on)])
def reset(body: Reset, db: Session = Depends(get_db)) -> dict:
    _try(accounts.reset, db, body.token, body.password)
    return {"ok": True}


@router.post("/auth/confirm", dependencies=[Depends(_on)])
def confirm(body: Token, db: Session = Depends(get_db)) -> dict:
    """Called by the page the link opens, not by the link itself: mail scanners open links and would use it up."""
    _try(accounts.confirm, db, body.token)
    return {"ok": True}


@router.post("/auth/confirm/resend", dependencies=[Depends(_on)])
def resend(request: Request, db: Session = Depends(get_db)) -> dict:
    _try(accounts.resend_confirmation, db, _user(request, db))
    return {"ok": True}


@router.post("/auth/password", dependencies=[Depends(_on)])
def change_password(body: ChangePassword, request: Request, response: Response, db: Session = Depends(get_db)) -> dict:
    user = _user(request, db)
    _try(accounts.sign_in, db, user.email, body.current, _address(request))
    _try(accounts.set_password, db, user, body.new)
    _, token = _try(accounts.sign_in, db, user.email, body.new, _address(request))
    _cookie(response, token)
    return {"ok": True}


@router.post("/auth/delete", dependencies=[Depends(_on)])
def delete_account(body: Confirm, request: Request, response: Response, db: Session = Depends(get_db)) -> dict:
    user = _user(request, db)
    _try(accounts.sign_in, db, user.email, body.password, _address(request))
    accounts.delete_account(db, user)
    response.delete_cookie(COOKIE, path="/")
    return {"deleted": True}


@router.get("/preferences")
def get_preferences(request: Request, db: Session = Depends(get_db)) -> dict:
    p = preferences.get(db)
    if not p.ready and not p.name and (user := accounts.current(db, request.cookies.get(COOKIE))):
        p.name = user.name or ""  # start the welcome form with the name given at sign-up
    return p.model_dump()


@router.put("/preferences")
def put_preferences(body: preferences.Preferences, db: Session = Depends(get_db)) -> dict:
    return preferences.put(db, body).model_dump()
