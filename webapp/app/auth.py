import hashlib
import secrets
from datetime import timedelta

import bcrypt
from fastapi import Depends, HTTPException, Request, Response
from sqlalchemy import select

from . import config
from .db import Session, User, get_db, utcnow

COOKIE = "sid"
MAX_FAILED = 8          # failed logins before the account is locked for LOCK_MINUTES
LOCK_MINUTES = 15


def hash_password(pw):
    return bcrypt.hashpw(pw.encode()[:72], bcrypt.gensalt()).decode()


def check_password(pw, hashed):
    try:
        return bcrypt.checkpw(pw.encode()[:72], hashed.encode())
    except ValueError:
        return False


def _h(token):
    return hashlib.sha256(token.encode()).hexdigest()


def start_session(db, user, response: Response):
    token = secrets.token_urlsafe(32)
    db.add(Session(token_hash=_h(token), user_id=user.id, expires_at=utcnow() + timedelta(days=config.SESSION_DAYS)))
    db.commit()
    response.set_cookie(COOKIE, token, max_age=config.SESSION_DAYS * 86400, httponly=True,
                        secure=config.COOKIE_SECURE, samesite="lax", path="/")


def end_session(db, request: Request, response: Response):
    token = request.cookies.get(COOKIE)
    if token:
        s = db.scalar(select(Session).where(Session.token_hash == _h(token)))
        if s:
            db.delete(s)
            db.commit()
    response.delete_cookie(COOKIE, path="/")


def current_user(request: Request, db=Depends(get_db)) -> User:
    token = request.cookies.get(COOKIE)
    s = db.scalar(select(Session).where(Session.token_hash == _h(token))) if token else None
    if not s or s.expires_at < utcnow():
        raise HTTPException(401, "Please sign in")
    user = db.get(User, s.user_id)
    if not user or user.disabled:
        raise HTTPException(403, "This account is disabled")
    return user


def admin_user(user: User = Depends(current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(403, "Admins only")
    return user
