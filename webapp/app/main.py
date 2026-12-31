"""Web app: chat by client matter, plans with token limits, Stripe payments, admin user management.

  uvicorn app.main:app --reload        (local; LLM_BASE_URL=mock gives test answers)
"""
import json
import re
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select

from . import auth, billing, config, llm, quota
from .db import Matter, Message, SessionLocal, TokenGrant, User, get_db, init_db, utcnow

STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_):
    init_db()
    yield

app = FastAPI(title=config.SITE_NAME, docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]+\.[^@\s]{2,}$")


@app.middleware("http")
async def protect(request: Request, call_next):
    # CSRF: browsers can't add this header to a cross-site request without CORS, which this app never allows
    if (request.method in ("POST", "PUT", "PATCH", "DELETE") and request.url.path.startswith("/api/")
            and request.url.path != "/api/billing/webhook"
            and request.headers.get("x-requested-with") != "fetch"):
        return JSONResponse({"detail": "missing X-Requested-With header"}, status_code=403)
    response = await call_next(request)
    response.headers.update({
        "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'",
        "X-Content-Type-Options": "nosniff", "Referrer-Policy": "same-origin", "X-Frame-Options": "DENY"})
    return response


# ----------------------------------------------------------------------------- pages
@app.get("/")
@app.get("/admin")
def page():
    return FileResponse(STATIC / "index.html")


@app.get("/api/config")
def site_config():
    return {"site_name": config.SITE_NAME, "billing": billing.enabled(),
            "plans": {k: {x: v[x] for x in ("name", "price", "tokens_per_month", "max_input_chars")}
                      for k, v in config.PLANS.items()}}


# ----------------------------------------------------------------------------- accounts
class Register(BaseModel):
    email: str = Field(max_length=255)
    password: str = Field(min_length=8, max_length=200)
    name: str = Field(min_length=1, max_length=120)
    user_type: str = Field(pattern="^(lawyer|individual)$", default="individual")


class Login(BaseModel):
    email: str = Field(max_length=255)
    password: str = Field(max_length=200)


def me_payload(user):
    return {"id": user.id, "email": user.email, "name": user.name, "user_type": user.user_type,
            "role": user.role, "has_subscription": bool(user.stripe_customer_id), **quota.balance(user)}


@app.post("/api/auth/register")
def register(body: Register, response: Response, db=Depends(get_db)):
    email = body.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(400, "Please enter a valid email address")
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(409, "An account with this email already exists")
    user = User(email=email, name=body.name.strip(), user_type=body.user_type,
                password_hash=auth.hash_password(body.password),
                role="admin" if email in config.ADMIN_EMAILS else "user")
    db.add(user)
    db.commit()
    auth.start_session(db, user, response)
    return me_payload(user)


@app.post("/api/auth/login")
def login(body: Login, response: Response, db=Depends(get_db)):
    user = db.scalar(select(User).where(User.email == body.email.strip().lower()))
    if user and user.locked_until and user.locked_until > utcnow():
        raise HTTPException(429, "Too many failed attempts. Try again in a few minutes.")
    if not user or not auth.check_password(body.password, user.password_hash):
        if user:
            user.failed_logins += 1
            if user.failed_logins >= auth.MAX_FAILED:
                user.failed_logins, user.locked_until = 0, utcnow() + timedelta(minutes=auth.LOCK_MINUTES)
            db.commit()
        raise HTTPException(401, "Wrong email or password")
    if user.disabled:
        raise HTTPException(403, "This account is disabled")
    user.failed_logins, user.locked_until = 0, None
    auth.start_session(db, user, response)
    return me_payload(user)


@app.post("/api/auth/logout")
def logout(request: Request, response: Response, db=Depends(get_db)):
    auth.end_session(db, request, response)
    return {"ok": True}


@app.get("/api/me")
def me(user=Depends(auth.current_user), db=Depends(get_db)):
    payload = me_payload(user)
    db.commit()   # month roll-over
    return payload


# ----------------------------------------------------------------------------- matters (chat threads)
class NewMatter(BaseModel):
    client_name: str = Field(min_length=1, max_length=200)
    title: str = Field(default="", max_length=200)


class EditMatter(BaseModel):
    client_name: str | None = Field(default=None, min_length=1, max_length=200)
    title: str | None = Field(default=None, min_length=1, max_length=200)


def matter_json(m):
    return {"id": m.id, "client_name": m.client_name, "title": m.title,
            "created_at": m.created_at.isoformat() + "Z", "updated_at": m.updated_at.isoformat() + "Z"}


def own_matter(db, user, matter_id):
    m = db.get(Matter, matter_id)
    if not m or m.user_id != user.id:
        raise HTTPException(404, "Matter not found")
    return m


@app.get("/api/matters")
def list_matters(q: str = "", user=Depends(auth.current_user), db=Depends(get_db)):
    stmt = select(Matter).where(Matter.user_id == user.id)
    if q.strip():
        like = f"%{q.strip()[:100]}%"
        stmt = stmt.where(or_(Matter.client_name.ilike(like), Matter.title.ilike(like)))
    return [matter_json(m) for m in db.scalars(stmt.order_by(Matter.updated_at.desc()).limit(500))]


@app.post("/api/matters")
def create_matter(body: NewMatter, user=Depends(auth.current_user), db=Depends(get_db)):
    m = Matter(user_id=user.id, client_name=body.client_name.strip(), title=body.title.strip() or "New chat")
    db.add(m)
    db.commit()
    return matter_json(m)


@app.get("/api/matters/{matter_id}")
def get_matter(matter_id: int, user=Depends(auth.current_user), db=Depends(get_db)):
    m = own_matter(db, user, matter_id)
    return {**matter_json(m), "messages": [{"id": x.id, "role": x.role, "content": x.content, "tokens": x.tokens,
                                            "created_at": x.created_at.isoformat() + "Z"} for x in m.messages]}


@app.patch("/api/matters/{matter_id}")
def edit_matter(matter_id: int, body: EditMatter, user=Depends(auth.current_user), db=Depends(get_db)):
    m = own_matter(db, user, matter_id)
    if body.client_name:
        m.client_name = body.client_name.strip()
    if body.title:
        m.title = body.title.strip()
    db.commit()
    return matter_json(m)


@app.delete("/api/matters/{matter_id}")
def delete_matter(matter_id: int, user=Depends(auth.current_user), db=Depends(get_db)):
    db.delete(own_matter(db, user, matter_id))
    db.commit()
    return {"ok": True}


@app.post("/api/model/wake")
async def wake_model(user=Depends(auth.current_user)):
    """Starts the model if it is asleep. Waits at most ~60 s, under the 100 s (Cloudflare) and 150 s (Modal) request limits:
    the browser calls it again until it says ready, then sends the question."""
    return {"ready": await llm.model_ready()}


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=100000)


def sse(obj):
    return f"data: {json.dumps(obj)}\n\n"


@app.post("/api/matters/{matter_id}/ask")
async def ask(matter_id: int, body: Ask, user=Depends(auth.current_user), db=Depends(get_db)):
    m = own_matter(db, user, matter_id)
    bal = quota.balance(user)
    question = body.question.strip()
    if len(question) > bal["max_input_chars"]:
        raise HTTPException(413, f"Your plan allows questions up to {bal['max_input_chars']:,} characters "
                                 f"(this one has {len(question):,}). Upgrade for longer documents.")
    if bal["remaining"] <= 0:
        raise HTTPException(402, "You have used all your tokens for this month. Upgrade your plan or wait for "
                                 "next month.")
    history = [{"role": x.role, "content": x.content} for x in m.messages]
    messages = llm.build_messages(user.user_type, m.client_name, history, question)
    max_tokens = max(64, min(bal["max_answer_tokens"], bal["remaining"]))
    db.add(Message(matter_id=m.id, user_id=user.id, role="user", content=question))
    if not history and m.title == "New chat":
        plain = re.sub(r"[*_`#>]+", "", " ".join(question.split()))
        m.title = (plain[:60] + "…") if len(plain) > 60 else plain
    m.updated_at = utcnow()
    db.commit()
    user_id, mid, title = user.id, m.id, m.title

    async def events():
        parts, tokens, error = [], 0, None
        yield sse({"type": "start", "title": title})
        try:
            async for kind, value in llm.stream_answer(messages, max_tokens):
                if kind == "delta":
                    parts.append(value)
                    yield sse({"type": "delta", "text": value})
                else:
                    tokens = value
        except Exception as e:   # model API down, timeout, client gone...
            error = str(e)[:300]
        finally:
            answer = "".join(parts).strip()
            if answer and not tokens:
                tokens = sum(llm.estimate_tokens(x["content"]) for x in messages) + llm.estimate_tokens(answer)
            with SessionLocal() as s:
                u = s.get(User, user_id)
                msg = None
                if answer:
                    msg = Message(matter_id=mid, user_id=user_id, role="assistant", content=answer, tokens=tokens)
                    s.add(msg)
                    quota.charge(u, tokens)
                s.commit()
                done = {"type": "done", "message_id": msg.id if msg else None, "tokens": tokens,
                        "balance": quota.balance(u)}
        if error:
            too_long = "error 400" in error and ("length" in error or "token" in error)
            yield sse({"type": "error", "message": (
                "This question plus the earlier chat is too long for the model. Start a new chat for this "
                "document, or shorten it." if too_long else
                "The AI model is not responding right now. Please try again in a minute.")})
        yield sse(done)

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ----------------------------------------------------------------------------- billing
class Checkout(BaseModel):
    plan: str = Field(pattern="^(pro_monthly|pro_yearly)$")


@app.post("/api/billing/checkout")
def checkout(body: Checkout, user=Depends(auth.current_user), db=Depends(get_db)):
    if not billing.enabled() or not billing.price_for(body.plan):
        raise HTTPException(503, "Online payment is not set up yet. Please contact the admin to upgrade.")
    return {"url": billing.checkout_url(db, user, body.plan)}


@app.post("/api/billing/portal")
def portal(user=Depends(auth.current_user)):
    if not billing.enabled() or not user.stripe_customer_id:
        raise HTTPException(400, "No subscription to manage")
    return {"url": billing.portal_url(user)}


@app.post("/api/billing/webhook")
async def webhook(request: Request, db=Depends(get_db)):
    try:
        event = billing.parse_event(await request.body(), request.headers.get("stripe-signature", ""))
    except Exception:
        raise HTTPException(400, "bad signature")
    return {"result": billing.handle_event(db, event)}


# ----------------------------------------------------------------------------- admin
class AdminEdit(BaseModel):
    plan: str | None = Field(default=None, pattern="^(free|pro_monthly|pro_yearly)$")
    plan_days: int | None = Field(default=None, ge=1, le=3660)   # paid plan length from today
    role: str | None = Field(default=None, pattern="^(user|admin)$")
    disabled: bool | None = None
    note: str = Field(default="", max_length=300)


class AdminTokens(BaseModel):
    amount: int = Field(ge=-100_000_000, le=100_000_000)   # negative takes tokens away
    note: str = Field(default="", max_length=300)


def admin_user_json(u, db):
    b = quota.balance(u)
    n = db.scalar(select(func.count(Matter.id)).where(Matter.user_id == u.id))
    return {"id": u.id, "email": u.email, "name": u.name, "user_type": u.user_type, "role": u.role,
            "plan_set": u.plan, "disabled": u.disabled, "created_at": u.created_at.isoformat() + "Z",
            "matters": n, **b}


@app.get("/api/admin/stats")
def admin_stats(admin=Depends(auth.admin_user), db=Depends(get_db)):
    month_start = utcnow().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    by_plan = {}
    for u in db.scalars(select(User)):
        p = quota.effective_plan(u)
        by_plan[p] = by_plan.get(p, 0) + 1
    return {"users": sum(by_plan.values()), "by_plan": by_plan,
            "tokens_this_month": db.scalar(select(func.coalesce(func.sum(Message.tokens), 0))
                                           .where(Message.created_at >= month_start)),
            "questions_this_month": db.scalar(select(func.count(Message.id)).where(
                Message.role == "user", Message.created_at >= month_start))}


@app.get("/api/admin/users")
def admin_users(q: str = "", page: int = 0, admin=Depends(auth.admin_user), db=Depends(get_db)):
    stmt = select(User)
    if q.strip():
        like = f"%{q.strip()[:100]}%"
        stmt = stmt.where(or_(User.email.ilike(like), User.name.ilike(like)))
    users = db.scalars(stmt.order_by(User.created_at.desc()).offset(max(0, page) * 50).limit(50)).all()
    out = [admin_user_json(u, db) for u in users]
    db.commit()
    return out


@app.get("/api/admin/users/{user_id}")
def admin_user_detail(user_id: int, admin=Depends(auth.admin_user), db=Depends(get_db)):
    u = db.get(User, user_id)
    if not u:
        raise HTTPException(404, "User not found")
    grants = db.scalars(select(TokenGrant).where(TokenGrant.user_id == u.id).order_by(TokenGrant.id.desc()).limit(50))
    return {**admin_user_json(u, db), "history": [
        {"amount": g.amount, "note": g.note, "by_admin": g.admin_id, "at": g.created_at.isoformat() + "Z"}
        for g in grants]}


@app.patch("/api/admin/users/{user_id}")
def admin_edit_user(user_id: int, body: AdminEdit, admin=Depends(auth.admin_user), db=Depends(get_db)):
    u = db.get(User, user_id)
    if not u:
        raise HTTPException(404, "User not found")
    if u.id == admin.id and (body.role == "user" or body.disabled):
        raise HTTPException(400, "You can't remove your own admin access or disable yourself")
    changes = []
    if body.plan:
        u.plan = body.plan
        if body.plan == "free":
            u.plan_expires_at = None
        else:
            days = body.plan_days or config.PLANS[body.plan]["period_days"]
            u.plan_expires_at = utcnow() + timedelta(days=days)
        changes.append(f"plan {body.plan}" + (f" for {body.plan_days or config.PLANS[body.plan]['period_days']} days"
                                              if body.plan != "free" else ""))
    if body.role:
        u.role = body.role
        changes.append(f"role {body.role}")
    if body.disabled is not None:
        u.disabled = body.disabled
        changes.append("disabled" if body.disabled else "enabled")
    if changes:
        db.add(TokenGrant(user_id=u.id, admin_id=admin.id, note="; ".join(changes) + (f" ({body.note})" if body.note else "")))
    db.commit()
    return admin_user_json(u, db)


@app.post("/api/admin/users/{user_id}/tokens")
def admin_add_tokens(user_id: int, body: AdminTokens, admin=Depends(auth.admin_user), db=Depends(get_db)):
    u = db.get(User, user_id)
    if not u:
        raise HTTPException(404, "User not found")
    u.extra_tokens += body.amount
    db.add(TokenGrant(user_id=u.id, admin_id=admin.id, amount=body.amount, note=body.note or "tokens added by admin"))
    db.commit()
    return admin_user_json(u, db)
