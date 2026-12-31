"""Run: cd webapp && python -m pytest -q"""
import hashlib, hmac, json, os, tempfile, time

DB = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ.update(DATABASE_URL=f"sqlite:///{DB}", ADMIN_EMAILS="boss@example.com", LLM_BASE_URL="mock",
                  STRIPE_SECRET_KEY="sk_test_dummy", STRIPE_WEBHOOK_SECRET="whsec_test",
                  STRIPE_PRICE_MONTHLY="price_month", STRIPE_PRICE_YEARLY="price_year", FREE_TOKENS="300")

import httpx
import pytest
from fastapi.testclient import TestClient

from app import config, llm
from app.main import app

H = {"X-Requested-With": "fetch"}


def client():
    return TestClient(app)


def signup(c, email, user_type="lawyer"):
    r = c.post("/api/auth/register", json={"email": email, "password": "password123", "name": email.split("@")[0],
                                            "user_type": user_type}, headers=H)
    assert r.status_code == 200, r.text
    return r.json()


def ask(c, mid, q):
    r = c.post(f"/api/matters/{mid}/ask", json={"question": q}, headers=H)
    events = [json.loads(l[5:]) for l in r.text.split("\n\n") if l.startswith("data:")] if r.status_code == 200 else []
    return r, events


def test_flow_quota_and_isolation():
    with client() as c:
        me = signup(c, "lawyer1@example.com")
        assert me["plan"] == "free" and me["role"] == "user" and me["remaining"] == 300
        # CSRF header required
        assert c.post("/api/matters", json={"client_name": "X"}).status_code == 403
        m = c.post("/api/matters", json={"client_name": "Ramesh Kumar", "title": ""}, headers=H).json()
        assert m["title"] == "New chat"
        r, ev = ask(c, m["id"], "What is anticipatory bail?")
        assert r.status_code == 200 and ev[0]["type"] == "start" and ev[-1]["type"] == "done"
        answer = "".join(e["text"] for e in ev if e["type"] == "delta")
        assert "anticipatory bail" in answer
        used = ev[-1]["tokens"]
        assert ev[-1]["balance"]["remaining"] == 300 - used
        d = c.get(f"/api/matters/{m['id']}").json()
        assert [x["role"] for x in d["messages"]] == ["user", "assistant"] and d["title"] == "What is anticipatory bail?"
        # too long for the free plan
        r, _ = ask(c, m["id"], "x" * (config.PLANS["free"]["max_input_chars"] + 1))
        assert r.status_code == 413
        # use up the tokens
        for _ in range(20):
            r, _ = ask(c, m["id"], "a question that costs tokens " * 20)
            if r.status_code == 402:
                break
        assert r.status_code == 402
        assert c.get("/api/me").json()["remaining"] <= 0
        # matters are private
        c2 = client()
        signup(c2, "other@example.com")
        assert c2.get(f"/api/matters/{m['id']}").status_code == 404
        assert c2.get("/api/matters").json() == []
        assert c2.get("/api/admin/users").status_code == 403
        # search
        assert len(c.get("/api/matters?q=ramesh").json()) == 1 and c.get("/api/matters?q=zzz").json() == []


def test_admin_tokens_and_plan():
    with client() as admin_c:
        a = signup(admin_c, "boss@example.com")
        assert a["role"] == "admin"
        uc = client()
        u = signup(uc, "user2@example.com", "individual")
        r = admin_c.post(f"/api/admin/users/{u['id']}/tokens", json={"amount": 5000, "note": "goodwill"}, headers=H)
        assert r.status_code == 200 and r.json()["extra_tokens"] == 5000 and r.json()["remaining"] == 5300
        r = admin_c.patch(f"/api/admin/users/{u['id']}", json={"plan": "pro_monthly", "plan_days": 10, "note": "UPI"}, headers=H)
        assert r.json()["plan"] == "pro_monthly" and r.json()["monthly_allowance"] == config.PLANS["pro_monthly"]["tokens_per_month"]
        detail = admin_c.get(f"/api/admin/users/{u['id']}").json()
        assert len(detail["history"]) == 2
        assert uc.get("/api/me").json()["plan"] == "pro_monthly"
        # admin can't lock themselves out
        assert admin_c.patch(f"/api/admin/users/{a['id']}", json={"role": "user"}, headers=H).status_code == 400
        # disabling logs the user out of everything
        admin_c.patch(f"/api/admin/users/{u['id']}", json={"disabled": True}, headers=H)
        assert uc.get("/api/me").status_code == 403
        r = uc.post("/api/auth/login", json={"email": "user2@example.com", "password": "password123"}, headers=H)
        assert r.status_code == 403
        stats = admin_c.get("/api/admin/stats").json()
        assert stats["users"] >= 2


def test_login_lockout():
    with client() as c:
        signup(c, "lock@example.com")
        for _ in range(8):
            assert c.post("/api/auth/login", json={"email": "lock@example.com", "password": "wrongwrong"}, headers=H).status_code == 401
        r = c.post("/api/auth/login", json={"email": "lock@example.com", "password": "password123"}, headers=H)
        assert r.status_code == 429


def stripe_post(c, event):
    payload = json.dumps(event)
    t = int(time.time())
    sig = hmac.new(b"whsec_test", f"{t}.{payload}".encode(), hashlib.sha256).hexdigest()
    return c.post("/api/billing/webhook", content=payload, headers={"stripe-signature": f"t={t},v1={sig}",
                                                                    "content-type": "application/json"})


def test_stripe_webhook():
    with client() as c:
        u = signup(c, "payer@example.com")
        assert stripe_post(c, {"type": "x"}).status_code == 200
        bad = c.post("/api/billing/webhook", content="{}", headers={"stripe-signature": "t=1,v1=bad"})
        assert bad.status_code == 400
        ev = {"id": "evt_1", "object": "event", "type": "checkout.session.completed", "data": {"object": {
            "object": "checkout.session", "customer": "cus_1", "subscription": "sub_1",
            "client_reference_id": str(u["id"]), "metadata": {"user_id": str(u["id"]), "plan": "pro_yearly"}}}}
        r = stripe_post(c, ev)
        assert r.json()["result"].endswith("pro_yearly"), r.text
        me = c.get("/api/me").json()
        assert me["plan"] == "pro_yearly"
        end = int(time.time()) + 400 * 86400
        inv = {"id": "evt_2", "object": "event", "type": "invoice.paid", "data": {"object": {
            "object": "invoice", "customer": "cus_1",
            "lines": {"data": [{"price": {"id": "price_year"}, "period": {"end": end}}]}}}}
        assert "until" in stripe_post(c, inv).json()["result"]
        assert c.get("/api/me").json()["plan_expires_at"][:4] == time.strftime("%Y", time.gmtime(end + 3 * 86400))
        gone = {"id": "evt_3", "object": "event", "type": "customer.subscription.deleted",
                "data": {"object": {"object": "subscription", "customer": "cus_1"}}}
        stripe_post(c, gone)
        assert c.get("/api/me").json()["plan"] == "free"


@pytest.mark.anyio
async def test_real_api_streaming(monkeypatch):
    """The OpenAI-compatible streaming client, against a fake vLLM response."""
    health_calls = []

    def handler(request):
        if request.url.path == "/health":     # the first check says "still starting", the second "ready"
            health_calls.append(1)
            return httpx.Response(303 if len(health_calls) == 1 else 200)
        assert request.headers["authorization"] == "Bearer k" and request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body["stream"] and body["max_tokens"] == 50
        chunks = [{"choices": [{"delta": {"content": "Hello"}}]}, {"choices": [{"delta": {"content": " world"}}]},
                  {"choices": [], "usage": {"total_tokens": 42}}]
        text = "".join(f"data: {json.dumps(x)}\n\n" for x in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})
    monkeypatch.setattr(config, "LLM_BASE_URL", "https://fake")
    monkeypatch.setattr(config, "LLM_API_KEY", "k")
    monkeypatch.setattr(llm, "RETRY_SECONDS", 0)
    out = [x async for x in llm.stream_answer([{"role": "user", "content": "hi"}], 50, transport=httpx.MockTransport(handler))]
    assert out == [("delta", "Hello"), ("delta", " world"), ("usage", 42)]
    assert len(health_calls) == 2
    health_calls.clear()
    assert await llm.model_ready(transport=httpx.MockTransport(handler)) is True


def test_history_trimming():
    hist = [{"role": "user", "content": "a" * 9000}, {"role": "assistant", "content": "b" * 9000},
            {"role": "user", "content": "c" * 100}]
    msgs = llm.build_messages("lawyer", "Client X", hist, "new question", context_chars=10000)
    assert msgs[0]["role"] == "system" and "Client X" in msgs[0]["content"]
    assert [m["content"][0] for m in msgs[1:-1]] == ["b", "c"] or [m["content"][0] for m in msgs[1:-1]] == ["c"]
    assert msgs[-1]["content"] == "new question"


def test_model_down_is_not_charged(monkeypatch):
    async def broken(messages, max_tokens, transport=None):
        raise RuntimeError("model API error 503: no GPU")
        yield  # pragma: no cover
    monkeypatch.setattr(llm, "stream_answer", broken)
    with client() as c:
        signup(c, "down@example.com")
        m = c.post("/api/matters", json={"client_name": "C"}, headers=H).json()
        r, ev = ask(c, m["id"], "hello?")
        assert r.status_code == 200 and [e["type"] for e in ev] == ["start", "error", "done"]
        assert "not responding" in ev[1]["message"] and ev[-1]["tokens"] == 0
        assert c.get("/api/me").json()["used_this_month"] == 0
        assert [x["role"] for x in c.get(f"/api/matters/{m['id']}").json()["messages"]] == ["user"]
