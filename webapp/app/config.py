"""All settings come from environment variables (on Modal: the `legal-webapp` secret)."""
import os

def env(name, default=""):
    return os.environ.get(name, default).strip()

DATABASE_URL = env("DATABASE_URL", "sqlite:///./legal_chat.db")   # production: a Postgres URL (e.g. Neon)
SITE_NAME = env("SITE_NAME", "Legal AI Assistant")   # your brand name
SITE_URL = env("SITE_URL", "http://localhost:8000")                # used for Stripe return links
COOKIE_SECURE = env("COOKIE_SECURE", "1" if SITE_URL.startswith("https") else "0") == "1"
SESSION_DAYS = 30
ADMIN_EMAILS = {e.strip().lower() for e in env("ADMIN_EMAILS").split(",") if e.strip()}  # these sign up as admin

# the model API (modal_app/serve_model.py). LLM_BASE_URL=mock gives canned answers for local testing.
LLM_BASE_URL = env("LLM_BASE_URL", "mock").rstrip("/")
LLM_API_KEY = env("LLM_API_KEY")
LLM_MODEL = env("LLM_MODEL", "indian-hc-legal")

STRIPE_SECRET_KEY = env("STRIPE_SECRET_KEY")
STRIPE_WEBHOOK_SECRET = env("STRIPE_WEBHOOK_SECRET")
STRIPE_PRICE_MONTHLY = env("STRIPE_PRICE_MONTHLY")   # Stripe price id of the 9 USD / month plan
STRIPE_PRICE_YEARLY = env("STRIPE_PRICE_YEARLY")     # Stripe price id of the 99 USD / year plan

# Plans. tokens_per_month counts question + answer tokens (1 token ~ 4 characters of English).
# Change the numbers here; admins can also give any user extra tokens.
PLANS = {
    "free": {"name": "Free", "price": "0", "tokens_per_month": int(env("FREE_TOKENS", "20000")),
             "max_input_chars": 6000, "max_answer_tokens": 600},
    "pro_monthly": {"name": "Pro monthly", "price": "9 USD / month", "period_days": 31,
                    "tokens_per_month": int(env("PRO_TOKENS", "500000")),
                    "max_input_chars": 24000, "max_answer_tokens": 1500},
    "pro_yearly": {"name": "Pro yearly", "price": "99 USD / year", "period_days": 366,
                   "tokens_per_month": int(env("PRO_TOKENS", "500000")),
                   "max_input_chars": 24000, "max_answer_tokens": 1500},
}
CONTEXT_CHARS = 36000   # history + question sent with each question (the model API reads up to 16384 tokens)
