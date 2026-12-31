"""Plans and token balance.

Each user has a monthly allowance from their plan (reset on the 1st, UTC) plus `extra_tokens` an admin gave,
which never expire. Usage is taken from the monthly allowance first, then from the extra tokens.
"""
from . import config
from .db import utcnow


def effective_plan(user):
    if user.plan != "free" and user.plan_expires_at and user.plan_expires_at < utcnow():
        return "free"   # paid period over and not renewed
    return user.plan if user.plan in config.PLANS else "free"


def _roll_month(user):
    month = utcnow().strftime("%Y-%m")
    if user.usage_month != month:
        user.usage_month, user.used_tokens = month, 0


def balance(user):
    _roll_month(user)
    plan = config.PLANS[effective_plan(user)]
    monthly_left = max(0, plan["tokens_per_month"] - user.used_tokens)
    return {"plan": effective_plan(user), "plan_name": plan["name"],
            "plan_expires_at": user.plan_expires_at.isoformat() + "Z" if user.plan_expires_at else None,
            "monthly_allowance": plan["tokens_per_month"], "used_this_month": user.used_tokens,
            "monthly_left": monthly_left, "extra_tokens": max(0, user.extra_tokens),
            "remaining": monthly_left + max(0, user.extra_tokens),
            "max_input_chars": plan["max_input_chars"], "max_answer_tokens": plan["max_answer_tokens"]}


def charge(user, tokens):
    """Take `tokens` from the monthly allowance, then from extra tokens (which may go slightly below 0
    on the last answer: the next question is then refused)."""
    _roll_month(user)
    plan = config.PLANS[effective_plan(user)]
    from_month = min(tokens, max(0, plan["tokens_per_month"] - user.used_tokens))
    user.used_tokens += tokens
    user.extra_tokens -= tokens - from_month
