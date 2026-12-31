"""Stripe: Checkout for the two paid plans, the customer portal, and the webhook that turns payments
into plan time. Without Stripe keys, admins can still set plans by hand (e.g. after a UPI payment)."""
from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from . import config
from .db import TokenGrant, User, utcnow

GRACE = timedelta(days=3)


def enabled():
    return bool(config.STRIPE_SECRET_KEY and (config.STRIPE_PRICE_MONTHLY or config.STRIPE_PRICE_YEARLY))


def _stripe():
    import stripe
    stripe.api_key = config.STRIPE_SECRET_KEY
    return stripe


def price_for(plan):
    return {"pro_monthly": config.STRIPE_PRICE_MONTHLY, "pro_yearly": config.STRIPE_PRICE_YEARLY}.get(plan)


def plan_for_price(price_id):
    return {config.STRIPE_PRICE_MONTHLY: "pro_monthly", config.STRIPE_PRICE_YEARLY: "pro_yearly"}.get(price_id)


def checkout_url(db, user, plan):
    stripe = _stripe()
    if not user.stripe_customer_id:
        user.stripe_customer_id = stripe.Customer.create(email=user.email, name=user.name,
                                                         metadata={"user_id": str(user.id)}).id
        db.commit()
    s = stripe.checkout.Session.create(
        mode="subscription", customer=user.stripe_customer_id,
        line_items=[{"price": price_for(plan), "quantity": 1}],
        success_url=f"{config.SITE_URL}/?paid=1", cancel_url=f"{config.SITE_URL}/?paid=0",
        client_reference_id=str(user.id), metadata={"user_id": str(user.id), "plan": plan},
        subscription_data={"metadata": {"user_id": str(user.id), "plan": plan}})
    return s.url


def portal_url(user):
    return _stripe().billing_portal.Session.create(customer=user.stripe_customer_id,
                                                   return_url=f"{config.SITE_URL}/").url


def parse_event(payload: bytes, sig: str):
    return _stripe().Webhook.construct_event(payload, sig, config.STRIPE_WEBHOOK_SECRET)


def _get(obj, *path):
    for p in path:
        if obj is None:
            return None
        try:
            obj = obj[p]
        except (KeyError, IndexError, TypeError):
            return None
    return obj


def _invoice_line(inv):
    lines = _get(inv, "lines", "data") or []
    return lines[0] if lines else None


def handle_event(db, event):
    """Returns a short description of what changed (for logs and tests)."""
    kind, obj = _get(event, "type"), _get(event, "data", "object")
    if obj is None:
        return "ignored"
    if kind == "checkout.session.completed":
        user = db.get(User, int(_get(obj, "metadata", "user_id") or _get(obj, "client_reference_id") or 0))
        plan = _get(obj, "metadata", "plan")
        if not user or plan not in ("pro_monthly", "pro_yearly"):
            return "ignored"
        user.stripe_customer_id = _get(obj, "customer") or user.stripe_customer_id
        user.stripe_subscription_id = _get(obj, "subscription") or user.stripe_subscription_id
        _set_plan(db, user, plan, utcnow() + timedelta(days=config.PLANS[plan]["period_days"]) + GRACE)
        return f"user {user.id} -> {plan}"
    if kind in ("invoice.paid", "invoice.payment_succeeded"):
        user = db.scalar(select(User).where(User.stripe_customer_id == _get(obj, "customer")))
        if not user:
            return "ignored"
        line = _invoice_line(obj)
        price = (_get(line, "price", "id") or _get(line, "pricing", "price_details", "price")) if line else None
        plan = plan_for_price(price) or (user.plan if user.plan != "free" else None)
        if not plan:
            return "ignored"
        end = _get(line, "period", "end") if line else None
        until = (datetime.fromtimestamp(end, timezone.utc).replace(tzinfo=None) if end
                 else utcnow() + timedelta(days=config.PLANS[plan]["period_days"]))
        _set_plan(db, user, plan, until + GRACE)
        return f"user {user.id} -> {plan} until {until.date()}"
    if kind == "customer.subscription.deleted":
        user = db.scalar(select(User).where(User.stripe_customer_id == _get(obj, "customer")))
        if not user:
            return "ignored"
        user.plan, user.plan_expires_at, user.stripe_subscription_id = "free", None, None
        db.add(TokenGrant(user_id=user.id, note="subscription ended"))
        db.commit()
        return f"user {user.id} -> free"
    return "ignored"


def _set_plan(db, user, plan, until):
    same = user.plan == plan and user.plan_expires_at is not None
    user.plan = plan
    user.plan_expires_at = max(until, user.plan_expires_at) if same else until   # never shorten a paid period
    db.add(TokenGrant(user_id=user.id, note=f"payment: {plan} until {user.plan_expires_at.date()}"))
    db.commit()
