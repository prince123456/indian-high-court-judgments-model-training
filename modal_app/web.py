"""
Hosts the chat website (webapp/) on Modal as a serverless web app.

  modal deploy modal_app/web.py
  -> https://<workspace>--legal-chat-web-web.modal.run

Settings come from the Modal secret `legal-webapp` (Deploy_to_Modal.ipynb creates it):
DATABASE_URL (Postgres), LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, ADMIN_EMAILS, SITE_NAME, SITE_URL,
and optionally STRIPE_SECRET_KEY, STRIPE_WEBHOOK_SECRET, STRIPE_PRICE_MONTHLY, STRIPE_PRICE_YEARLY.
"""
from pathlib import Path

import modal

WEBAPP = Path(__file__).resolve().parent.parent / "webapp"
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install_from_requirements(str(WEBAPP / "requirements.txt"))
         .add_local_dir(str(WEBAPP / "app"), "/root/app"))
app = modal.App("legal-chat-web")


@app.function(image=image, secrets=[modal.Secret.from_name("legal-webapp")],
              scaledown_window=10 * 60, max_containers=5, timeout=10 * 60)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web():
    import os
    if os.environ.get("DATABASE_URL", "").startswith("sqlite") or not os.environ.get("DATABASE_URL"):
        # a container's disk is thrown away when it stops: users and chats would be lost
        raise RuntimeError("DATABASE_URL must be a Postgres URL (e.g. a free Neon database), not SQLite")
    from app.db import init_db
    from app.main import app as fastapi_app
    init_db()
    return fastapi_app
