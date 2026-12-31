# Legal AI chat website

A ChatGPT-style website for your fine-tuned model:

* **Chats by client matter:** every chat is filed under a client name, and the sidebar groups them by client. Matters can be searched, renamed and deleted.
* **Two kinds of users:** lawyers get technical answers with citations; individuals get plain-language answers. They choose at sign-up.
* **Plans with token limits** (set in `app/config.py`):

  | Plan | Price | Tokens / month | Longest question |
  |---|---|---|---|
  | Free | 0 | 20,000 | 6,000 characters |
  | Pro monthly | 9 USD | 500,000 | 24,000 characters |
  | Pro yearly | 99 USD | 500,000 | 24,000 characters |

  Tokens count both question and answer, and reset on the 1st of each month (UTC).
* **Payments** with Stripe Checkout and the customer portal. Without Stripe, admins upgrade users by hand.
* **Admin page** (`/admin`): see users and usage, set a plan for any number of days, add or remove tokens (extra tokens never expire), make admins, and disable accounts. Every change is recorded in the user's history.

## Run it on your computer
```bash
cd webapp
pip install -r requirements.txt
ADMIN_EMAILS=you@example.com uvicorn app.main:app --reload
```
Open http://localhost:8000. With no model connected (`LLM_BASE_URL=mock`), it gives test answers.

## Put it online
Run `Deploy_to_Modal.ipynb` in Colab. It uploads the model from your Drive to Modal, deploys the model API (`modal_app/serve_model.py`) and this website (`modal_app/web.py`), and connects them.

## Settings (environment variables)
| Name | What |
|---|---|
| `DATABASE_URL` | Postgres URL (e.g. a free Neon database). SQLite is used locally only. |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | The model API (OpenAI-compatible) |
| `ADMIN_EMAILS` | Emails that become admin when they sign up |
| `SITE_NAME`, `SITE_URL` | Brand name and public address |
| `STRIPE_SECRET_KEY`, `STRIPE_WEBHOOK_SECRET`, `STRIPE_PRICE_MONTHLY`, `STRIPE_PRICE_YEARLY` | Card payments (optional) |
| `FREE_TOKENS`, `PRO_TOKENS` | Monthly tokens per plan |

## Tests
```bash
cd webapp && pip install pytest anyio && python -m pytest -q
```

## Before real customers
* Have a lawyer review your terms of use and privacy policy. You store your users' client matters, so add a
  page about it, and mention it in the app.
* The model was fine-tuned on High Court judgments to extract case details and predict outcomes. Its answers to
  open legal questions come mostly from the base Qwen model and can be wrong. Keep the "not legal advice" notice.
* Add password reset by email (not built yet).
