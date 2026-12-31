# Legal LLM API

Your fine-tuned model (Qwen3-4B, trained on Indian High Court judgments) is served on Modal with
vLLM. The API is **OpenAI-compatible**: any OpenAI SDK or tool works if you change the base URL and key.

| | |
|---|---|
| Base URL | `https://pdar7103-ligal--indian-legal-llm-serve.us-east.modal.run/v1` |
| Model name | `indian-hc-legal` |
| Auth | Header `Authorization: Bearer <LLM_API_KEY>` |
| Max context | 16,384 tokens (prompt + answer) |
| GPU | 1× NVIDIA L4 per container, up to 3 containers |

The key is stored in the Modal secret `legal-llm-api-key`. Keep it on your server only (the chat
website keeps it in its own secret). Never put it in browser or mobile-app code.

## Cold start
The API scales to zero. The first request after 5 idle minutes starts a GPU and loads the model,
which took about 3 minutes in testing; after that, answers take 1–2 seconds. Use a client timeout of at least
5 minutes, or call `GET /health` first to wake it.

## Endpoints

### `POST /v1/chat/completions`
```bash
curl https://pdar7103-ligal--indian-legal-llm-serve.us-east.modal.run/v1/chat/completions \
  -H "Authorization: Bearer $LLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "indian-hc-legal",
    "messages": [
      {"role": "system", "content": "You are a legal research assistant for Indian law. Cite statutes and cases. This is not legal advice."},
      {"role": "user", "content": "What is anticipatory bail under Indian law?"}
    ],
    "max_tokens": 600,
    "temperature": 0.3
  }'
```
Response:
```json
{
  "id": "chatcmpl-…",
  "object": "chat.completion",
  "model": "indian-hc-legal",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "…"}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 41, "completion_tokens": 180, "total_tokens": 221}
}
```

Main request fields:

| Field | Type | Notes |
|---|---|---|
| `model` | string | Always `indian-hc-legal` |
| `messages` | array | `{role: system \| user \| assistant, content}`; send the earlier turns for a conversation |
| `max_tokens` | int | Answer length limit. Prompt + answer must fit in 16,384 |
| `temperature` | float | 0–2. Use 0.2–0.4 for legal answers, 0 for extraction |
| `top_p` | float | Default 1.0 |
| `stream` | bool | `true` sends Server-Sent Events, word by word |
| `stream_options` | object | `{"include_usage": true}` adds token counts to the last event |
| `stop` | string or array | Stop sequences |
| `response_format` | object | `{"type": "json_object"}`, or `{"type": "json_schema", …}` for structured output |

### Streaming
With `"stream": true` the response is `text/event-stream`:
```
data: {"choices":[{"delta":{"content":"Anticipatory"}}]}
data: {"choices":[{"delta":{"content":" bail"}}]}
…
data: {"choices":[],"usage":{"prompt_tokens":41,"completion_tokens":180,"total_tokens":221}}
data: [DONE]
```

### `POST /v1/completions`
Plain-text completion (no chat template): `{"model": "indian-hc-legal", "prompt": "…", "max_tokens": 200}`.

### `GET /v1/models`
Lists the model. Needs the key.

### `GET /health`
Returns 200 once the model is loaded. No key needed. Use it to wake the API.

## Examples

**Python (OpenAI SDK)**
```python
from openai import OpenAI
client = OpenAI(base_url="https://pdar7103-ligal--indian-legal-llm-serve.us-east.modal.run/v1",
                api_key=os.environ["LLM_API_KEY"], timeout=300)
r = client.chat.completions.create(
    model="indian-hc-legal", max_tokens=600, temperature=0.3,
    messages=[{"role": "user", "content": "Summarise the grounds for quashing an FIR under Section 482 CrPC."}])
print(r.choices[0].message.content)

# streaming
for chunk in client.chat.completions.create(model="indian-hc-legal", stream=True,
        messages=[{"role": "user", "content": "What is Section 138 NI Act?"}]):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

**JavaScript (Node)**
```js
import OpenAI from "openai";
const client = new OpenAI({ baseURL: "https://pdar7103-ligal--indian-legal-llm-serve.us-east.modal.run/v1",
                            apiKey: process.env.LLM_API_KEY, timeout: 300_000 });
const r = await client.chat.completions.create({
  model: "indian-hc-legal", max_tokens: 600,
  messages: [{ role: "user", content: "What is anticipatory bail?" }] });
console.log(r.choices[0].message.content);
```

**Extracting case details from a judgment** (what the model was trained for)
```json
{"model": "indian-hc-legal", "temperature": 0, "max_tokens": 400,
 "messages": [{"role": "user", "content": "Extract the court, case number, parties, judges, date and outcome from this judgment as JSON:\n\n<judgment text>"}]}
```

## Errors
| Status | Meaning |
|---|---|
| 401 | Missing or wrong API key |
| 400 | Bad request, e.g. prompt + `max_tokens` longer than 16,384 tokens |
| 404 | Wrong model name or path |
| 5xx / timeout | GPU starting or busy. Retry after a few seconds, with a longer timeout |

## Limits and cost
* One L4 handles about 32 chats at once; Modal adds containers up to 3 (`MAX_CONTAINERS` in
  `modal_app/serve_model.py`).
* You pay only while a GPU runs (about 0.80 USD/hour per L4), from the first request until 5 idle minutes later.
* The model can be wrong about law. Show users a "not legal advice" notice.

## Operating it
* Logs and usage: Modal dashboard → app `indian-legal-llm`.
* New API key: `modal secret create legal-llm-api-key LLM_API_KEY=<new key> --force`, then redeploy,
  and update `LLM_API_KEY` in the website's `legal-webapp` secret.
* After retraining: re-upload the model to the volume `legal-llm-models` folder `indian-hc-legal`, then redeploy.
* Redeploy: `modal deploy modal_app/serve_model.py`.
