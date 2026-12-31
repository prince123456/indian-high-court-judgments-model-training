"""
Serverless model API on Modal: your fine-tuned model behind an OpenAI-compatible endpoint (vLLM).

The merged model (MyDrive/legal_llm/merged) is uploaded once to the Modal Volume `legal-llm-models`
by Deploy_to_Modal.ipynb. A GPU container starts when a request comes in and stops after
SCALEDOWN_SECONDS without requests, so you pay only while it's in use.

  modal deploy modal_app/serve_model.py
  -> https://<workspace>--indian-legal-llm-serve.modal.run/v1/chat/completions   (Authorization: Bearer <LLM_API_KEY>)

Settings (environment variables when you deploy):
  MODEL_FOLDER  folder in the volume, default indian-hc-legal
  GPU           default L4 (24 GB, cheapest that fits a 4B model with room for many chats); A10G also works
"""
import os
import subprocess
import threading

import modal

MODEL_FOLDER = os.environ.get("MODEL_FOLDER", "indian-hc-legal")
GPU = os.environ.get("GPU", "L4")
SCALEDOWN_SECONDS = 300      # keep a container warm 5 minutes after the last request
MAX_CONTAINERS = 3           # upper bound on GPUs running at once (= upper bound on cost)
MODELS = "/models"
PORT = 8000

volume = modal.Volume.from_name("legal-llm-models", create_if_missing=True)
if os.environ.get("VLLM_IMAGE_ID"):   # an image already built with the same packages (faster deploys)
    image = modal.Image.from_id(os.environ["VLLM_IMAGE_ID"]).env({"MODEL_FOLDER": MODEL_FOLDER})
else:
    image = (modal.Image.debian_slim(python_version="3.12")
             .apt_install("build-essential")      # Triton compiles GPU kernels at startup and needs gcc
             .uv_pip_install("vllm==0.36.0")
             .env({"HF_HUB_OFFLINE": "1", "VLLM_LOGGING_LEVEL": "WARNING", "CC": "gcc",
                   "MODEL_FOLDER": MODEL_FOLDER}))
app = modal.App("indian-legal-llm")


@app.function(image=image, gpu=GPU, volumes={MODELS: volume},
              secrets=[modal.Secret.from_name("legal-llm-api-key")],  # LLM_API_KEY
              scaledown_window=SCALEDOWN_SECONDS, max_containers=MAX_CONTAINERS, timeout=60 * 60)
@modal.concurrent(max_inputs=32)          # one GPU serves many chats at once (vLLM batches them)
@modal.web_server(port=PORT, startup_timeout=15 * 60)
def serve():
    path = f"{MODELS}/{MODEL_FOLDER}"
    if not os.path.exists(f"{path}/config.json"):
        raise RuntimeError(f"no model in the volume at {path}: run the upload step of Deploy_to_Modal.ipynb")
    proc = subprocess.Popen([
        "vllm", "serve", path,
        "--served-model-name", MODEL_FOLDER,
        "--host", "0.0.0.0", "--port", str(PORT),
        "--api-key", os.environ["LLM_API_KEY"],
        "--max-model-len", "16384",         # chat history + a pasted judgment (Qwen3-4B reads far more)
        "--gpu-memory-utilization", "0.90",
    ])

    def exit_if_vllm_dies():
        # without this, a crash leaves Modal waiting for port 8000 until startup_timeout (15 minutes of GPU time)
        code = proc.wait()
        print(f"vllm exited with code {code}", flush=True)
        os._exit(1)
    threading.Thread(target=exit_if_vllm_dies, daemon=True).start()
