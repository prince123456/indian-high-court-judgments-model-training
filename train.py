"""
Stage 3 - QLoRA training on Colab (T4 16 GB / L4 24 GB / A100 40-80 GB), in two phases:

  phase "cpt": domain-adaptive continued pre-training on raw judgment text (packed),
               teaches the model Indian legal language, citations, court structure.
  phase "sft": supervised fine-tuning on the extraction + outcome tasks, loss only on
               the answer tokens, starting from the CPT adapter.

Everything is checkpointed to --output-dir (put it on Google Drive). Re-running the same
command after a Colab disconnect resumes from the last checkpoint automatically.

Examples:
  python train.py --phase cpt --data-dir DATA --output-dir OUT/cpt
  python train.py --phase sft --data-dir DATA --output-dir OUT/sft --init-adapter OUT/cpt/final
"""
import argparse, glob, json, math, os, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback, TrainerCallback, set_seed
from trl import SFTConfig, SFTTrainer

DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"


def gpu_profile():
    if not torch.cuda.is_available():
        return {"name": "cpu", "vram": 0, "bf16": False}
    p = torch.cuda.get_device_properties(0)
    # bf16 only with hardware support (A100/L4/H100, compute capability >= 8). torch.cuda.is_bf16_supported()
    # also says True on a T4 (software emulation), which is slow and breaks TRL's fp32-accumulating loss kernel.
    return {"name": p.name, "vram": p.total_memory / 2**30, "bf16": p.major >= 8, "cc": (p.major, p.minor)}


def last_complete_checkpoint(folder):
    """Newest checkpoint-N that was written completely (trainer_state.json is saved last). A checkpoint
    cut off by a disconnect is skipped instead of crashing the resume."""
    best = None
    for d in glob.glob(os.path.join(folder, "checkpoint-*")):
        n = os.path.basename(d).split("-")[-1]
        if n.isdigit() and all(os.path.exists(os.path.join(d, f)) for f in
                               ("trainer_state.json", "adapter_model.safetensors", "optimizer.pt")):
            if best is None or int(n) > best[0]:
                best = (int(n), d)
    return best[1] if best else None


PAUSED = 3  # exit code: stopped on purpose at the time limit, checkpoint saved
SMALL_BATCH_MARKER = ".micro_batch_1"  # written after an out-of-memory error: use micro batch 1 from then on


class TimeLimit(TrainerCallback):
    """Save a checkpoint and stop before `deadline` (unix time), so a session that is about to end
    (Kaggle/Colab time limit, or a chunk size you chose) loses nothing."""

    def __init__(self, deadline):
        self.deadline, self.paused, self.last, self.step_time = deadline, False, None, 0.0

    def on_step_end(self, args, state, control, **kw):
        now = time.time()
        if self.last is not None:
            self.step_time = max(self.step_time * 0.8, now - self.last)  # slow to forget a slow step
        self.last = now
        if self.deadline and now + 2 * self.step_time + 120 > self.deadline and state.global_step < state.max_steps:
            self.paused = True
            control.should_save = True
            control.should_training_stop = True
        return control


def patch_trl_for_old_gpus(cc):
    """TRL's chunked loss calls torch.addmm(..., out_dtype=float32), which needs compute capability >= 8.
    On older GPUs (T4 = 7.5, V100 = 7.0) make it take its plain fp32 path instead."""
    if cc[0] >= 8:
        return
    for mod in ("trl.kernels.chunked_logprob", "trl.kernels.chunked_divergence"):
        try:
            m = __import__(mod, fromlist=["_MM_OUT_DTYPE"])
            if hasattr(m, "_MM_OUT_DTYPE"):
                m._MM_OUT_DTYPE = False
        except ImportError:
            pass


def auto_batch(vram, max_len):
    """Per-device batch for a ~4B model in 4-bit with gradient checkpointing."""
    # T4 (15 GB): 2 sequences of 2048 per micro batch used ~6 GB with 1; if it ever runs out of memory,
    # train.py restarts itself with 1 (see SMALL_BATCH_MARKER)
    tokens = 4096 if vram < 20 else 12288 if vram < 30 else 32768 if vram < 50 else 65536
    return max(1, tokens // max_len)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["cpt", "sft"], required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--init-adapter", default=None, help="continue from this LoRA adapter (CPT -> SFT)")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=None, help="default: cpt 1, sft 2")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=None, help="default: cpt 1e-4, sft 2e-4")
    ap.add_argument("--lora-r", type=int, default=None, help="default: cpt 64, sft 32")
    ap.add_argument("--effective-batch", type=int, default=None, help="sequences per optimizer step; default cpt 32, sft 16")
    ap.add_argument("--batch-size", type=int, default=None, help="per-device micro batch (auto from VRAM)")
    ap.add_argument("--max-train-samples", type=int, default=None)
    ap.add_argument("--max-eval-samples", type=int, default=400)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deadline", type=float, default=0,
                    help="unix time: save a checkpoint and pause (exit code 3) before this time")
    a = ap.parse_args()
    set_seed(a.seed)

    cpt = a.phase == "cpt"
    epochs = a.epochs or (1.0 if cpt else 2.0)
    lr = a.lr or (1e-4 if cpt else 2e-4)
    r = a.lora_r or (64 if cpt else 32)
    eff = a.effective_batch or (32 if cpt else 16)
    gpu = gpu_profile()
    if "cc" in gpu:
        patch_trl_for_old_gpus(gpu["cc"])
    bs = a.batch_size or (auto_batch(gpu["vram"], a.max_len) if gpu["vram"] else 1)
    marker = os.path.join(a.output_dir, SMALL_BATCH_MARKER)
    if os.path.exists(marker):
        bs = 1
    bs = min(bs, eff)
    accum = max(1, math.ceil(eff / bs))
    use_4bit = torch.cuda.is_available() and not a.no_4bit
    dtype = torch.bfloat16 if gpu["bf16"] else torch.float16 if torch.cuda.is_available() else torch.float32
    print(f"GPU={gpu['name']} VRAM={gpu['vram']:.0f}GB bf16={gpu['bf16']} | phase={a.phase} "
          f"micro_batch={bs} grad_accum={accum} lr={lr} lora_r={r} 4bit={use_4bit}", flush=True)

    # ------------------------------------------------------------------ tokenizer + model
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    load_kw = {"dtype": dtype}
    if use_4bit:
        from transformers import BitsAndBytesConfig
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
        load_kw["device_map"] = {"": 0}
    if gpu["bf16"]:
        load_kw["attn_implementation"] = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(a.model, **load_kw)
    model.config.use_cache = False
    if use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={"use_reentrant": False})

    peft_config = None
    if a.init_adapter:
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
        print(f"continuing from adapter {a.init_adapter}")
    else:
        peft_config = LoraConfig(r=r, lora_alpha=r * 2 if not cpt else r, lora_dropout=0.05,
                                 target_modules="all-linear", bias="none", task_type="CAUSAL_LM")

    # ------------------------------------------------------------------ data
    files = {"train": os.path.join(a.data_dir, f"{a.phase}_train.jsonl"),
             "validation": os.path.join(a.data_dir, f"{a.phase}_val.jsonl")}
    ds = load_dataset("json", data_files=files)
    keep = ["text"] if cpt else ["prompt", "completion"]
    ds = ds.select_columns(keep)
    if a.max_train_samples and not cpt:
        # filter only a sample instead of all ~115k examples (saves ~5 min per session); same seed = same sample
        ds["train"] = ds["train"].shuffle(seed=a.seed).select(range(min(int(a.max_train_samples * 1.15) + 100,
                                                                        len(ds["train"]))))
    if not cpt:
        # drop (do not truncate) examples longer than max_len: truncating would cut off the answer
        def fits(ex):
            ids = tok.apply_chat_template(ex["prompt"] + ex["completion"], tokenize=True)
            ids = ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids
            return len(ids) <= a.max_len
        n0 = {k: len(v) for k, v in ds.items()}
        ds = ds.filter(fits, num_proc=min(4, os.cpu_count() or 1))
        print("dropped as too long:", {k: n0[k] - len(v) for k, v in ds.items()})
    if a.max_train_samples:
        ds["train"] = ds["train"].shuffle(seed=a.seed).select(range(min(a.max_train_samples, len(ds["train"]))))
    if a.max_eval_samples:
        ds["validation"] = ds["validation"].shuffle(seed=a.seed).select(range(min(a.max_eval_samples, len(ds["validation"]))))

    # ------------------------------------------------------------------ training config
    cfg = SFTConfig(
        output_dir=a.output_dir,
        num_train_epochs=epochs, max_steps=a.max_steps,
        per_device_train_batch_size=bs, per_device_eval_batch_size=bs,
        gradient_accumulation_steps=accum,
        learning_rate=lr, lr_scheduler_type="cosine", warmup_steps=0.03,
        weight_decay=0.01, max_grad_norm=1.0,
        optim="paged_adamw_8bit" if use_4bit else "adamw_torch",
        bf16=gpu["bf16"], fp16=torch.cuda.is_available() and not gpu["bf16"],
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=a.max_len,
        packing=cpt,                                  # pack raw text, never pack SFT pairs
        dataset_text_field="text" if cpt else None,
        completion_only_loss=None if cpt else True,   # SFT: loss only on the answer
        neftune_noise_alpha=None if cpt else 5,       # NEFTune: small, proven SFT gain
        eval_strategy="steps", eval_steps=a.eval_every,
        save_strategy="steps", save_steps=a.eval_every, save_total_limit=3,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        logging_steps=10, report_to="none", seed=a.seed,
        dataloader_num_workers=2 if torch.cuda.is_available() else 0,
    )
    timer = TimeLimit(a.deadline)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds["train"], eval_dataset=ds["validation"],
                         processing_class=tok, peft_config=peft_config,
                         callbacks=[EarlyStoppingCallback(early_stopping_patience=3), timer])
    trainer.model.print_trainable_parameters()

    resume = last_complete_checkpoint(a.output_dir)
    if resume:
        print("resuming from", resume)
    try:
        trainer.train(resume_from_checkpoint=resume)
    except torch.OutOfMemoryError:
        if bs == 1:
            raise
        # same effective batch either way, so the run continues exactly where it was
        os.makedirs(a.output_dir, exist_ok=True)
        open(marker, "w").write("out of GPU memory with micro batch %d\n" % bs)
        print(f"\nout of GPU memory with micro batch {bs}: restarting with micro batch 1 "
              "from the last checkpoint", flush=True)
        sys.stdout.flush(); sys.stderr.flush()
        os.execv(sys.executable, [sys.executable] + sys.argv)
    if timer.paused:
        print(f"\n⏸ time limit reached: checkpoint saved at step {trainer.state.global_step}/{trainer.state.max_steps}."
              " Run again to continue from here.", flush=True)
        sys.exit(PAUSED)

    final = os.path.join(a.output_dir, "final")
    trainer.save_model(final)
    tok.save_pretrained(final)
    metrics = trainer.evaluate()
    metrics["eval_perplexity"] = math.exp(min(metrics["eval_loss"], 20))
    json.dump(metrics, open(os.path.join(final, "eval_metrics.json"), "w"), indent=1)
    print("saved best adapter to", final, "| eval:", metrics)


if __name__ == "__main__":
    main()
