"""
One command that runs the whole pipeline and RESUMES from where it stopped.

Everything is stored under --work (a Google Drive folder). Each step checks whether its
result is already there and skips it if so; a step that was interrupted (Colab disconnect)
continues from its last checkpoint. Just run the same command again.

  1 prepare    stream + clean judgments                  -> WORK/text/
  2 build      training data                             -> WORK/dataset/
  3 model      base model, verified (local disk + Drive backup)
  4 eval_base  score of the untouched model              -> WORK/runs/eval_base.json
  5 cpt        training phase 1 (judgment language)      -> WORK/runs/cpt/final
  6 sft        training phase 2 (tasks)                  -> WORK/runs/sft/final
  7 eval_sft   score of the fine-tuned model             -> WORK/runs/eval_sft.json
  8 merge      standalone model                          -> WORK/merged/
  9 gguf       Ollama file + Modelfile                   -> WORK/ollama/

  python pipeline.py --work /content/drive/MyDrive/legal_llm            # run / resume
  python pipeline.py --work ... --status                                 # show progress
  python pipeline.py --work ... --redo sft                               # redo a step and all after it
"""
import argparse, datetime, glob, json, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ["prepare", "build", "model", "eval_base", "cpt", "sft", "eval_sft", "merge", "gguf"]
GPU_STEPS = {"model", "eval_base", "cpt", "sft", "eval_sft", "merge", "gguf"}


class Pipeline:
    def __init__(self, a):
        self.a = a
        self.work = a.work
        self.text, self.data, self.runs = (os.path.join(a.work, d) for d in ("text", "dataset", "runs"))
        self.ollama_dir = os.path.join(a.work, "ollama")
        self.merged_drive = os.path.join(a.work, "merged")
        self.merged_local = "/content/merged" if os.path.isdir("/content") else os.path.join(a.work, "merged_local")
        self.pfile = os.path.join(a.work, "progress.json")
        for d in (self.work, self.text, self.data, self.runs):
            os.makedirs(d, exist_ok=True)
        self.p = json.load(open(self.pfile)) if os.path.exists(self.pfile) else {"steps": {}}
        self.model_path = a.model_id

    # ------------------------------------------------------------------ bookkeeping
    def save(self):
        tmp = self.pfile + ".tmp"
        json.dump(self.p, open(tmp, "w"), indent=1)
        os.replace(tmp, self.pfile)

    def mark(self, step, **info):
        self.p["steps"][step] = {"done": True, "at": datetime.datetime.now().isoformat(timespec="seconds"), **info}
        self.save()

    def done(self, step):
        return self.p["steps"].get(step, {}).get("done", False)

    def py(self, script, *args):
        cmd = [sys.executable, os.path.join(HERE, script), *map(str, args)]
        print("\n$", " ".join(cmd), flush=True)
        r = subprocess.run(cmd, cwd=HERE)
        if r.returncode != 0:
            sys.exit(f"\n✗ {script} stopped (exit {r.returncode}). Fix the error above, then run the same command "
                     "again: finished steps are skipped and training resumes from its last checkpoint.")

    def n_shards(self):
        return len(glob.glob(os.path.join(self.text, "**", "*.parquet"), recursive=True))

    def profile(self):
        """Training size per GPU. Saved on first use so a resumed run keeps the same settings."""
        if "profile" not in self.p and os.environ.get("PIPELINE_TEST_PROFILE"):  # tests only
            self.p["profile"] = json.loads(os.environ["PIPELINE_TEST_PROFILE"])
        if "profile" not in self.p:
            import torch
            vram = torch.cuda.get_device_properties(0).total_memory / 2**30
            if vram < 20:
                prof = {"cpt": 1500, "sft": 6000, "sft_epochs": 1}
            elif vram < 30:
                prof = {"cpt": 6000, "sft": 20000, "sft_epochs": 2}
            else:
                prof = {"cpt": 0, "sft": 0, "sft_epochs": 2}
            prof["gpu"] = torch.cuda.get_device_name(0)
            self.p["profile"] = prof
            self.save()
        return self.p["profile"]

    # ------------------------------------------------------------------ steps
    def s_prepare(self):
        a = self.a
        want = {"years": a.years, "courts": a.courts or "all", "max_docs_per_bench": a.max_docs_per_bench}
        info = self.p["steps"].get("prepare", {})
        if self.done("prepare") and all(info.get(k) == v for k, v in want.items()):
            return print("✓ prepare: done earlier", info)
        # new settings: already-finished partitions are still skipped, only new ones are read
        self.py("prepare_data.py", "--out", self.text, "--years", a.years, "--courts", a.courts,
                "--max-docs-per-bench", a.max_docs_per_bench, "--workers", os.cpu_count() or 2)
        self.mark("prepare", shards=self.n_shards(), **want)

    def s_build(self):
        shards = self.n_shards()
        info = self.p["steps"].get("build", {})
        if self.done("build") and info.get("shards") == shards and os.path.exists(os.path.join(self.data, "sft_train.jsonl")):
            return print("✓ build: done earlier", info)
        self.py("build_dataset.py", "--text-dir", self.text, "--out", self.data)
        stats = json.load(open(os.path.join(self.data, "stats.json")))
        self.mark("build", shards=shards, sft_train=stats.get("sft_train"), cpt_train_docs=stats.get("cpt_train_docs"))

    def s_model(self):
        sys.path.insert(0, HERE)
        from model_files import ensure_model
        self.model_path = ensure_model(self.a.model_id, "/content/models" if os.path.isdir("/content") else
                                       os.path.join(self.work, "models_local"), os.path.join(self.work, "models"))
        print("✓ model:", self.model_path)
        self.mark("model", path=self.model_path)

    def _eval(self, step, adapter):
        out = os.path.join(self.runs, f"{step}.json")
        if os.path.exists(out):
            return print(f"✓ {step}: done earlier ->", out)
        self.py("evaluate.py", "--model", self.model_path, "--adapter", adapter, "--data-dir", self.data,
                "--n-per-task", self.a.eval_n, "--out", out)
        self.mark(step)

    def s_eval_base(self):
        if self.a.skip_eval_base:
            return print("- eval_base: skipped (--skip-eval-base)")
        self._eval("eval_base", "none")

    def _train(self, phase, extra):
        final = os.path.join(self.runs, phase, "final", "adapter_config.json")
        if os.path.exists(final):
            return print(f"✓ {phase}: done earlier ->", os.path.dirname(final))
        prof = self.profile()
        n = prof[phase]
        args = ["--phase", phase, "--model", self.model_path, "--data-dir", self.data,
                "--output-dir", os.path.join(self.runs, phase), *extra]
        if n:
            args += ["--max-train-samples", n]
        self.py("train.py", *args)
        self.mark(phase)

    def s_cpt(self):
        self._train("cpt", ["--eval-every", 100])

    def s_sft(self):
        prof = self.profile()
        # Small GPUs (T4) run short Colab sessions: save a checkpoint every 50 steps (~30 min) and
        # keep each eval short, so a disconnect loses little.
        small = bool(prof.get("sft")) and prof["sft"] <= 6000
        every = ["--eval-every", 50, "--max-eval-samples", 150] if small else ["--eval-every", 200]
        self._train("sft", ["--init-adapter", os.path.join(self.runs, "cpt", "final"),
                            "--epochs", prof["sft_epochs"], *every])

    def s_eval_sft(self):
        self._eval("eval_sft", os.path.join(self.runs, "sft", "final"))

    def s_merge(self):
        sys.path.insert(0, HERE)
        from model_files import model_dir_ok
        if self.done("merge") and model_dir_ok(self.merged_drive):
            return print("✓ merge: done earlier ->", self.merged_drive)
        self.py("export.py", "merge", "--base", self.model_path, "--adapter", os.path.join(self.runs, "sft", "final"),
                "--out", self.merged_local, "--drive-copy", self.merged_drive)
        self.mark("merge")

    def s_gguf(self):
        sys.path.insert(0, HERE)
        from export import gguf_ok
        from model_files import _copy, model_dir_ok
        target = os.path.join(self.ollama_dir, f"{self.a.name}-{self.a.quant}.gguf")
        if self.done("gguf") and gguf_ok(target) and os.path.exists(os.path.join(self.ollama_dir, "Modelfile")):
            return print("✓ gguf: done earlier ->", target)
        if not model_dir_ok(self.merged_local):
            print("copying merged model from Drive to local disk...")
            _copy(self.merged_drive, self.merged_local)
        self.py("export.py", "gguf", "--merged", self.merged_local, "--out-dir", self.ollama_dir,
                "--name", self.a.name, "--quant", self.a.quant)
        self.mark("gguf", file=target)

    # ------------------------------------------------------------------ driver
    def status(self):
        print(f"progress in {self.pfile}")
        for s in STEPS:
            st = self.p["steps"].get(s)
            print(f"  {'✓' if st else '·'} {s:10s} {st.get('at', '') if st else ''}")
        if "profile" in self.p:
            print("  training profile:", self.p["profile"])

    def redo(self, step):
        for s in STEPS[STEPS.index(step):]:
            self.p["steps"].pop(s, None)
        paths = {"eval_base": [os.path.join(self.runs, "eval_base.json")],
                 "cpt": [os.path.join(self.runs, "cpt")], "sft": [os.path.join(self.runs, "sft")],
                 "eval_sft": [os.path.join(self.runs, "eval_sft.json")]}
        for s in STEPS[STEPS.index(step):]:
            for pth in paths.get(s, []):
                shutil.rmtree(pth, ignore_errors=True) if os.path.isdir(pth) else (os.path.exists(pth) and os.remove(pth))
        if STEPS.index(step) <= STEPS.index("cpt"):
            self.p.pop("profile", None)
        self.save()
        print(f"cleared '{step}' and every step after it")

    def run(self):
        import torch
        gpu = torch.cuda.is_available() or self.a.allow_cpu
        last = self.a.stop_after or STEPS[-1]
        for s in STEPS[: STEPS.index(last) + 1]:
            if s in GPU_STEPS and not gpu:
                self.status()
                return print(f"\n■ Next step '{s}' needs a GPU. Switch the runtime "
                             "(Runtime > Change runtime type > T4 GPU), re-run the setup cell, and run this again.")
            print(f"\n========== {s} ==========", flush=True)
            getattr(self, "s_" + s)()
        self.status()
        if last == "gguf":
            print(f"\n★ Finished. Ollama files are in {self.ollama_dir}\n"
                  f"  Download both files, then on your computer: ollama create {self.a.name} -f Modelfile")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--model-id", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--years", default="2010-2025")
    ap.add_argument("--courts", default="")
    ap.add_argument("--max-docs-per-bench", type=int, default=200)
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--skip-eval-base", action="store_true")
    ap.add_argument("--name", default="indian-hc-legal")
    ap.add_argument("--quant", default="Q4_K_M", help="Q4_K_M (~2.5 GB, recommended), Q5_K_M, Q8_0 (~4.3 GB)")
    ap.add_argument("--stop-after", choices=STEPS)
    ap.add_argument("--redo", choices=STEPS)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true", help=argparse.SUPPRESS)  # tests with a tiny model
    a = ap.parse_args()
    p = Pipeline(a)
    if a.status:
        return p.status()
    if a.redo:
        p.redo(a.redo)
    p.run()


if __name__ == "__main__":
    main()
