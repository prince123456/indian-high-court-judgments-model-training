"""
One command that runs the whole pipeline and RESUMES from where it stopped.
Two models, each in its own folder: --source hc (High Court, default) and --source sc (Supreme Court).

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
import argparse, datetime, glob, json, os, shutil, socket, subprocess, sys, time, uuid

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ["prepare", "build", "model", "eval_base", "cpt", "sft", "eval_sft", "merge", "gguf"]
GPU_STEPS = {"model", "eval_base", "cpt", "sft", "eval_sft", "merge", "gguf"}
PAUSED = 3  # train.py exit code: stopped at the time limit, checkpoint saved
SIZES = {  # training examples per phase when --size is given (T4: ~35 s per 16 SFT examples)
    "small": {"cpt": 1500, "sft": 6000, "sft_epochs": 1},     # T4: ~1.5 h + ~3.5 h
    "medium": {"cpt": 3000, "sft": 12000, "sft_epochs": 1},   # T4: ~3 h + ~7 h
    "large": {"cpt": 6000, "sft": 24000, "sft_epochs": 1},    # T4: ~6 h + ~14 h
}


LOCK_STALE_MIN = 12  # a lock not refreshed for this long belongs to a session that has died


SC_SIZES = {  # Supreme Court model (--source sc); every judgment is in the data either way
    "all": {"cpt": 0, "sft": 0, "sft_epochs": 1},          # train on all of it (~43k judgments): T4 ~50-60 h
    "quick": {"cpt": 8000, "sft": 10000, "sft_epochs": 1},  # a first usable model: T4 ~12 h
}
SOURCES = {"hc": {"prepare": "prepare_data.py", "build": "build_dataset.py", "years": "2010-2025",
                  "name": "indian-hc-legal"},
           "sc": {"prepare": "prepare_sc.py", "build": "build_dataset_sc.py", "years": "1950-2026",
                  "name": "indian-sc-legal"}}


class Paused(Exception):
    pass


def platform_name():
    return "kaggle" if os.path.isdir("/kaggle") else "colab" if os.path.isdir("/content") else socket.gethostname()


def scratch_dir(work):
    """Fast local disk for big temporary files (base model, merged model): not the saved folder."""
    d = os.environ.get("SCRATCH") or ("/content" if os.path.isdir("/content") else os.path.join(work, "_local"))
    os.makedirs(d, exist_ok=True)
    return d


class Pipeline:
    def __init__(self, a):
        self.a = a
        self.work = a.work
        self.text, self.data, self.runs = (os.path.join(a.work, d) for d in ("text", "dataset", "runs"))
        self.ollama_dir = os.path.join(a.work, "ollama")
        self.merged_drive = os.path.join(a.work, "merged")
        self.scratch = scratch_dir(a.work)
        self.merged_local = os.path.join(self.scratch, "merged")
        self.deadline = time.time() + a.max_minutes * 60 if a.max_minutes else 0
        self.pfile = os.path.join(a.work, "progress.json")
        self.lockfile = os.path.join(a.work, "lock.json")
        self.session = f"{platform_name()}-{uuid.uuid4().hex[:6]}"
        self.sync, self.last_push, self.last_beat = None, time.time(), 0
        if a.remote:  # Kaggle: the shared folder is on Google Drive, reached through rclone
            sys.path.insert(0, HERE)
            from drive_sync import DriveSync
            self.sync = DriveSync(a.remote, a.work)
        for d in (self.work, self.text, self.data, self.runs):
            os.makedirs(d, exist_ok=True)
        self.model_path = a.model_id
        self.load()

    def load(self):
        self.p = json.load(open(self.pfile)) if os.path.exists(self.pfile) else {"steps": {}}
        src = self.p.get("source", "hc" if self.p["steps"] else self.a.source)
        if src != self.a.source:
            sys.exit(f"\n■ The folder {self.work} holds the '{src}' model, but this run is for '{self.a.source}'. "
                     "Use a separate folder for each model (High Court: legal_llm, Supreme Court: sc_legal_llm).")
        self.p["source"] = src

    # ------------------------------------------------------------------ bookkeeping
    def save(self):
        tmp = self.pfile + ".tmp"
        json.dump(self.p, open(tmp, "w"), indent=1)
        os.replace(tmp, self.pfile)

    def mark(self, step, **info):
        self.p["steps"][step] = {"done": True, "at": datetime.datetime.now().isoformat(timespec="seconds"),
                                 "by": platform_name(), **info}
        self.save()
        self.push(force=True)

    def done(self, step):
        return self.p["steps"].get(step, {}).get("done", False)

    # ------------------------------------------------------------------ one session at a time
    def read_lock(self):
        if self.sync:
            self.sync.get_file("lock.json")
        try:
            return json.load(open(self.lockfile))
        except Exception:
            return None

    def acquire(self):
        lock = self.read_lock()
        if lock and lock.get("session") != self.session and not self.a.force:
            age = (time.time() - lock.get("beat", 0)) / 60
            if age < LOCK_STALE_MIN:
                sys.exit(f"\n■ Another session ({lock.get('platform')}) is using this folder: it was active "
                         f"{age:.0f} min ago. Colab and Kaggle must take turns. Stop that one first, or wait "
                         f"until {LOCK_STALE_MIN} min after it stopped. If you are sure it is not running, "
                         "run again with --force (notebook: FORCE = True).")
            print(f"(an old lock from {lock.get('platform')}, {age:.0f} min ago, was left by a session that ended)")
        self.beat(force=True)

    def beat(self, force=False):
        if not force and time.time() - self.last_beat < 60:
            return
        self.last_beat = time.time()
        tmp = self.lockfile + ".tmp"
        json.dump({"session": self.session, "platform": platform_name(), "beat": time.time(),
                   "at": datetime.datetime.now().isoformat(timespec="seconds")}, open(tmp, "w"))
        os.replace(tmp, self.lockfile)
        if self.sync:
            self.sync.put_file("lock.json")

    def release(self):
        if os.path.exists(self.lockfile):
            os.remove(self.lockfile)
        if self.sync:
            self.sync.delete_file("lock.json")

    def push(self, force=False):
        if self.sync and (force or time.time() - self.last_push > 300):
            self.last_push = time.time()
            try:
                self.sync.push()
            except Exception as e:  # a failed upload must not stop training; it is retried next time
                print("! upload to Google Drive failed, will retry:", e, flush=True)

    def py(self, script, *args):
        cmd = [sys.executable, os.path.join(HERE, script), *map(str, args)]
        print("\n$", " ".join(cmd), flush=True)
        proc = subprocess.Popen(cmd, cwd=HERE)
        while True:
            try:
                proc.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                self.beat()
                self.push()   # Kaggle: new checkpoints go to Drive every ~5 min
        self.push(force=True)
        r = proc
        if r.returncode == PAUSED:
            raise Paused()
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
            if self.a.source == "sc":
                prof = dict(SC_SIZES[self.a.size if self.a.size in SC_SIZES else "all"])
            elif self.a.size in SIZES:
                prof = dict(SIZES[self.a.size])
            elif vram < 20:
                prof = {"cpt": 1500, "sft": 6000, "sft_epochs": 1}
            elif vram < 30:
                prof = {"cpt": 6000, "sft": 20000, "sft_epochs": 2}
            else:
                prof = {"cpt": 0, "sft": 0, "sft_epochs": 2}
            prof["gpu"] = torch.cuda.get_device_name(0)
            prof["small_gpu"] = vram < 20
            self.p["profile"] = prof
            self.save()
        return self.p["profile"]

    # ------------------------------------------------------------------ steps
    def s_prepare(self):
        a = self.a
        if a.source == "sc":
            want = {"years": a.years}
        else:
            want = {"years": a.years, "courts": a.courts or "all", "max_docs_per_bench": a.max_docs_per_bench}
        info = self.p["steps"].get("prepare", {})
        if self.done("prepare") and all(info.get(k) == v for k, v in want.items()):
            return print("✓ prepare: done earlier", info)
        # new settings: already-finished partitions are still skipped, only new ones are read
        if a.source == "sc":
            self.py("prepare_sc.py", "--out", self.text, "--years", a.years, "--workers", os.cpu_count() or 2)
        else:
            self.py("prepare_data.py", "--out", self.text, "--years", a.years, "--courts", a.courts,
                    "--max-docs-per-bench", a.max_docs_per_bench, "--workers", os.cpu_count() or 2)
        self.mark("prepare", shards=self.n_shards(), **want)

    def s_build(self):
        shards = self.n_shards()
        info = self.p["steps"].get("build", {})
        # shards == 0: the dataset was copied in without text/ (e.g. uploaded to Kaggle): keep it
        if self.done("build") and (info.get("shards") == shards or shards == 0) \
                and os.path.exists(os.path.join(self.data, "sft_train.jsonl")):
            return print("✓ build: done earlier", info)
        self.py(SOURCES[self.a.source]["build"], "--text-dir", self.text, "--out", self.data)
        stats = json.load(open(os.path.join(self.data, "stats.json")))
        self.mark("build", shards=shards, sft_train=stats.get("sft_train"), cpt_train_docs=stats.get("cpt_train_docs"))

    def s_model(self):
        sys.path.insert(0, HERE)
        from model_files import ensure_model
        backup = None if self.a.no_backups else os.path.join(self.work, "models")
        self.model_path = ensure_model(self.a.model_id, os.path.join(self.scratch, "models"), backup)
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
        if self.deadline:
            if self.deadline - time.time() < 15 * 60:  # loading the model + data alone takes ~10 min
                raise Paused()
            args += ["--deadline", int(self.deadline)]
        self.py("train.py", *args)
        self.mark(phase)
        # the best adapter is in final/: drop the checkpoints (GBs each) to save space
        for ck in glob.glob(os.path.join(self.runs, phase, "checkpoint-*")):
            shutil.rmtree(ck, ignore_errors=True)

    def small_gpu(self):
        prof = self.profile()
        return prof.get("small_gpu", bool(prof.get("sft")) and prof["sft"] <= 6000)

    def s_cpt(self):
        # small GPUs (T4): a checkpoint about every 30 min and short evals, so a disconnect loses little
        every = ["--eval-every", 25, "--max-eval-samples", 100] if self.small_gpu() else ["--eval-every", 100]
        self._train("cpt", every)

    def s_sft(self):
        prof = self.profile()
        every = ["--eval-every", 50, "--max-eval-samples", 150] if self.small_gpu() else ["--eval-every", 200]
        self._train("sft", ["--init-adapter", os.path.join(self.runs, "cpt", "final"),
                            "--epochs", prof["sft_epochs"], *every])

    def s_eval_sft(self):
        self._eval("eval_sft", os.path.join(self.runs, "sft", "final"))

    def s_merge(self):
        sys.path.insert(0, HERE)
        from model_files import model_dir_ok
        if self.done("merge") and (model_dir_ok(self.merged_drive) or model_dir_ok(self.merged_local)):
            return print("✓ merge: done earlier")
        if self.done("gguf"):
            return print("✓ merge: not needed, the Ollama file is made")
        args = ["--base", self.model_path, "--adapter", os.path.join(self.runs, "sft", "final"), "--out", self.merged_local]
        if not self.a.no_backups:
            args += ["--drive-copy", self.merged_drive]
        self.py("export.py", "merge", *args)
        self.mark("merge")

    def s_gguf(self):
        sys.path.insert(0, HERE)
        from export import gguf_ok
        from model_files import _copy, model_dir_ok
        target = os.path.join(self.ollama_dir, f"{self.a.name}-{self.a.quant}.gguf")
        if self.done("gguf") and gguf_ok(target) and os.path.exists(os.path.join(self.ollama_dir, "Modelfile")):
            return print("✓ gguf: done earlier ->", target)
        if not model_dir_ok(self.merged_local):
            if model_dir_ok(self.merged_drive):
                print("copying merged model from Drive to local disk...")
                _copy(self.merged_drive, self.merged_local)
            else:  # no backup kept (Kaggle): merge again, ~5 min
                self.p["steps"].pop("merge", None)
                self.s_merge()
        self.py("export.py", "gguf", "--merged", self.merged_local, "--out-dir", self.ollama_dir,
                "--name", self.a.name, "--quant", self.a.quant, "--source", self.a.source)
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
                if self.sync:  # also on Drive, or the next pull would bring it back
                    rel = os.path.relpath(pth, self.work)
                    self.sync.rc("purge" if not rel.endswith(".json") else "deletefile",
                                 f"{self.sync.remote}/{rel}", check=False)
        if STEPS.index(step) <= STEPS.index("cpt"):
            self.p.pop("profile", None)
        self.save()
        print(f"cleared '{step}' and every step after it")

    def pull(self):
        if self.sync:
            self.sync.pull()
            self.load()

    def run(self, redo=None):
        self.pull()
        self.acquire()   # before changing anything: never two sessions on one folder
        try:
            if redo:
                self.redo(redo)
            self._run()
        finally:
            self.push(force=True)
            self.release()

    def _run(self):
        import torch
        gpu = torch.cuda.is_available() or self.a.allow_cpu
        last = self.a.stop_after or STEPS[-1]
        for s in STEPS[: STEPS.index(last) + 1]:
            if s in GPU_STEPS and not gpu:
                self.status()
                return print(f"\n■ Next step '{s}' needs a GPU. Colab: Runtime > Change runtime type > T4 GPU. "
                             "Kaggle: Settings > Accelerator > GPU T4 x2. Then run the setup cell and this again.")
            print(f"\n========== {s} ==========", flush=True)
            try:
                getattr(self, "s_" + s)()
            except Paused:
                self.status()
                return print(f"\n⏸ Paused at '{s}' (time limit of {self.a.max_minutes} min). Everything so far is "
                             "saved. Run the same cells again (next session) to continue from here.")
        self.status()
        if last == "gguf":
            print(f"\n★ Finished. Ollama files are in {self.ollama_dir}\n"
                  f"  Download both files, then on your computer: ollama create {self.a.name} -f Modelfile")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--model-id", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--source", choices=list(SOURCES), default="hc",
                    help="hc = High Court model (legal_llm), sc = Supreme Court model (sc_legal_llm)")
    ap.add_argument("--years", default=None, help="default: hc 2010-2025, sc 1950-2026 (all)")
    ap.add_argument("--courts", default="")
    ap.add_argument("--max-docs-per-bench", type=int, default=200)
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--skip-eval-base", action="store_true")
    ap.add_argument("--name", default=None, help="Ollama model name (default: indian-hc-legal / indian-sc-legal)")
    ap.add_argument("--quant", default="Q4_K_M", help="Q4_K_M (~2.5 GB, recommended), Q5_K_M, Q8_0 (~4.3 GB)")
    ap.add_argument("--stop-after", choices=STEPS)
    ap.add_argument("--redo", choices=STEPS)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=0,
                    help="stop training cleanly (checkpoint saved) after this many minutes of this run; 0 = no limit")
    ap.add_argument("--size", choices=list(SIZES) + list(SC_SIZES),
                    help="how much to train, set before training starts (hc: small/medium/large, sc: all/quick)")
    ap.add_argument("--no-backups", action="store_true",
                    help="keep no copy of the base/merged model in --work (Kaggle: output is limited to 20 GB)")
    ap.add_argument("--remote", help="rclone path of the shared Drive folder, e.g. gdrive:legal_llm (Kaggle)")
    ap.add_argument("--force", action="store_true", help="ignore another session's lock (only if it is not running)")
    ap.add_argument("--allow-cpu", action="store_true", help=argparse.SUPPRESS)  # tests with a tiny model
    a = ap.parse_args()
    a.years = a.years or SOURCES[a.source]["years"]
    a.name = a.name or SOURCES[a.source]["name"]
    p = Pipeline(a)
    if a.status:
        if p.sync:
            p.sync.get_file("progress.json")
            p.load()
        lock = p.read_lock()
        if lock:
            print(f"lock: {lock.get('platform')} active {(time.time() - lock.get('beat', 0)) / 60:.0f} min ago")
        return p.status()
    p.run(a.redo)


if __name__ == "__main__":
    main()
