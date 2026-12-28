"""
Keep a local working folder in step with a Google Drive folder through rclone, so Kaggle (which cannot
mount Drive) works on the SAME folder as Colab: MyDrive/legal_llm.

  pull(): Drive -> local, at the start of a run (skips what is not needed: raw text, model copies)
  push(): local -> Drive, every few minutes during training and after each step

A checkpoint is uploaded as `checkpoint-N.partial` and renamed when complete, so the other platform
never resumes from a half-uploaded checkpoint. Checkpoints that training has rotated away locally are
removed from Drive too.
"""
import os, re, shutil, subprocess

CK = re.compile(r"^checkpoint-(\d+)$")
CK_FILES = ("trainer_state.json", "adapter_model.safetensors", "optimizer.pt")  # trainer_state.json is written last
NOT_SYNCED = ["text/**", "models/**", "merged/**", "_local/**", "hf_cache/**", "*.partial/**", "*.partial", "*.tmp",
              "gguf_tmp/**"]


def complete(ck_dir):
    return all(os.path.exists(os.path.join(ck_dir, f)) for f in CK_FILES)


def step_of(name):
    m = CK.match(name)
    return int(m.group(1)) if m else None


class DriveSync:
    def __init__(self, remote, work):
        self.remote, self.work = remote.rstrip("/"), work
        if not shutil.which("rclone"):
            raise SystemExit("rclone is not installed (the Kaggle notebook's setup cell installs it)")

    def rc(self, *args, check=True):
        r = subprocess.run(["rclone", *args], capture_output=True, text=True)
        if check and r.returncode != 0:
            raise RuntimeError(f"rclone {args[0]} failed: {r.stderr.strip()[-500:]}")
        return r

    def _filters(self, extra=()):
        out = []
        for pat in [*NOT_SYNCED, *extra]:
            out += ["--exclude", pat]
        return out

    def exists(self, path):
        return self.rc("lsf", f"{self.remote}/{path}", check=False).returncode == 0

    def lsdirs(self, path):
        r = self.rc("lsf", "--dirs-only", f"{self.remote}/{path}", check=False)
        return [d.rstrip("/") for d in r.stdout.split()] if r.returncode == 0 else []

    # ------------------------------------------------------------------ Drive -> local
    def pull(self):
        os.makedirs(self.work, exist_ok=True)
        extra = []
        if self.exists("runs/cpt/final/adapter_config.json"):
            extra.append("dataset/cpt_*")  # phase 1 is done: its (large) training text is not needed
        for phase in ("cpt", "sft"):       # a finished phase needs only final/, not its checkpoints
            if self.exists(f"runs/{phase}/final/adapter_config.json"):
                extra.append(f"runs/{phase}/checkpoint-*/**")
        print(f"⇣ copying {self.remote} from Google Drive (first time: a few minutes)...", flush=True)
        self.rc("copy", self.remote, self.work, "--transfers", "8", *self._filters(extra))

    def get_file(self, rel):
        self.rc("copyto", f"{self.remote}/{rel}", os.path.join(self.work, rel), check=False)

    def put_file(self, rel):
        self.rc("copyto", os.path.join(self.work, rel), f"{self.remote}/{rel}")

    def delete_file(self, rel):
        self.rc("deletefile", f"{self.remote}/{rel}", check=False)

    # ------------------------------------------------------------------ local -> Drive
    def push(self):
        self.rc("copy", self.work, self.remote, "--transfers", "8",
                *self._filters(["runs/*/checkpoint-*/**", "lock.json"]))
        runs = os.path.join(self.work, "runs")
        for phase in sorted(os.listdir(runs)) if os.path.isdir(runs) else []:
            pdir = os.path.join(runs, phase)
            if not os.path.isdir(pdir):
                continue
            local = {n for n in os.listdir(pdir) if CK.match(n) and complete(os.path.join(pdir, n))}
            remote = set(self.lsdirs(f"runs/{phase}"))
            for n in sorted(local - remote, key=step_of):
                dst = f"{self.remote}/runs/{phase}/{n}"
                self.rc("copy", os.path.join(pdir, n), dst + ".partial", "--transfers", "8")
                self.rc("moveto", dst + ".partial", dst)
                print(f"⇡ saved {phase}/{n} to Google Drive", flush=True)
            final_done = os.path.exists(os.path.join(pdir, "final", "adapter_config.json"))
            newest = float("inf") if final_done else max(map(step_of, local), default=None)
            for n in remote - local:
                s = step_of(n)
                old = s is not None and newest is not None and s < newest
                if old or n.endswith(".partial"):
                    self.rc("purge", f"{self.remote}/runs/{phase}/{n}", check=False)
