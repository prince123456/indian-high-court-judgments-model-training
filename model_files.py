"""
Get the base model onto Colab's local disk, verified, with a backup copy on Google Drive.

Why: downloading straight into a Google Drive folder corrupts the large .safetensors files
(the Hugging Face downloader writes them in pieces, which the Drive mount does not handle),
and transformers then fails with "SafetensorError: Error while deserializing header".

Order: valid local copy -> valid Drive copy (copied to local) -> fresh download to local
(then copied to Drive for next time). Every copy is checked file by file before use.
"""
import json, os, shutil, struct


def safetensors_ok(path):
    """True if the file's header parses and its size matches what the header describes."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            raw = f.read(8)
            if len(raw) < 8:
                return False
            n = struct.unpack("<Q", raw)[0]
            if n <= 0 or n > 100 * 2**20 or 8 + n > size:
                return False
            header = json.loads(f.read(n))
        end = max((v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"), default=0)
        return 8 + n + end == size
    except Exception:
        return False


def model_dir_ok(d):
    if not os.path.isfile(os.path.join(d, "config.json")):
        return False
    idx = os.path.join(d, "model.safetensors.index.json")
    if os.path.isfile(idx):
        try:
            files = set(json.load(open(idx))["weight_map"].values())
        except Exception:
            return False
    else:
        files = {f for f in os.listdir(d) if f.endswith(".safetensors")}
    return bool(files) and all(safetensors_ok(os.path.join(d, f)) for f in files)


def _copy(src, dst):
    tmp = dst.rstrip("/") + ".partial"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp, ignore=shutil.ignore_patterns(".cache"))
    shutil.rmtree(dst, ignore_errors=True)
    os.rename(tmp, dst)


def ensure_model(model_id, local_root="/content/models", drive_root=None):
    if os.path.isdir(model_id) and model_dir_ok(model_id):  # already a local model folder
        return model_id
    name = model_id.split("/")[-1]
    local = os.path.join(local_root, name)
    drive = os.path.join(drive_root, name) if drive_root else None
    os.makedirs(local_root, exist_ok=True)

    if model_dir_ok(local):
        print("base model: using local copy", local)
        return local
    if drive and model_dir_ok(drive):
        print("base model: copying verified Drive backup to local disk (1-3 min)...")
        _copy(drive, local)
        if model_dir_ok(local):
            return local
        print("  local copy failed the check, downloading instead")
    elif drive and os.path.exists(drive):
        print("base model: Drive backup is damaged, deleting it")
        shutil.rmtree(drive, ignore_errors=True)

    from huggingface_hub import snapshot_download
    for attempt in (1, 2):
        print(f"base model: downloading {model_id} to local disk (attempt {attempt})...")
        snapshot_download(model_id, local_dir=local, force_download=attempt > 1,
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
        if model_dir_ok(local):
            break
    else:
        raise RuntimeError(f"downloaded files for {model_id} are still damaged; check disk space with !df -h /content")

    if drive:
        try:
            os.makedirs(drive_root, exist_ok=True)
            print("base model: saving a backup copy to Drive for next time...")
            _copy(local, drive)
            print("  Drive backup", "verified" if model_dir_ok(drive) else "FAILED the check (will re-download next time)")
        except Exception as e:
            print("  could not save Drive backup:", e)
    return local
