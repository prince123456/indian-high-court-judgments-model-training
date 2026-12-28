"""
Export the fine-tuned model:
  merge : base model + LoRA adapter -> one standalone model folder (fp16 safetensors)
  gguf  : merged folder -> quantized GGUF file + Ollama Modelfile (uses llama.cpp)

  python export.py merge --base /content/models/Qwen3-4B-Instruct-2507 --adapter RUNS/sft/final \
         --out /content/merged --drive-copy WORK/merged
  python export.py gguf --merged /content/merged --out-dir WORK/ollama --name indian-hc-legal --quant Q4_K_M
"""
import argparse, os, shutil, subprocess, sys

from model_files import _copy, model_dir_ok

LLAMA_CPP = os.environ.get("LLAMA_CPP_DIR", "/content/llama.cpp")
MODELFILE_TEMPLATE = '''# Ollama model: {title}
# Usage (in the folder that holds this file and the .gguf file):
#   ollama create {name} -f Modelfile
#   ollama run {name}
FROM ./{gguf}

TEMPLATE """{{{{ if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}{{{{ if .Prompt }}}}<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
{{{{ .Response }}}}<|im_end|>
"""

SYSTEM """{system}"""

PARAMETER temperature 0
PARAMETER num_ctx 4096
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
'''


def run(cmd, **kw):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def gguf_ok(path, min_bytes=int(os.environ.get("GGUF_MIN_BYTES", 100 * 2**20))):  # env: tests only
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"GGUF" and os.path.getsize(path) >= min_bytes
    except OSError:
        return False


def merge(base, adapter, out, drive_copy=None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = {"": 0} if torch.cuda.is_available() else None
    print("merging", adapter, "into", base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16, device_map=dev)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    shutil.rmtree(out, ignore_errors=True)
    model.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(adapter).save_pretrained(out)
    if not model_dir_ok(out):
        sys.exit("merged model failed the file check")
    print("merged model saved to", out)
    if drive_copy:
        _copy(out, drive_copy)
        print("Drive copy", "verified" if model_dir_ok(drive_copy) else "FAILED the check", "->", drive_copy)


def setup_llama_cpp():
    quant = os.path.join(LLAMA_CPP, "build", "bin", "llama-quantize")
    if not os.path.isdir(LLAMA_CPP):
        run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", LLAMA_CPP])
    # only llama.cpp's own gguf package: its requirements file pins old torch/transformers
    run([sys.executable, "-m", "pip", "install", "-q", os.path.join(LLAMA_CPP, "gguf-py"), "sentencepiece"])
    if not os.path.exists(quant):
        run(["cmake", "-B", "build", "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF",
             "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_SERVER=OFF"], cwd=LLAMA_CPP, stdout=subprocess.DEVNULL)
        run(["cmake", "--build", "build", "--target", "llama-quantize", "-j", str(os.cpu_count() or 2)], cwd=LLAMA_CPP)
    return quant


def gguf(merged, out_dir, name, quant_type="Q4_K_M", system_prompt="", title="Indian judgments assistant"):
    quant = setup_llama_cpp()
    os.makedirs(out_dir, exist_ok=True)
    scratch = os.environ.get("SCRATCH") or ("/content" if os.path.isdir("/content") else None)
    tmp = os.path.join(scratch, "gguf_tmp") if scratch else os.path.join(out_dir, "tmp")
    os.makedirs(tmp, exist_ok=True)
    f16 = os.path.join(tmp, f"{name}-F16.gguf")
    final_name = f"{name}-{quant_type}.gguf"
    local_q = os.path.join(tmp, final_name)
    if not gguf_ok(f16):
        run([sys.executable, os.path.join(LLAMA_CPP, "convert_hf_to_gguf.py"), merged, "--outfile", f16, "--outtype", "f16"])
    run([quant, f16, local_q, quant_type])
    if not gguf_ok(local_q):
        sys.exit("quantized GGUF failed the check")
    dst = os.path.join(out_dir, final_name)
    print("copying", final_name, f"({os.path.getsize(local_q)/2**30:.2f} GB) to", out_dir)
    shutil.copyfile(local_q, dst + ".partial")  # sequential write: safe on the Drive mount
    if os.path.getsize(dst + ".partial") != os.path.getsize(local_q):
        sys.exit("copy to Drive is incomplete, run again")
    os.replace(dst + ".partial", dst)
    with open(os.path.join(out_dir, "Modelfile"), "w") as f:
        f.write(MODELFILE_TEMPLATE.format(name=name, gguf=final_name, system=system_prompt, title=title))
    os.remove(f16)
    os.remove(local_q)
    print("Ollama files ready in", out_dir)
    return dst


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--base", required=True); m.add_argument("--adapter", required=True)
    m.add_argument("--out", required=True); m.add_argument("--drive-copy")
    g = sub.add_parser("gguf")
    g.add_argument("--merged", required=True); g.add_argument("--out-dir", required=True)
    g.add_argument("--name", default="indian-hc-legal"); g.add_argument("--quant", default="Q4_K_M")
    g.add_argument("--source", choices=["hc", "sc"], default="hc")
    a = ap.parse_args()
    if a.cmd == "merge":
        merge(a.base, a.adapter, a.out, a.drive_copy)
    else:
        if a.source == "sc":
            from build_dataset_sc import SYSTEM
            title = "Supreme Court of India judgments assistant"
        else:
            from build_dataset import SYSTEM
            title = "Indian High Court judgments assistant"
        gguf(a.merged, a.out_dir, a.name, a.quant, SYSTEM, title)


if __name__ == "__main__":
    main()
