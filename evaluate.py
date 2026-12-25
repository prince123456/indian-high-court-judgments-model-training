"""
Stage 4 - Evaluate on the held-out test split (cases never seen in training).

  extraction: valid-JSON rate, exact match per field, F1 on the judge list
  outcome:    accuracy and macro-F1 over the normalized disposal labels

Run it once with --adapter none (the base model) and once with your adapter to see the gain.
  python evaluate.py --data-dir DATA --adapter OUT/sft/final --out OUT/eval_sft.json
"""
import argparse, json, re
from collections import Counter, defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from build_dataset import LABELS

DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"


def norm(x):
    return re.sub(r"[^a-z0-9]", "", str(x).lower())


def parse_json(s):
    s = re.sub(r"^```(json)?|```$", "", s.strip()).strip()
    m = re.search(r"\{.*\}", s, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def parse_label(s):
    s = s.upper()
    for lab in sorted(LABELS, key=len, reverse=True):  # longest first: PARTLY_ALLOWED before ALLOWED
        if lab in s.replace(" ", "_"):
            return lab
    return "UNPARSEABLE"


def macro_f1(gold, pred):
    labs = sorted(set(gold))
    f1s = []
    for l in labs:
        tp = sum(g == l and p == l for g, p in zip(gold, pred))
        fp = sum(g != l and p == l for g, p in zip(gold, pred))
        fn = sum(g == l and p != l for g, p in zip(gold, pred))
        pr = tp / (tp + fp) if tp + fp else 0
        rc = tp / (tp + fn) if tp + fn else 0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    return sum(f1s) / len(f1s) if f1s else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default="none")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-per-task", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.adapter if a.adapter != "none" else a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {}
    if torch.cuda.is_available():
        from transformers import BitsAndBytesConfig
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kw = {"dtype": dt, "device_map": {"": 0},
              "quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                        bnb_4bit_compute_dtype=dt)}
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    if a.adapter != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    rows = [json.loads(l) for l in open(f"{a.data_dir}/sft_{a.split}.jsonl")]
    by_task = defaultdict(list)
    for r in rows:
        if len(by_task[r["task"]]) < a.n_per_task:
            by_task[r["task"]].append(r)

    report, samples = {"adapter": a.adapter, "model": a.model}, []
    for task, exs in by_task.items():
        preds = []
        for i in range(0, len(exs), a.batch_size):
            batch = exs[i:i + a.batch_size]
            texts = [tok.apply_chat_template(e["prompt"], tokenize=False, add_generation_prompt=True) for e in batch]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=256 if task == "extract" else 12,
                                     do_sample=False, pad_token_id=tok.pad_token_id)
            preds += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            print(f"{task}: {len(preds)}/{len(exs)}", end="\r", flush=True)
        golds = [e["completion"][0]["content"] for e in exs]

        if task == "outcome":
            p = [parse_label(x) for x in preds]
            report["outcome"] = {"n": len(p), "accuracy": sum(x == y for x, y in zip(p, golds)) / len(p),
                                 "macro_f1": macro_f1(golds, p),
                                 "confusions": Counter(f"{g}->{x}" for g, x in zip(golds, p) if g != x).most_common(10)}
        else:
            field_ok, field_n, jf1, valid = Counter(), Counter(), [], 0
            for g, pr in zip(golds, preds):
                g, pj = json.loads(g), parse_json(pr)
                valid += pj is not None
                pj = pj or {}
                for k, v in g.items():
                    field_n[k] += 1
                    if k == "judges":
                        gs = {norm(x) for x in v}
                        ps = {norm(x) for x in (pj.get(k) or [])} if isinstance(pj.get(k), list) else set()
                        tp = len(gs & ps)
                        jf1.append(2 * tp / (len(gs) + len(ps)) if gs or ps else 1)
                    else:
                        field_ok[k] += norm(pj.get(k, "")) == norm(v)
            report["extract"] = {"n": len(golds), "valid_json": valid / len(golds),
                                 "field_exact_match": {k: field_ok[k] / field_n[k] for k in field_n if k != "judges"},
                                 "judges_f1": sum(jf1) / len(jf1) if jf1 else None}
        samples += [{"task": task, "gold": g, "pred": p} for g, p in list(zip(golds, preds))[:5]]
        print()

    report["samples"] = samples
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=1))
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
