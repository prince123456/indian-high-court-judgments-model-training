"""
Stage 2 - Build training data from the cleaned judgments produced by prepare_data.py.

Outputs (JSONL, ready for TRL):
  cpt_{train,val}.jsonl   {"text": ...}  domain-adaptive continued pre-training corpus
  sft_{train,val,test}.jsonl  {"prompt": [...], "completion": [...], "task": ...}
     task "extract": judgment text  -> JSON (case no., parties, court, judges, date, outcome)
     task "outcome": judgment text  -> one normalized disposal label
  stats.json              counts, label distribution, what was filtered and why

Quality rules applied (each is counted in stats.json):
  * exact de-duplication on normalized text and on (cnr, decision_date, text prefix)
  * case-level split by CNR: every order of a case is in exactly one split (no leakage)
  * raw eCourts disposal strings (hundreds of spellings) normalized to 12 labels
  * outcome examples only where the judgment's own final part supports the label, so
    interim orders ("list on 12.03") are not labelled with the final case disposal
  * extraction fields are grounded: a field is kept only if it can be found in the text
    (metadata of a tagged/connected matter is dropped instead of taught as a hallucination)
  * class balancing for the outcome task (cap per class)
  * long judgments: head + tail are kept (parties/coram are at the top, the operative
    order at the bottom), so the important parts fit the context window
"""
import argparse, glob, hashlib, json, os, random, re
from collections import Counter

import pandas as pd

SYSTEM = ("You are a legal assistant specialised in Indian High Court judgments. "
          "Answer precisely and only from the given judgment text.")

LABELS = ["ALLOWED", "PARTLY_ALLOWED", "DISMISSED", "DISMISSED_FOR_DEFAULT", "WITHDRAWN",
          "DISPOSED_OF", "BAIL_GRANTED", "BAIL_REJECTED", "REMANDED", "COMPROMISED",
          "INFRUCTUOUS_OR_CLOSED", "TRANSFERRED"]
LABEL_HELP = {
    "ALLOWED": "petition/appeal/application allowed or granted, rule made absolute, order quashed",
    "PARTLY_ALLOWED": "allowed in part",
    "DISMISSED": "dismissed or rejected on merits",
    "DISMISSED_FOR_DEFAULT": "dismissed for non-prosecution or default",
    "WITHDRAWN": "withdrawn / dismissed as withdrawn / not pressed",
    "DISPOSED_OF": "disposed of (with or without directions) without a clear allowed/dismissed",
    "BAIL_GRANTED": "bail granted", "BAIL_REJECTED": "bail rejected",
    "REMANDED": "matter remanded/remitted to the lower authority",
    "COMPROMISED": "settled by compromise / consent terms / Lok Adalat",
    "INFRUCTUOUS_OR_CLOSED": "infructuous, abated or closed",
    "TRANSFERRED": "transferred to another court",
}


def normalize_disposal(raw):
    s = (raw or "").lower().strip()
    if not s:
        return None
    if "bail" in s:
        if re.search(r"reject|dismiss|refus|cancel", s):
            return "BAIL_REJECTED"
        if re.search(r"grant|allow|enlarg", s):
            return "BAIL_GRANTED"
    if "withdraw" in s or "not pressed" in s:
        return "WITHDRAWN"
    if re.search(r"non[- ]?prosecution|default", s):
        return "DISMISSED_FOR_DEFAULT"
    if re.search(r"part(ly|ially)", s):
        return "PARTLY_ALLOWED"
    if re.search(r"remand|remit", s):
        return "REMANDED"
    if re.search(r"compromi|consent|settle|lok adalat", s):
        return "COMPROMISED"
    if re.search(r"infructuous|abate|closed", s):
        return "INFRUCTUOUS_OR_CLOSED"
    if "transfer" in s:
        return "TRANSFERRED"
    if "delay" in s:  # "DELAY CONDONATED/REJECTED" etc. - ambiguous
        return None
    if re.search(r"allow|grant|absolute|accept|quash|succeed", s):
        return "ALLOWED"
    if re.search(r"dismiss|reject|discharg|declin|fail", s):
        return "DISMISSED"
    if "dispos" in s:
        return "DISPOSED_OF"
    return None


# words the operative part of the judgment itself must contain for its label to be trusted
LABEL_EVIDENCE = {
    "ALLOWED": r"allow|grant|absolute|quash|set aside|succeed",
    "PARTLY_ALLOWED": r"part(ly|ially)|to the extent|modif",
    "DISMISSED": r"dismiss|reject|devoid of merit|no merit",
    "DISMISSED_FOR_DEFAULT": r"default|non[- ]?prosecution|none appears|no one appears",
    "WITHDRAWN": r"withdr|not pressed",
    "DISPOSED_OF": r"dispos",
    "BAIL_GRANTED": r"bail|released|enlarged",
    "BAIL_REJECTED": r"bail.*(reject|dismiss)|(reject|dismiss).*bail",
    "REMANDED": r"remand|remit",
    "COMPROMISED": r"compromise|settle|consent|lok adalat",
    "INFRUCTUOUS_OR_CLOSED": r"infructuous|abate|closed",
    "TRANSFERRED": r"transfer",
}
LABEL_EVIDENCE = {k: re.compile(v, re.I | re.S) for k, v in LABEL_EVIDENCE.items()}
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]


def squash(t):
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())


def date_in_text(iso, text_low):
    y, m, d = iso.split("-")
    di, mi = int(d), int(m)
    pats = [rf"\b0?{di}\s*[./-]\s*0?{mi}\s*[./-]\s*({y}|{y[2:]})\b",
            rf"\b0?{di}(st|nd|rd|th)?\s*(day of\s*)?{MONTHS[mi-1][:3]}[a-z]*[ ,.]*{y}",
            rf"{MONTHS[mi-1][:3]}[a-z]*\s+0?{di}(st|nd|rd|th)?[ ,]+{y}"]
    return any(re.search(p, text_low) for p in pats)


def party_in_text(name, text_sq):
    # first 2 significant words of the party name must appear (handles "AND ORS", "THROUGH ...")
    words = [w for w in re.findall(r"[a-z]{3,}", (name or "").lower())
             if w not in {"the", "and", "ors", "anr", "others", "another", "state", "through", "smt", "shri"}]
    return bool(words) and all(w in text_sq for w in words[:2])


TITLE_RE = re.compile(r"^\s*(.*?)\s+of\s+(.*?)\s+(?:vs\.?|versus|v/s\.?)\s+(.*?)\s*$", re.I)
JUDGE_PREFIX = re.compile(r"^(hon'?ble|honourable|the)?\s*(mr\.?|mrs\.?|ms\.?|miss|shri|smt\.?|dr\.?)?\s*"
                          r"(acting\s+)?(chief\s+)?justice\s+", re.I)


def parse_judges(raw):
    out = []
    for j in re.split(r",|\band\b|&", raw or ""):
        j = JUDGE_PREFIX.sub("", j.strip()).strip(" .")
        if len(j) < 4 or re.fullmatch(r"(chief\s+)?justice|judge|j", j, re.I):
            continue
        out.append(re.sub(r"\s+", " ", j).title())
    return list(dict.fromkeys(out))


def clip(text, max_chars, tail_share=0.35):
    if len(text) <= max_chars:
        return text
    tail = int(max_chars * tail_share)
    head = max_chars - tail
    return text[:head].rstrip() + "\n[...]\n" + text[-tail:].lstrip()


def split_of(cnr, val_pct, test_pct):
    h = int(hashlib.md5((cnr or "").encode()).hexdigest(), 16) % 10000 / 100
    return "test" if h < test_pct else "val" if h < test_pct + val_pct else "train"


def msg(user, answer):
    return {"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "completion": [{"role": "assistant", "content": answer}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-input-chars", type=int, default=5000, help="judgment chars per example (~1.4k tokens); use ~9000 with --max-len 4096")
    ap.add_argument("--cpt-max-chars", type=int, default=30000, help="cap per doc in the CPT corpus")
    ap.add_argument("--outcome-cap-per-class", type=int, default=4000)
    ap.add_argument("--val-pct", type=float, default=1.5)
    ap.add_argument("--test-pct", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rnd = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    st = Counter()

    files = sorted(glob.glob(os.path.join(args.text_dir, "**", "*.parquet"), recursive=True))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    st["docs_in"] = len(df)

    # ---------------- de-duplication
    norm = df["text"].str.lower().str.replace(r"\W+", "", regex=True)
    df["h"] = norm.map(lambda t: hashlib.sha1(t.encode()).hexdigest())
    before = len(df)
    df = df.drop_duplicates("h")
    df = df.drop_duplicates(subset=["cnr", "decision_date"], keep="first") if df["cnr"].notna().any() else df
    st["dropped_duplicates"] = before - len(df)
    df["split"] = [split_of(c or d, args.val_pct, args.test_pct) for c, d in zip(df["cnr"], df["doc_id"])]
    df["label"] = df["disposal_nature"].map(normalize_disposal)
    st["docs_after_dedup"] = len(df)

    rows = {"train": [], "val": [], "test": []}
    cpt = {"train": [], "val": [], "test": []}
    outcome_pool = []

    for r in df.itertuples(index=False):
        text = r.text
        cpt[r.split].append({"text": text[: args.cpt_max_chars]})

        # ---------------- task 1: structured extraction (labels = official eCourts metadata)
        rec = {}
        low, sq = text.lower(), squash(text)
        m = TITLE_RE.match(r.title or "")
        if m:
            case_no = m.group(1).strip()
            nums = re.findall(r"\d+", case_no)
            # grounding: case number digits must appear in the text, else the metadata row
            # belongs to a different (tagged) matter -> never train the model to invent it
            if nums and all(n in sq for n in nums):
                rec["case_number"] = case_no
                pet = re.sub(r"\s+", " ", m.group(2)).strip()
                res = re.sub(r"\s+", " ", m.group(3)).strip(" .")
                if party_in_text(pet, sq):
                    rec["petitioner"] = pet
                if party_in_text(res, sq):
                    rec["respondent"] = res
            else:
                st["extract_case_no_not_in_text"] += 1
        if r.court:
            rec["court"] = r.court
        judges = [j for j in parse_judges(r.judge) if squash(j.split()[-1]) in sq]
        if judges:
            rec["judges"] = judges
        if r.decision_date and date_in_text(r.decision_date, low):
            rec["decision_date"] = r.decision_date
        if "case_number" in rec and len(rec) >= 4:
            user = ("Extract the case details from this judgment as JSON with keys "
                    "case_number, petitioner, respondent, court, judges, decision_date (YYYY-MM-DD).\n\n"
                    f"JUDGMENT:\n{clip(text, args.max_input_chars)}")
            ex = msg(user, json.dumps(rec, ensure_ascii=False))
            ex["task"] = "extract"
            rows[r.split].append(ex)
            st["extract_examples"] += 1
        else:
            st["extract_skipped_incomplete_metadata"] += 1

        # ---------------- task 2: outcome classification
        if not isinstance(r.label, str):
            st["outcome_skipped_no_label"] += 1
            continue
        if not LABEL_EVIDENCE[r.label].search(text[-2000:]):
            st["outcome_skipped_label_not_supported_by_text"] += 1
            continue
        outcome_pool.append((r.split, r.label, text))

    # balance classes (train only; val/test keep the natural distribution)
    by_cls = {}
    for sp, lab, text in outcome_pool:
        by_cls.setdefault((sp, lab), []).append(text)
    label_list = "\n".join(f"- {k}: {v}" for k, v in LABEL_HELP.items())
    # the generic DISPOSED_OF label dominates eCourts data; cap it at the size of the
    # largest informative class so the model does not learn to always answer it
    biggest_other = max([len(v) for (sp, lab), v in by_cls.items() if sp == "train" and lab != "DISPOSED_OF"] or [0])
    for (sp, lab), texts in by_cls.items():
        rnd.shuffle(texts)
        if sp == "train":
            cap = args.outcome_cap_per_class
            if lab == "DISPOSED_OF":
                cap = min(cap, max(biggest_other, 50))
            texts = texts[:cap]
        for text in texts:
            user = ("What is the final outcome (disposal) of this matter? Answer with exactly one label "
                    f"from this list:\n{label_list}\n\nJUDGMENT:\n{clip(text, args.max_input_chars, tail_share=0.6)}")
            ex = msg(user, lab)
            ex["task"] = "outcome"
            rows[sp].append(ex)
            st[f"outcome_{sp}_{lab}"] += 1

    for sp in rows:
        rnd.shuffle(rows[sp])
        with open(os.path.join(args.out, f"sft_{sp}.jsonl"), "w") as f:
            for ex in rows[sp]:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        st[f"sft_{sp}"] = len(rows[sp])
    for sp in ("train", "val"):
        rnd.shuffle(cpt[sp])
        with open(os.path.join(args.out, f"cpt_{sp}.jsonl"), "w") as f:
            for ex in cpt[sp]:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        st[f"cpt_{sp}_docs"] = len(cpt[sp])
    st["cpt_train_chars"] = sum(len(x["text"]) for x in cpt["train"])

    json.dump(dict(sorted(st.items())), open(os.path.join(args.out, "stats.json"), "w"), indent=1)
    print(json.dumps(dict(sorted(st.items())), indent=1))
    print(f"\n~{st['cpt_train_chars']/4/1e6:.1f}M tokens of CPT text (at ~4 chars/token)")


if __name__ == "__main__":
    main()
