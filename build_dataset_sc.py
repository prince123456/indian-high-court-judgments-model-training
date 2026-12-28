"""
Stage 2 (Supreme Court) - training data that covers EVERY judgment.

Supreme Court PDFs are law reports (S.C.R.): a reporter's HEADNOTE (catchwords + what was held) on top,
then the judgment itself. Tasks:
  headnote: judgment body (without its headnote)  -> the headnote          (legal summarisation)
  extract:  judgment                               -> JSON: parties, case number, date, bench, citations
  outcome:  judgment                               -> one disposal label
  cpt:      the opening of every judgment (headnote + start), for phase 1

Coverage: every judgment is in the phase-1 text, and (train split) gives exactly ONE task example,
headnote where possible, so the whole Supreme Court corpus is seen once without tripling training time.
--all-tasks gives every available task per judgment instead (about 2.5x more training).
Val/test keep all tasks so each task is scored. Split by judgment, never mixed.
"""
import argparse, glob, json, os, random, re
from collections import Counter

import pandas as pd

from build_dataset import (LABEL_EVIDENCE, clip, date_in_text, normalize_disposal, parse_judges,
                           party_in_text, split_of, squash)

SYSTEM = ("You are a legal assistant specialised in judgments of the Supreme Court of India. "
          "Answer precisely and only from the given judgment text.")

LABELS = ["ALLOWED", "PARTLY_ALLOWED", "DISMISSED", "DISPOSED_OF", "WITHDRAWN", "REMANDED",
          "REFERRED_TO_LARGER_BENCH", "REFERENCE_ANSWERED"]
LABEL_HELP = {
    "ALLOWED": "appeal/petition allowed, order set aside or quashed",
    "PARTLY_ALLOWED": "allowed in part or modified",
    "DISMISSED": "appeal/petition dismissed or rejected",
    "DISPOSED_OF": "disposed of, or directions issued, without a clear allowed/dismissed",
    "WITHDRAWN": "withdrawn / dismissed as withdrawn",
    "REMANDED": "matter remitted back to the High Court or lower authority",
    "REFERRED_TO_LARGER_BENCH": "question referred to a larger bench",
    "REFERENCE_ANSWERED": "a reference (e.g. presidential or from a smaller bench) answered",
}
EVIDENCE = dict(LABEL_EVIDENCE)
EVIDENCE["REFERRED_TO_LARGER_BENCH"] = re.compile(r"larger bench|refer", re.I)
EVIDENCE["REFERENCE_ANSWERED"] = re.compile(r"answer|reference", re.I)


def normalize_sc(raw):
    s = (raw or "").lower()
    if "larger bench" in s:
        return "REFERRED_TO_LARGER_BENCH"
    if "reference answered" in s:
        return "REFERENCE_ANSWERED"
    if "direction" in s:
        return "DISPOSED_OF"
    lab = normalize_disposal(raw)
    return lab if lab in LABELS else None


# ----------------------------------------------------------------------------- headnote / body split
BODY_START = re.compile(
    r"(CIVIL|CRIMINAL)\s+APPELLATE\s+JURISDICTION|(EXTRA[- ]?ORDINARY\s+)?ORIGINAL\s+JURISDICTION|"
    r"ADVISORY\s+JURISDICTION|SPECIAL\s+(LEAVE\s+)?JURISDICTION|APPELLATE\s+JURISDICTION|"
    r"Case\s+Law\s+Cited|CASE\s+LAW\s+CITED|List\s+of\s+(Acts|Keywords)|Case\s+Arising\s+From|"
    r"Appearances\s+for\s+Parties|Judgment\s*/\s*Order\s+of\s+the\s+Supreme\s+Court|J\s?U\s?D\s?G\s?M\s?E\s?N\s?T\b")
DELIVERED = re.compile(r"(judgment|order|opinion)\s+of\s+the\s+court\s+was\s+(delivered|made|pronounced)\s+by", re.I)
# older reports (1950s-1970s): the judgment part starts with the appeal history or the first opinion
OLD_START = re.compile(
    r"\bAppeal\s+(?:by\s+special\s+leave\s+)?(?:against|from)\s+the\s+(?:judgment|order|decree)|"
    r"(?:Application|Petition)\s+under\s+Art(?:icle)?s?\.?\s*32|"
    r"(?i:(?:civil|criminal)\s+appellate)|"
    r"\n\s*[A-Z][A-Z.\s]{2,40}\s(?:C\.\s?)?J\.\s*[—–:-]")
BENCH = re.compile(r"[\[(]([^\[\]()]{4,260}?)\bJ{1,2}\s*\.?\s*J?\s*(?:[\])]|$)", re.M)
HEADNOTES_WORD = re.compile(r"\bHEADNOTES?\b")
CASE_NO = re.compile(r"\(((?:Civil|Criminal|Writ|Special|Transfer|Review|Contempt|Original|Election|Arbitration|"
                     r"Curative|Suo)[^()]{2,90}?Nos?\.?\s*[\d][\d\-/ ,&]*(?:and\s*[\d\-/ ,&]+)?\s*of\s*\d{4})\)", re.I)
SENT_END = re.compile(r"(?<=[.;])\s")


def split_headnote(text):
    """(headnote, body) or (None, None) when the layout is not recognised."""
    m = BODY_START.search(text, 300)
    d = DELIVERED.search(text, 300)
    o = OLD_START.search(text, 800)
    ends = [x.start() for x in (m, d, o) if x]
    if not ends:
        return None, None
    end = min(ends)
    start = 0
    h = HEADNOTES_WORD.search(text, 0, min(end, 3000))
    b = BENCH.search(text, 0, min(end, 2500))
    if h:
        start = h.end()
    elif b:
        start = b.end()
    head = re.sub(r"\s+", " ", text[start:end]).strip()
    body = text[end:].strip()
    if len(head) < 200 or len(body) < 1500:
        return None, None
    return head, body


def trim(s, n):
    """cut to about n chars at a sentence end"""
    if len(s) <= n:
        return s
    cut = s[:n]
    ends = [m.end() for m in SENT_END.finditer(cut)]
    return (cut[:ends[-1]] if ends and ends[-1] > n * 0.5 else cut).strip()


def bench_from_header(text):
    b = BENCH.search(text[:2500])
    if not b:
        return []
    inner = re.sub(r"\bC\.\s*J\.?(\s*I\.)?", ",", b.group(1))
    names = []
    for part in re.split(r",|\bAND\b|&", inner, flags=re.I):
        part = re.sub(r"[^A-Za-z. ]", "", part).strip(" .")
        if len(re.sub(r"[^A-Za-z]", "", part)) >= 4 and not re.fullmatch(r"J+", part):
            names.append(re.sub(r"\s+", " ", part).title())
    return list(dict.fromkeys(names))


def msg(user, answer, task):
    return {"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "completion": [{"role": "assistant", "content": answer}], "task": task}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-input-chars", type=int, default=4500)
    ap.add_argument("--headnote-chars", type=int, default=1500, help="headnote answer length (chars)")
    ap.add_argument("--cpt-max-chars", type=int, default=6000, help="opening of each judgment used in phase 1")
    ap.add_argument("--all-tasks", action="store_true", help="every task per judgment in train (~2.5x more)")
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
    df["h"] = df["text"].str.lower().str.replace(r"\W+", "", regex=True).str[:5000]
    df = df.drop_duplicates("h")
    st["docs_after_dedup"] = len(df)
    label_list = "\n".join(f"- {k}: {v}" for k, v in LABEL_HELP.items())

    rows = {"train": [], "val": [], "test": []}
    cpt = {"train": [], "val": [], "test": []}
    for r in df.itertuples(index=False):
        text = r.text
        sp = split_of(r.cnr or r.doc_id, args.val_pct, args.test_pct)
        cpt[sp].append({"text": text[: args.cpt_max_chars]})
        avail = {}

        # ---------------- headnote
        head, body = split_headnote(text)
        if head:
            user = ("Write the headnote of this Supreme Court judgment: the subject catchwords and what the "
                    f"Court held.\n\nJUDGMENT:\n{clip(body, args.max_input_chars)}")
            avail["headnote"] = msg(user, trim(head, args.headnote_chars), "headnote")
        else:
            st["headnote_layout_not_found"] += 1

        # ---------------- extraction, every field grounded in the text
        rec, low, sq = {}, text.lower(), squash(text)
        if party_in_text(r.petitioner, sq):
            rec["petitioner"] = re.sub(r"\s+", " ", r.petitioner).strip()
        if party_in_text(r.respondent, sq):
            rec["respondent"] = re.sub(r"\s+", " ", r.respondent).strip()
        cn = CASE_NO.search(text[:3000])
        if cn:
            rec["case_number"] = re.sub(r"\s+", " ", cn.group(1)).strip()
        if r.decision_date and date_in_text(r.decision_date, low[:4000]):
            rec["decision_date"] = r.decision_date
        bench = bench_from_header(text) or [j for j in parse_judges(r.judge) if squash(j.split()[-1]) in sq]
        if bench:
            rec["judges"] = bench
        if r.citation and squash(r.citation) in sq[:20000]:
            rec["citation"] = r.citation.strip()
        if r.neutral_citation and squash(r.neutral_citation) in sq[:20000]:
            rec["neutral_citation"] = r.neutral_citation.strip()
        if "petitioner" in rec and "respondent" in rec and len(rec) >= 4:
            user = ("Extract the case details from this Supreme Court judgment as JSON with keys petitioner, "
                    "respondent, case_number, decision_date (YYYY-MM-DD), judges, citation, neutral_citation "
                    f"(leave out keys that are not in the text).\n\nJUDGMENT:\n{clip(text, args.max_input_chars)}")
            avail["extract"] = msg(user, json.dumps(rec, ensure_ascii=False), "extract")
        else:
            st["extract_incomplete"] += 1

        # ---------------- outcome
        lab = normalize_sc(r.disposal_nature)
        if lab and EVIDENCE[lab].search(text[-2500:]):
            user = ("What is the final outcome of this Supreme Court matter? Answer with exactly one label "
                    f"from this list:\n{label_list}\n\nJUDGMENT:\n{clip(text, args.max_input_chars, tail_share=0.6)}")
            avail["outcome"] = msg(user, lab, "outcome")
        else:
            st["outcome_no_supported_label"] += 1

        if not avail:
            st["judgments_without_task"] += 1
            continue
        if sp == "train" and not args.all_tasks:
            weights = {"headnote": 0.5, "extract": 0.25, "outcome": 0.25}
            keys = list(avail)
            pick = rnd.choices(keys, [weights[k] for k in keys])[0]
            chosen = [avail[pick]]
        else:
            chosen = list(avail.values())
        for ex in chosen:
            rows[sp].append(ex)
            st[f"{sp}_{ex['task']}"] += 1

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
    print(f"\n~{st['cpt_train_chars']/4/1e6:.1f}M tokens of phase-1 text (at ~4 chars/token)")


if __name__ == "__main__":
    main()
