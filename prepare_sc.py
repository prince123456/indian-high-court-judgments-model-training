"""
Stage 1 (Supreme Court) - stream EVERY English Supreme Court judgment (1950-today, ~43k) from the
AWS Open Data bucket `indian-supreme-court-judgments`, extract and clean the text, join the metadata.

  s3://indian-supreme-court-judgments/data/tar/year=YYYY/english/{english.tar, part-*.tar, english.index.json}
  s3://indian-supreme-court-judgments/metadata/parquet/year=YYYY/metadata.parquet
  PDF name = <metadata.path>_EN.pdf

Output: one parquet shard per year, OUT/year=YYYY.parquet, with the same columns build_dataset uses.
A finished year is skipped on the next run, so an interrupted run continues where it stopped.

  python prepare_sc.py --out /content/drive/MyDrive/sc_legal_llm/text --years 1950-2026
"""
import argparse, io, json, os, re, sys, tarfile, time
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import requests

from prepare_data import _get, extract, parse_years

BUCKET = "https://indian-supreme-court-judgments.s3.ap-south-1.amazonaws.com"
MARGIN_RE = re.compile(r"^\s*([A-Ha-h]{1,2}\s*){1,8}$")          # S.C.R. margin letters "A", "B c", "G ff"


def sc_clean(text):
    lines = [l for l in text.split("\n") if not MARGIN_RE.match(l)]
    return "\n".join(lines)


def sc_extract(args):
    name, text, info = extract(args)
    return name, (sc_clean(text) if text else None), info


def iso_date(d):
    if not d:
        return None
    t = pd.to_datetime(d, dayfirst=True, errors="coerce")
    return None if pd.isna(t) else t.strftime("%Y-%m-%d")


def load_metadata(year):
    r = _get(f"{BUCKET}/metadata/parquet/year={year}/metadata.parquet")
    if r is None:
        return {}
    md = pd.read_parquet(io.BytesIO(r.content))
    md = md.astype(object).where(md.notna(), None)
    return {rec["path"]: rec for rec in md.to_dict("records") if rec.get("path")}


def process_year(year, args, pool, stats):
    out_path = os.path.join(args.out, f"year={year}.parquet")
    if os.path.exists(out_path):
        return
    idx = _get(f"{BUCKET}/data/tar/year={year}/english/english.index.json")
    if idx is None:
        return
    parts = [p["name"] for p in idx.json().get("parts", [])] or ["english.tar"]
    meta = load_metadata(year)
    rows, pending, n_seen, t0 = [], deque(), 0, time.time()

    def drain(block_until):
        while pending and (len(pending) > block_until or pending[0].done()):
            name, text, info = pending.popleft().result()
            if text is None:
                stats[info] = stats.get(info, 0) + 1
                continue
            key = re.sub(r"_EN\.pdf$", "", name, flags=re.I)
            m = meta.get(key)
            if m is None:
                stats["no_metadata"] = stats.get("no_metadata", 0) + 1
                m = {}  # keep it: the text itself is the main value for the Supreme Court model
            rows.append({
                "doc_id": name, "year": int(year), "court": "Supreme Court of India",
                "title": m.get("title"), "petitioner": m.get("petitioner"), "respondent": m.get("respondent"),
                "judge": m.get("judge"), "author_judge": m.get("author_judge"),
                "citation": m.get("citation"), "neutral_citation": m.get("case_id"),
                "cnr": m.get("cnr"), "decision_date": iso_date(m.get("decision_date")),
                "disposal_nature": m.get("disposal_nature"), "description": m.get("description"),
                "n_pages": info, "n_chars": len(text), "text": text,
            })

    for part in parts:
        r = _get(f"{BUCKET}/data/tar/year={year}/english/{part}", stream=True)
        if r is None:
            continue
        try:
            with tarfile.open(fileobj=r.raw, mode="r|") as tf:
                for m in tf:
                    if not m.isfile() or not m.name.lower().endswith(".pdf"):
                        continue
                    if m.size > args.max_pdf_mb * 1024 * 1024:
                        stats["too_large"] = stats.get("too_large", 0) + 1
                        continue
                    data = tf.extractfile(m).read()
                    pending.append(pool.submit(sc_extract, (os.path.basename(m.name), data, args.min_chars, False)))
                    n_seen += 1
                    drain(block_until=args.workers * 8)
        except (tarfile.ReadError, requests.RequestException) as e:
            # a broken stream would leave the year incomplete: do not mark it as done, retry next run
            r.close()
            raise RuntimeError(f"stream error in {year}/{part}: {e}")
        finally:
            r.close()
    drain(block_until=0)

    os.makedirs(args.out, exist_ok=True)
    tmp = out_path + ".tmp"
    pd.DataFrame(rows).to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, out_path)
    stats["kept"] = stats.get("kept", 0) + len(rows)
    print(f"[{year}] read {n_seen}, kept {len(rows)} in {time.time()-t0:.0f}s | totals {stats}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--years", default="1950-2026")
    ap.add_argument("--min-chars", type=int, default=400)
    ap.add_argument("--max-pdf-mb", type=float, default=40)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    args = ap.parse_args()
    stats, failed = {}, []
    with ProcessPoolExecutor(args.workers) as pool:
        for year in parse_years(args.years):
            try:
                process_year(year, args, pool, stats)
            except Exception as e:
                failed.append(year)
                print(f"  ! failed {year}: {e!r} - will retry on the next run", file=sys.stderr)
    print("DONE", json.dumps(stats))
    if failed:
        sys.exit(f"years not finished: {failed} - run again to retry them")


if __name__ == "__main__":
    main()
