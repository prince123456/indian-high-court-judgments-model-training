"""
Stage 1 - Data preparation for the Indian High Court Judgments dataset (AWS Open Data).

Streams judgment PDFs straight from the public S3 bucket (no AWS account, no local copy
of the 1.4 TiB tar files), extracts and cleans the text, joins it with the structured
metadata, and writes one parquet shard per (year, court, bench) partition.

* Resumable: a partition whose shard already exists is skipped, so you can stop the
  Colab session at any time and re-run the same command later.
* Bandwidth-friendly: with --max-docs-per-bench it stops reading a tar as soon as it
  has enough documents.

Example:
    python prepare_data.py --out /content/drive/MyDrive/legal_llm/text \
        --years 2019-2025 --max-docs-per-bench 1500 --workers 4
"""
import argparse, io, json, os, re, sys, tarfile, time, unicodedata, xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from collections import deque

import pandas as pd
import requests

BUCKET = "https://indian-high-court-judgments.s3.ap-south-1.amazonaws.com"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
HTTP = requests.Session()
HTTP.headers["User-Agent"] = "legal-llm-dataprep/1.0"


# ----------------------------------------------------------------------------- S3 helpers
def _get(url, stream=False, tries=5):
    for i in range(tries):
        try:
            r = HTTP.get(url, stream=stream, timeout=120)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)
            print(f"  retry {i+1}: {e}", file=sys.stderr)


def list_prefixes(prefix):
    """Immediate sub-'directories' under a prefix."""
    out, token = [], None
    while True:
        url = f"{BUCKET}/?list-type=2&delimiter=/&prefix={prefix}"
        if token:
            url += "&continuation-token=" + requests.utils.quote(token)
        root = ET.fromstring(_get(url).content)
        out += [p.find(NS + "Prefix").text for p in root.iter(NS + "CommonPrefixes")]
        nxt = root.find(NS + "NextContinuationToken")
        if nxt is None:
            return out
        token = nxt.text


def parse_years(spec):
    years = set()
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            years.update(range(int(a), int(b) + 1))
        else:
            years.add(int(part))
    return sorted(years)


# ----------------------------------------------------------------------------- text cleaning
PAGE_RE = re.compile(r"^\s*(page\s*\d+\s*(of\s*\d+)?|-?\s*\d+\s*-?|\d+\s*/\s*\d+)\s*$", re.I)
SIGN_RE = re.compile(r"(digitally signed|signature not verified|signing date|^reason:|^location:|^\$?~\d*\.?$|^[*+%#]$)", re.I)


def clean_text(raw: str) -> str:
    t = unicodedata.normalize("NFKC", raw).replace("\u00ad", "").replace("\x0c", "\n")
    lines, seen_headers = [], {}
    for ln in t.split("\n"):
        ln = re.sub(r"[ \t\u00a0]+", " ", ln).strip()
        if not ln or PAGE_RE.match(ln) or SIGN_RE.search(ln):
            continue
        lines.append(ln)
        if len(ln) < 120:
            seen_headers[ln] = seen_headers.get(ln, 0) + 1
    # drop running headers/footers that repeat on many pages (e.g. neutral citation lines)
    rep = {h for h, c in seen_headers.items() if c >= 4 and len(h) > 8}
    keep, first = [], set()
    for ln in lines:
        if ln in rep:
            if ln in first:
                continue
            first.add(ln)
        keep.append(ln)
    # re-join hard-wrapped lines into paragraphs
    text = "\n".join(keep)
    text = re.sub(r"(?<![.:;?!\)])\n(?=[a-z(\[])", " ", text)
    text = re.sub(r"(?m)^(\(?\d{1,3}[.)]|\(?[ivx]{1,5}\)|\([a-z]\))\n", r"\1 ", text)  # "1.\nThe ..." -> "1. The ..."
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def english_ratio(t: str) -> float:
    letters = [c for c in t[:5000] if c.isalpha()]
    if not letters:
        return 0.0
    return sum(c.isascii() for c in letters) / len(letters)


def extract(args):
    """Runs in a worker process. Returns (name, text, n_pages) or (name, None, reason)."""
    name, data, min_chars, keep_non_english = args
    try:
        import pymupdf
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            n_pages = doc.page_count
            raw = "\n".join(p.get_text() for p in doc)
    except Exception as e:  # corrupt / placeholder files (HTML error pages saved as .pdf)
        return name, None, f"bad_pdf:{type(e).__name__}"
    raw = re.sub(r"([\ufb00-\ufb06]) (?=[a-z])", r"\1", raw)  # "Scientiﬁ c" -> "Scientiﬁc" (PDF ligature + stray space)
    text = clean_text(raw)
    if len(text) < min_chars:
        return name, None, "too_short_or_scanned"
    if not keep_non_english and english_ratio(text) < 0.8:
        return name, None, "non_english"
    return name, text, n_pages


# ----------------------------------------------------------------------------- metadata
FNAME_RE = re.compile(r"^([A-Z]{4}\d{12})_\d+_(\d{4}-\d{2}-\d{2})\.pdf$")


def load_metadata(year, court, bench):
    frames = []
    for f in ("metadata.parquet", "metadata-mobile.parquet"):
        r = _get(f"{BUCKET}/metadata/parquet/year={year}/court={court}/bench={bench}/{f}")
        if r is not None:
            frames.append(pd.read_parquet(io.BytesIO(r.content)))
    if not frames:
        return {}, {}
    md = pd.concat(frames, ignore_index=True)
    keep = ["court_code", "court", "title", "judge", "cnr", "date_of_registration", "decision_date",
            "disposal_nature", "description", "pdf_link", "case_type", "petitioner", "respondent",
            "judicial_section", "bench_name", "source"]
    md = md[[c for c in keep if c in md.columns]].copy()
    md["decision_date"] = pd.to_datetime(md["decision_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    md = md.astype(object).where(md.notna(), None)
    by_name, by_cnr_date = {}, {}
    for rec in md.to_dict("records"):
        if rec.get("pdf_link"):
            by_name[os.path.basename(rec["pdf_link"])] = rec
        if rec.get("cnr") and rec.get("decision_date"):
            by_cnr_date.setdefault((rec["cnr"], rec["decision_date"]), rec)
    return by_name, by_cnr_date


def match_meta(name, by_name, by_cnr_date):
    if name in by_name:
        return by_name[name]
    m = FNAME_RE.match(name)
    if m:
        return by_cnr_date.get((m.group(1), m.group(2)))
    return None


# ----------------------------------------------------------------------------- main loop
def process_partition(year, court, bench, args, pool, stats):
    out_path = os.path.join(args.out, f"year={year}", f"court={court}", f"bench={bench}.parquet")
    if os.path.exists(out_path):
        return
    idx = _get(f"{BUCKET}/data/tar/year={year}/court={court}/bench={bench}/data.index.json")
    if idx is None:
        return
    parts = [p["name"] for p in idx.json().get("parts", [])]
    by_name, by_cnr_date = load_metadata(year, court, bench)
    rows, pending, n_seen = [], deque(), 0
    t0 = time.time()

    def drain(block_until):
        while pending and (len(pending) > block_until or pending[0].done()):
            name, text, info = pending.popleft().result()
            if text is None:
                stats[info] = stats.get(info, 0) + 1
                continue
            meta = match_meta(name, by_name, by_cnr_date)
            if meta is None and not args.keep_unmatched:
                stats["no_metadata"] = stats.get("no_metadata", 0) + 1
                continue
            meta = meta or {}
            rows.append({
                "doc_id": name, "year": int(year), "court_dir": court, "bench": bench,
                "court": meta.get("court"), "title": meta.get("title"), "judge": meta.get("judge"),
                "cnr": meta.get("cnr") or (FNAME_RE.match(name).group(1) if FNAME_RE.match(name) else None),
                "decision_date": meta.get("decision_date"),
                "date_of_registration": meta.get("date_of_registration"),
                "disposal_nature": meta.get("disposal_nature"),
                "case_type": meta.get("case_type"), "petitioner": meta.get("petitioner"),
                "respondent": meta.get("respondent"), "source": meta.get("source"),
                "n_pages": info, "n_chars": len(text), "text": text,
            })

    for part in parts:
        if args.max_docs_per_bench and n_seen >= args.max_docs_per_bench:
            break
        r = _get(f"{BUCKET}/data/tar/year={year}/court={court}/bench={bench}/{part}", stream=True)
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
                    name = os.path.basename(m.name)
                    pending.append(pool.submit(extract, (name, data, args.min_chars, args.keep_non_english)))
                    n_seen += 1
                    drain(block_until=args.workers * 8)
                    if args.max_docs_per_bench and n_seen >= args.max_docs_per_bench:
                        break
        except (tarfile.ReadError, requests.RequestException) as e:
            print(f"  ! stream error in {part}: {e} (keeping what was read)", file=sys.stderr)
        finally:
            r.close()
    drain(block_until=0)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".tmp"
    pd.DataFrame(rows).to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, out_path)  # atomic: a crash never leaves a half-written shard marked as done
    stats["kept"] = stats.get("kept", 0) + len(rows)
    print(f"[{year} {court} {bench}] read {n_seen}, kept {len(rows)} in {time.time()-t0:.0f}s | totals {stats}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output dir (put it on Google Drive to survive restarts)")
    ap.add_argument("--years", default="2015-2025", help="e.g. 2020-2025 or 2018,2021,2024")
    ap.add_argument("--courts", default="", help="comma list of court dirs, e.g. 27_1,7_26 (default: all 25)")
    ap.add_argument("--max-docs-per-bench", type=int, default=1500, help="0 = everything (very large!)")
    ap.add_argument("--min-chars", type=int, default=400)
    ap.add_argument("--max-pdf-mb", type=float, default=15)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--keep-non-english", action="store_true")
    ap.add_argument("--keep-unmatched", action="store_true", help="keep PDFs without a metadata row")
    args = ap.parse_args()

    courts_filter = set(filter(None, args.courts.split(",")))
    stats = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for year in parse_years(args.years):
            for cp in list_prefixes(f"data/tar/year={year}/"):
                court = cp.rstrip("/").split("court=")[-1]
                if courts_filter and court not in courts_filter:
                    continue
                for bp in list_prefixes(cp):
                    bench = bp.rstrip("/").split("bench=")[-1]
                    try:
                        process_partition(year, court, bench, args, pool, stats)
                    except Exception as e:
                        print(f"  ! failed {year}/{court}/{bench}: {e!r} - will retry on next run", file=sys.stderr)
    print("DONE", json.dumps(stats))


if __name__ == "__main__":
    main()
