"""Freeze the HellaSwag selections and the logprob passages (spec §11.3). Run once; output is vendored.

    uv run --with pyarrow python scripts/vendor_accuracy_data.py

Sources, the parquet export of each split on the Hugging Face hub:
  * HellaSwag validation split, dataset Rowan/hellaswag (MIT, github.com/rowanz/hellaswag).
    Preprocessed as in EleutherAI lm-evaluation-harness (context = activity label + ctx_a + ctx_b
    capitalised; bracketed tags removed). Selection: random.Random(0).sample over the 10042
    validation indices; first 200 -> proxy, next 800 -> held-out.
  * WikiText-2 raw test split, dataset Salesforce/wikitext config wikitext-2-raw-v1
    (CC BY-SA 3.0, Merity et al. 2016). Paragraphs of 600-1400 characters that are not headings;
    random.Random(0).sample of 64. Each gets a decode prefix: the text up to the last space
    before character 300.

Writes data/hellaswag/{proxy,heldout}.jsonl and data/passages/passages.jsonl, each directory with a
MANIFEST of sha256 sums (checked by tests) and a NOTICE naming the source and licence.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "data"
API = "https://huggingface.co/api/datasets"


def fetch_split(dataset: str, config: str, split: str) -> tuple[list[dict], str]:
    """All rows of one split, from its parquet file; also the file's sha256."""
    import pyarrow.parquet as pq  # vendoring only: uv run --with pyarrow python scripts/...

    url = f"{API}/{dataset}/parquet/{config}/{split}"
    with urllib.request.urlopen(url, timeout=60) as r:
        files = json.loads(r.read())
    if len(files) != 1:
        raise SystemExit(f"{dataset}/{split}: expected one parquet file, got {files}")
    with urllib.request.urlopen(files[0], timeout=300) as r:
        data = r.read()
    rows = pq.read_table(io.BytesIO(data)).to_pylist()
    return rows, hashlib.sha256(data).hexdigest()


def hs_preprocess(text: str) -> str:
    """lm-evaluation-harness hellaswag preprocessing."""
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ").strip()  # lm-eval leaves a leading space where a tag was removed


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def manifest(d: Path, header: list[str], files: list[str]) -> None:
    lines = [f"# {h}" for h in header] + ["# format: sha256  file   (checked by tests)"]
    for name in files:
        lines.append(f"{hashlib.sha256((d / name).read_bytes()).hexdigest()}  {name}")
    (d / "MANIFEST").write_text("\n".join(lines) + "\n", encoding="utf-8")


def hellaswag() -> None:
    rows, sha = fetch_split("Rowan/hellaswag", "default", "validation")
    idx = random.Random(0).sample(range(len(rows)), 1000)
    d = ROOT / "hellaswag"
    d.mkdir(parents=True, exist_ok=True)

    def rec(i: int) -> dict:
        r = rows[i]
        ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize()
        return {"id": f"hellaswag-val-{i:05d}", "context": hs_preprocess(r["activity_label"] + ": " + ctx),
                "choices": [hs_preprocess(e) for e in r["endings"]], "label": int(r["label"])}

    write_jsonl(d / "proxy.jsonl", [rec(i) for i in idx[:200]])
    write_jsonl(d / "heldout.jsonl", [rec(i) for i in idx[200:]])
    (d / "NOTICE").write_text(
        "HellaSwag (Zellers et al., 2019), validation split, github.com/rowanz/hellaswag, MIT licence.\n"
        "Fetched from the Hugging Face dataset Rowan/hellaswag (parquet export) by scripts/vendor_accuracy_data.py;\n"
        "contexts and endings preprocessed as in EleutherAI lm-evaluation-harness.\n", encoding="utf-8")
    manifest(d, [f"HellaSwag validation ({len(rows)} rows), Rowan/hellaswag parquet export (MIT)",
                 f"source parquet sha256 {sha}",
                 "selection: random.Random(0).sample(range(10042), 1000): [:200] proxy, [200:] heldout"],
             ["proxy.jsonl", "heldout.jsonl"])


def passages() -> None:
    rows, sha = fetch_split("Salesforce/wikitext", "wikitext-2-raw-v1", "test")
    cands = [(i, r["text"].strip()) for i, r in enumerate(rows)
             if 600 <= len(r["text"].strip()) <= 1400 and not r["text"].strip().startswith("=")]
    pick = sorted(random.Random(0).sample(range(len(cands)), 64))
    d = ROOT / "passages"
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for k in pick:
        i, text = cands[k]
        cut = text.rfind(" ", 0, 300)
        out.append({"id": f"wikitext2-test-{i:04d}", "text": text, "prefix": text[:cut]})
    write_jsonl(d / "passages.jsonl", out)
    (d / "NOTICE").write_text(
        "WikiText-2 (Merity et al., 2016), raw test split, CC BY-SA 3.0\n"
        "(creativecommons.org/licenses/by-sa/3.0/). Text from Wikipedia articles; see the WikiText\n"
        "release for attribution. Fetched from the Hugging Face dataset Salesforce/wikitext\n"
        "(config wikitext-2-raw-v1) by scripts/vendor_accuracy_data.py; paragraphs used unmodified.\n",
        encoding="utf-8")
    manifest(d, [f"WikiText-2 raw test ({len(rows)} lines), Salesforce/wikitext parquet export (CC BY-SA 3.0)",
                 f"source parquet sha256 {sha}",
                 f"selection: paragraphs of 600-1400 chars, not headings ({len(cands)}); "
                 "sorted(random.Random(0).sample(range(n), 64)); prefix = text up to the last space before char 300"],
             ["passages.jsonl"])


if __name__ == "__main__":
    hellaswag()
    passages()
