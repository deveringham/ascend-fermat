"""Freeze the GSM8K proxy / held-out selections (spec §11.3). Run once; output is vendored.

    python scripts/vendor_gsm8k.py path/to/test.jsonl path/to/LICENSE

Source: github.com/openai/grade-school-math, grade_school_math/data/test.jsonl (MIT).
Selection: random.Random(0).sample over test indices; first 200 -> proxy, next 800 -> held-out.
"""

import hashlib
import json
import random
import re
import shutil
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "gsm8k"

REFPROMPTS = [
    "What is the capital of France? Answer in one sentence.",
    "Write a haiku about autumn leaves.",
    "Explain what a hash table is in two sentences.",
    "Translate 'Good morning, how are you?' into German.",
    "List three primary colours.",
    "Write a Python function that returns the square of a number.",
    "What is 17 multiplied by 23?",
    "Give a one-line summary of the plot of Romeo and Juliet.",
    "Name four planets of the solar system.",
    "What does the acronym CPU stand for?",
    "Continue the sequence: 2, 4, 8, 16,",
    "Describe the colour blue to someone who cannot see.",
    "Write a short polite email declining a meeting invitation.",
    "Why is the sky blue? Keep it brief.",
    "Convert 100 degrees Fahrenheit to Celsius.",
    "Suggest a name for a small coffee shop by the sea.",
]


def answer_number(answer: str) -> str:
    final = answer.split("####")[-1].strip().replace(",", "")
    if not re.fullmatch(r"-?\d+(\.\d+)?", final):
        raise ValueError(f"unexpected final answer {final!r}")
    return final


def main() -> None:
    src, lic = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    idx = random.Random(0).sample(range(len(rows)), 1000)
    OUT.mkdir(parents=True, exist_ok=True)

    def write(name: str, ids: list[int]) -> None:
        with open(OUT / name, "w", encoding="utf-8") as f:
            for i in ids:
                rec = {"id": f"gsm8k-test-{i:04d}", "question": rows[i]["question"],
                       "answer": answer_number(rows[i]["answer"])}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    write("proxy.jsonl", idx[:200])
    write("heldout.jsonl", idx[200:1000])
    with open(OUT / "refprompts.jsonl", "w", encoding="utf-8") as f:
        for i, p in enumerate(REFPROMPTS):
            f.write(json.dumps({"id": f"ref-{i:02d}", "prompt": p}) + "\n")
    shutil.copy(lic, OUT / "LICENSE.gsm8k")

    src_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    lines = [
        "# GSM8K test split, github.com/openai/grade-school-math (MIT, see LICENSE.gsm8k)",
        f"# source test.jsonl sha256 {src_sha}",
        "# selection: random.Random(0).sample(range(1319), 1000): [:200] proxy, [200:] heldout",
        "# format: sha256  file   (checked by `fermat doctor` and tests)",
    ]
    for name in ["proxy.jsonl", "heldout.jsonl", "refprompts.jsonl"]:
        lines.append(f"{hashlib.sha256((OUT / name).read_bytes()).hexdigest()}  {name}")
    (OUT / "MANIFEST").write_text("\n".join(lines) + "\n")
    print((OUT / "MANIFEST").read_text())


if __name__ == "__main__":
    main()
