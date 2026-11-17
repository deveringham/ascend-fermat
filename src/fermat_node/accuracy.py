"""Accuracy client: task scoring, logprob probes, degeneracy check (spec §11.3). Stdlib only.

Tasks:
  * hellaswag (default): multiple choice scored by log-likelihood. Each choice is sent as
    context + " " + choice to /v1/completions with echo, max_tokens 0 and logprobs; its score
    is the summed logprob of the tokens after the context divided by the choice's length in
    characters (acc_norm). Works for base and chat models alike.
  * gsm8k: chat completions at temperature 0. Base models without a chat template make the chat
    endpoint return HTTP 400; the client then switches to plain completions with a two-shot
    prompt for the whole run and records which API was used.

Logprob probes (compared with the stock server's by the coordinator):
  * prefill: the logprob of every token of each passage (echo, max_tokens 0).
  * decode: a greedy continuation of each passage's prefix with the chosen tokens' logprobs,
    sent at the accuracy concurrency so that decode runs batched (and through the graphs).
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

INSTRUCTION = ("Solve the problem step by step. End your answer with a final line of the form "
               "'#### <number>'.")
_NUM = r"-?\d[\d,]*(?:\.\d+)?"

# Completions mode (base models without a chat template): a fixed two-shot prompt in
# Question/Answer form and a stop sequence, so the model does not continue with invented
# questions whose numbers would be scored (seen on OLMoE-1B-7B-0924, 2026-11-16).
FEWSHOT = (
    "Question: A baker makes 24 rolls in the morning and 18 in the afternoon. He sells 30. "
    "How many rolls are left?\n"
    "Answer: He makes 24 + 18 = 42 rolls. After selling 30, 42 - 30 = 12 are left.\n#### 12\n\n"
    "Question: Tickets cost $7 each. Maria buys 5 tickets and pays with a $50 bill. How much change "
    "does she get?\n"
    "Answer: 5 tickets cost 5 * 7 = 35 dollars. Her change is 50 - 35 = 15 dollars.\n#### 15\n\n"
)
STOP = ["\nQuestion:", "\n\n\n"]


def load_jsonl(path: str, n: int | None = None) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if n is not None and len(rows) >= n:
                    break
    return rows


def extract_answer(text: str) -> float | None:
    """Last number after '####'; fallback: last number in the text."""
    text = text.replace("$", "")
    if "####" in text:
        nums = re.findall(_NUM, text.rsplit("####", 1)[1])
        if nums:
            return _num(nums[0])
    nums = re.findall(_NUM, text)
    return _num(nums[-1]) if nums else None


def _num(s: str) -> float | None:
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def is_correct(text: str, reference: str) -> bool:
    got = extract_answer(text)
    return got is not None and abs(got - float(reference)) < 1e-6


class Client:
    def __init__(self, base_url: str, model: str, timeout_s: float = 600):
        self.base_url, self.model, self.timeout_s = base_url, model, timeout_s
        self.api = "chat"

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(self.base_url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return json.loads(r.read())

    def complete(self, prompt: str, max_tokens: int, logprobs: bool = False) -> tuple[str, list[str] | None]:
        """Return (text, tokens or None)."""
        if self.api == "chat":
            body = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0, "max_tokens": max_tokens}
            if logprobs:
                body["logprobs"] = True
            try:
                d = self._post("/v1/chat/completions", body)
                ch = d["choices"][0]
                toks = None
                lp = ch.get("logprobs") or {}
                if lp.get("content"):
                    toks = [t.get("token", "") for t in lp["content"]]
                return ch["message"].get("content") or "", toks
            except urllib.error.HTTPError as e:
                if e.code != 400:
                    raise
                self.api = "completions"  # no chat template: switch for the rest of the run
        if prompt.endswith(INSTRUCTION):  # a GSM8K question
            text = FEWSHOT + "Question: " + prompt[: -len(INSTRUCTION)].strip() + "\nAnswer:"
        else:
            text = f"Question: {prompt}\nAnswer:"
        body = {"model": self.model, "prompt": text, "temperature": 0, "max_tokens": max_tokens,
                "stop": STOP}
        if logprobs:
            body["logprobs"] = 1
        d = self._post("/v1/completions", body)
        ch = d["choices"][0]
        toks = (ch.get("logprobs") or {}).get("tokens")
        return ch.get("text") or "", toks


    def score(self, prompt: str) -> tuple[list[str], list[float | None], list[int]]:
        """Prompt-only scoring: (tokens, logprob of each token, its character offset). The
        first token has no logprob (None)."""
        body = {"model": self.model, "prompt": prompt, "echo": True, "max_tokens": 0, "logprobs": 1,
                "temperature": 0}
        lp = self._post("/v1/completions", body)["choices"][0]["logprobs"]
        return lp["tokens"], lp["token_logprobs"], lp["text_offset"]

    def generate(self, prompt: str, max_tokens: int) -> tuple[list[str], list[float]]:
        """Greedy continuation without stop sequences: (tokens, logprob of each chosen token)."""
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens, "logprobs": 1,
                "temperature": 0, "ignore_eos": True}
        lp = self._post("/v1/completions", body)["choices"][0]["logprobs"]
        return lp["tokens"], [float(x) for x in lp["token_logprobs"]]


def run_questions(client: Client, rows: list[dict], *, name: str, concurrency: int, max_tokens: int,
                  completions_path: str | None = None) -> dict:
    """Score a question set; return a SetOutcome dict."""
    t0 = time.monotonic()
    if rows:  # settle the API choice on one request before fanning out
        first = _ask(client, rows[0], max_tokens)
    results = [first] if rows else []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        results += list(ex.map(lambda r: _ask(client, r, max_tokens), rows[1:]))
    correct = [1 if (txt is not None and is_correct(txt, r["answer"])) else 0 for r, txt in zip(rows, results)]
    if completions_path:
        with open(completions_path, "w", encoding="utf-8") as f:
            for r, txt, c in zip(rows, results, correct):
                f.write(json.dumps({"id": r["id"], "correct": c, "text": txt}) + "\n")
    return {"name": name, "n": len(rows), "ids": [r["id"] for r in rows], "correct": correct,
            "accuracy": 100.0 * sum(correct) / max(1, len(rows)),
            "request_errors": sum(1 for t in results if t is None),
            "duration_s": time.monotonic() - t0}


def _ask(client: Client, row: dict, max_tokens: int) -> str | None:
    try:
        return client.complete(f"{row['question']}\n{INSTRUCTION}", max_tokens)[0]
    except (urllib.error.URLError, OSError, ValueError, KeyError):
        return None


def degeneracy(client: Client, prompts: list[dict], max_tokens: int = 64) -> tuple[list[str], bool, str | None]:
    """16 reference prompts at temperature 0. Degenerate if any completion is empty,
    or if more than half consist of one repeated token."""
    outputs: list[str] = []
    repeated = 0
    for p in prompts:
        try:
            text, toks = client.complete(p["prompt"], max_tokens, logprobs=True)
        except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
            return outputs, True, f"reference prompt request failed: {e}"
        outputs.append(text)
        if not text.strip():
            return outputs, True, f"empty completion for {p['id']}"
        units = [t for t in toks if t.strip()] if toks else text.split()
        if len(units) >= 4 and len(set(units)) == 1:
            repeated += 1
    if repeated > len(prompts) / 2:
        return outputs, True, f"{repeated}/{len(prompts)} completions are one repeated token"
    return outputs, False, None


# ------------------------------------------------------------------ multiple choice (hellaswag)

def choice_loglik(client: Client, context: str, choice: str) -> float:
    """Summed logprob of the choice's tokens after the context (tokens starting at or after the
    context's end; the separating space belongs to the choice's first token)."""
    toks, lps, offs = client.score(context + " " + choice)
    vals = [lp for lp, off in zip(lps, offs) if off >= len(context) and lp is not None]
    if not vals:
        raise ValueError("no choice tokens in the scored prompt")
    return float(sum(vals))


def run_choices(client: Client, rows: list[dict], *, name: str, concurrency: int,
                completions_path: str | None = None) -> dict:
    """Score a multiple-choice set (acc_norm); return a SetOutcome dict."""
    t0 = time.monotonic()
    jobs = [(r, k) for r in rows for k in range(len(r["choices"]))]

    def one(job):
        r, k = job
        try:
            return choice_loglik(client, r["context"], r["choices"][k])
        except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError):
            return None

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        scores = list(ex.map(one, jobs))
    correct, errors, picks, i = [], 0, [], 0
    for r in rows:
        mine = scores[i:i + len(r["choices"])]
        i += len(r["choices"])
        if any(x is None for x in mine):
            errors += 1
            correct.append(0)
            picks.append(None)
            continue
        norm = [x / max(1, len(c)) for x, c in zip(mine, r["choices"])]
        pick = max(range(len(norm)), key=lambda k: norm[k])
        picks.append(pick)
        correct.append(1 if pick == int(r["label"]) else 0)
    if completions_path:
        with open(completions_path, "w", encoding="utf-8") as f:
            for r, c, p in zip(rows, correct, picks):
                f.write(json.dumps({"id": r["id"], "correct": c, "pick": p, "label": r["label"]}) + "\n")
    return {"name": name, "n": len(rows), "ids": [r["id"] for r in rows], "correct": correct,
            "accuracy": 100.0 * sum(correct) / max(1, len(rows)), "request_errors": errors,
            "duration_s": time.monotonic() - t0}


# ------------------------------------------------------------------ logprob probes

def _r(x: float) -> float:
    return round(float(x), 5)


def run_logprobs(client: Client, passages: list[dict], *, concurrency: int, decode_tokens: int) -> dict:
    """Prefill and decode logprobs of the passages; return a LogprobOutcome dict."""
    t0 = time.monotonic()

    def retried(fn):  # a failed probe request fails the gate: give a transient error one retry
        for attempt in (0, 1):
            try:
                return fn()
            except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError):
                if attempt:
                    return None
                time.sleep(1.0)
        return None

    def prefill(p):
        def go():
            toks, lps, _ = client.score(p["text"])
            return {"id": p["id"], "tokens": len(toks), "logprobs": [_r(x) for x in lps[1:] if x is not None]}
        return retried(go)

    def decode(p):
        def go():
            toks, lps = client.generate(p["prefix"], decode_tokens)
            return {"id": p["id"], "tokens": toks, "logprobs": [_r(x) for x in lps]}
        return retried(go)

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        pre = list(ex.map(prefill, passages))
        dec = list(ex.map(decode, passages))
    errors = sum(1 for x in pre + dec if x is None)
    return {"prefill": [x for x in pre if x is not None], "decode": [x for x in dec if x is not None],
            "request_errors": errors, "duration_s": time.monotonic() - t0}
