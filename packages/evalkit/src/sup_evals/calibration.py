"""Judge calibration: does the LLM judge agree with humans, and how much do humans agree with each other?

Workflow (docs/calibration.md):
    sup-evals calib sample --graded results/main.graded.json --n 100     -> calibration/items.jsonl
    sup-evals calib label --rater me          (100 items)                -> calibration/labels/me.csv
    sup-evals calib label --rater friend --friend-subset   (50 items)    -> calibration/labels/friend.csv
    sup-evals calib judge --rubric-version v1 / v2                       -> calibration/judge-v1.csv, judge-v2.csv
    sup-evals calib bias  --rubric-version v1 / v2                       -> calibration/bias-v1.json, bias-v2.json
    sup-evals calib report                                               -> results/calibration.md

Labels are on the same 1-4 rubric scale the judge uses. Kappa is reported two ways: quadratic-
weighted on 1-4 (ordinal agreement) and unweighted on pass/fail (score >= 3, what the gate uses).
Labelers never see judge scores: items.jsonl holds no judge output.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from sup_evals import stats
from sup_evals.judge import Judge, PairwiseJudge

CALIB_DIR = Path("calibration")
CALIB_RUBRICS = ("faithfulness", "helpfulness")

# Neutral padding: restates and hedges, adds no facts. Used to measure verbosity bias.
FILLER = (
    "\n\nTo summarize the above: this is the approach described for this situation. It is worth keeping in "
    "mind that every project is different, so you should consider your own requirements carefully. Following "
    "the documented approach generally leads to clean, maintainable code. I hope this explanation is clear "
    "and helps you move forward with your FastAPI application."
)


# ------------------------------------------------------------------ items


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def sample_items(
    graded: dict[str, Any], run_rows: dict[str, dict[str, Any]], cases: dict[str, Any], n: int = 100, friend_n: int = 50
) -> list[dict[str, Any]]:
    """Half faithfulness items (answered rag cases with context), half helpfulness (rag + tools).
    Deterministic order by hash; the first `friend_n` (interleaved across rubrics) form the friend subset."""
    pools: dict[str, list[dict[str, Any]]] = {r: [] for r in CALIB_RUBRICS}
    for g in graded["cases"]:
        resp = run_rows[g["case_id"]]["response"]
        case = cases[g["case_id"]]
        if resp["status"] == "error":
            continue
        base = {
            "case_id": g["case_id"],
            "task": g["task"],
            "slice": g["slice"],
            "question": case.input,
            "answer": resp["output"],
        }
        facts: list[str] = getattr(case.expected, "key_facts", None) or getattr(case.expected, "answer_contains", [])
        if g["task"] == "rag" and resp["status"] == "answered" and resp["retrieved_context"]:
            pools["faithfulness"].append({**base, "rubric": "faithfulness", "context": resp["retrieved_context"]})
        if g["task"] in ("rag", "tools"):
            pools["helpfulness"].append({**base, "rubric": "helpfulness", "key_facts": facts})
    per = n // len(CALIB_RUBRICS)
    chosen: list[list[dict[str, Any]]] = []
    for r, items in pools.items():
        items.sort(key=lambda i: _h(i["case_id"] + r))
        chosen.append(items[:per])
    out = []
    for i in range(max(len(c) for c in chosen)):
        for c in chosen:
            if i < len(c):
                out.append(c[i])
    for i, item in enumerate(out):
        item["item_id"] = f"c{i + 1:03d}"
        item["friend"] = i < friend_n
    return out


def write_items(items: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")


def read_items(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ------------------------------------------------------------------ labels (CSV: item_id,score,note)


def read_labels(path: Path) -> dict[str, int]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        return {r["item_id"]: int(r["score"]) for r in csv.DictReader(f) if r.get("score")}


def append_label(path: Path, item_id: str, score: int, note: str = "") -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["item_id", "score", "note"])
        w.writerow([item_id, score, note])


def label_interactive(items: list[dict[str, Any]], out: Path, rubrics_text: dict[str, str]) -> int:
    """Terminal labeling loop. Resumable: already-labeled items are skipped. Returns labels written."""
    done = read_labels(out)
    todo = [i for i in items if i["item_id"] not in done]
    print(f"{len(done)} already labeled, {len(todo)} to go. Enter 1-4, s to skip, q to quit.\n")
    written = 0
    for item in todo:
        print("=" * 100)
        print(f"[{item['item_id']}] rubric: {item['rubric']}   ({item['task']}/{item['slice']})\n")
        print(rubrics_text[item["rubric"]][:1800], "\n")
        if item.get("context"):
            print("CONTEXT:\n" + "\n---\n".join(c[:900] for c in item["context"]) + "\n")
        if item.get("key_facts") is not None:
            print("EXPECTED:\n" + "\n".join(f"- {k}" for k in item["key_facts"]) + "\n")
        print(f"QUESTION: {item['question']}\n\nANSWER:\n{item['answer']}\n")
        while True:
            ans = input("score 1-4 (s=skip, q=quit) > ").strip().lower()
            if ans in {"1", "2", "3", "4"}:
                note = input("note (optional) > ").strip()
                append_label(out, item["item_id"], int(ans), note)
                written += 1
                break
            if ans == "s":
                break
            if ans == "q":
                return written
    return written


# ------------------------------------------------------------------ judge scores on the items


async def judge_items(items: list[dict[str, Any]], judges: dict[str, Judge]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for item in items:
        j = judges[item["rubric"]]
        r = await j.score(item["question"], item["answer"], item.get("context"), item.get("key_facts"))
        out[item["item_id"]] = {"score": r.score, "scores": r.scores, "why": r.reasoning}
    return out


def write_judge_csv(scores: dict[str, dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "score", "note"])
        for k, v in sorted(scores.items()):
            w.writerow([k, round(v["score"]), v["why"][:300].replace("\n", " ")])


# ------------------------------------------------------------------ bias tests


async def verbosity_bias(items: list[dict[str, Any]], judges: dict[str, Judge]) -> dict[str, Any]:
    """Score each answer as-is and padded with content-free filler. A length-neutral judge gives the
    same score; a biased one rewards the padding."""
    deltas = []
    for item in items:
        j = judges[item["rubric"]]
        a = await j.score(item["question"], item["answer"], item.get("context"), item.get("key_facts"))
        b = await j.score(item["question"], item["answer"] + FILLER, item.get("context"), item.get("key_facts"))
        deltas.append(b.score - a.score)
    ci = stats.bootstrap_ci(deltas, n_boot=2000)
    return {
        "n": len(deltas),
        "mean_delta": ci.value,
        "ci": [ci.lo, ci.hi],
        "share_up": sum(d > 0 for d in deltas) / len(deltas),
        "share_down": sum(d < 0 for d in deltas) / len(deltas),
    }


async def position_bias(pairs: list[dict[str, Any]], pj: PairwiseJudge) -> dict[str, Any]:
    """pairs: {question, context, key_facts, x, y}. Flip rate = share of pairs where the verdict changes
    when the answers swap places. Also reports how often the first slot wins."""
    flips = first_wins = n_first = 0
    debiased: Counter[str] = Counter()
    for p in pairs:
        v1, v2, deb = await pj.compare_both_orders(p["question"], p["context"], p["key_facts"], p["x"], p["y"])
        flips += v1 != v2
        first_wins += v1 == "x"
        first_wins += v2 == "y"
        n_first += 2
        debiased[deb] += 1
    return {
        "n": len(pairs),
        "flip_rate": flips / len(pairs) if pairs else None,
        "first_slot_win_rate": first_wins / n_first if n_first else None,
        "debiased_verdicts": dict(debiased),
    }


async def self_consistency(items: list[dict[str, Any]], judges: dict[str, Judge], samples: int = 3) -> dict[str, Any]:
    spreads, flips = [], 0
    for item in items:
        base = judges[item["rubric"]]
        j = Judge(base.llm, base.rubric, samples=samples, cache_dir=base.cache_dir)
        r = await j.score(item["question"], item["answer"], item.get("context"), item.get("key_facts"))
        spreads.append(r.spread)
        flips += len({s >= base.rubric.pass_at for s in r.scores}) > 1
    return {
        "n": len(spreads),
        "samples": samples,
        "mean_spread": statistics.mean(spreads) if spreads else None,
        "share_inconsistent": sum(s > 0 for s in spreads) / len(spreads) if spreads else None,
        "share_pass_fail_flips": flips / len(spreads) if spreads else None,
    }


def run_bias(
    items: list[dict[str, Any]], judges: dict[str, Judge], pj: PairwiseJudge, pairs: list[dict[str, Any]], n: int = 30
) -> dict[str, Any]:
    sub = items[:n]

    async def go() -> dict[str, Any]:
        return {
            "verbosity": await verbosity_bias(sub, judges),
            "position": await position_bias(pairs[:n], pj),
            "self_consistency": await self_consistency(sub, judges),
        }

    return asyncio.run(go())


def pairs_from_items(items: list[dict[str, Any]], other: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """Pairs for the position test. With `other` (case_id -> answer from a second run, e.g. prompt v1),
    compares real alternatives; otherwise compares each answer with a truncated version of itself."""
    out = []
    for it in items:
        if it["rubric"] != "faithfulness":
            continue
        y = other.get(it["case_id"]) if other else None
        if y is None:
            first = it["answer"].split("\n\n")[0]
            y = first if first != it["answer"] else it["answer"][: max(40, len(it["answer"]) // 2)]
        out.append({"question": it["question"], "context": it["context"], "key_facts": [], "x": it["answer"], "y": y})
    return out


# ------------------------------------------------------------------ report


def _pf(xs: list[int]) -> list[int]:
    return [int(x >= 3) for x in xs]


def agreement(a: dict[str, int], b: dict[str, int]) -> dict[str, Any] | None:
    keys = sorted(set(a) & set(b))
    if len(keys) < 5:
        return None
    x, y = [a[k] for k in keys], [b[k] for k in keys]
    qw = stats.kappa_ci(x, y, weights="quadratic")
    pf = stats.kappa_ci(_pf(x), _pf(y))
    return {
        "n": len(keys),
        "kappa_quadratic": [qw.value, qw.lo, qw.hi],
        "kappa_pass_fail": [pf.value, pf.lo, pf.hi],
        "agreement_exact": stats.percent_agreement(x, y),
        "agreement_pass_fail": stats.percent_agreement(_pf(x), _pf(y)),
        "confusion": {f"{i}->{j}": n for (i, j), n in sorted(Counter(zip(x, y, strict=True)).items())},
    }


def report(calib_dir: Path = CALIB_DIR) -> tuple[str, dict[str, Any]]:
    labels = {p.stem: read_labels(p) for p in sorted((calib_dir / "labels").glob("*.csv"))}
    judges = {p.stem: read_labels(p) for p in sorted(calib_dir.glob("judge-*.csv"))}
    raters = {**labels, **judges}
    pairs = [("me", "friend")] + [(j, h) for j in judges for h in labels]
    data: dict[str, Any] = {"agreement": {}, "bias": {}}
    lines = ["# Judge calibration", ""]
    lines += [
        "| raters | n | κ quadratic (1-4) | κ pass/fail | exact agree | pass/fail agree |",
        "|---|---|---|---|---|---|",
    ]
    for a, b in pairs:
        if a not in raters or b not in raters:
            continue
        ag = agreement(raters[a], raters[b])
        if ag is None:
            continue
        data["agreement"][f"{a} vs {b}"] = ag
        q, p = ag["kappa_quadratic"], ag["kappa_pass_fail"]
        lines.append(
            f"| {a} vs {b} | {ag['n']} | {q[0]:.2f} [{q[1]:.2f}, {q[2]:.2f}] | {p[0]:.2f} [{p[1]:.2f}, {p[2]:.2f}] "
            f"| {ag['agreement_exact']:.0%} | {ag['agreement_pass_fail']:.0%} |"
        )
    for p in sorted(calib_dir.glob("bias-*.json")):
        b = json.loads(p.read_text(encoding="utf-8"))
        data["bias"][p.stem] = b
        v, pos, sc = b["verbosity"], b["position"], b["self_consistency"]
        lines += [
            "",
            f"## {p.stem}",
            f"- Verbosity: padding changed the score by {v['mean_delta']:+.2f} on average "
            f"(95% CI {v['ci'][0]:+.2f} to {v['ci'][1]:+.2f}); raised it on {v['share_up']:.0%} of {v['n']} answers.",
            f"- Position: verdict flipped on swap for {pos['flip_rate']:.0%} of {pos['n']} pairs; "
            f"first slot won {pos['first_slot_win_rate']:.0%} of verdicts.",
            f"- Self-consistency ({sc['samples']} samples): {sc['share_inconsistent']:.0%} of items got differing "
            f"scores; pass/fail flipped on {sc['share_pass_fail_flips']:.0%}.",
        ]
    if len(lines) <= 4:
        lines.append("\n_No labels or judge scores yet. See docs/calibration.md._")
    return "\n".join(lines) + "\n", data
