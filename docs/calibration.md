# Judge calibration protocol

An LLM judge is only useful if it agrees with careful humans about as well as careful humans agree
with each other. This protocol measures that agreement, tests three known biases, fixes them, and
measures again.

## 1. Items

```powershell
uv run sup-evals calib sample --graded results/local/qwen3-v2.graded.json --n 100 --friend-n 50
```

This writes 100 items to `calibration/items.jsonl`: 50 faithfulness items (answered RAG cases, with
their retrieved context) and 50 helpfulness items (RAG and tools, with the expected facts). The order
is deterministic and interleaves the two rubrics. The first 50 items form the second rater's subset.
Items never contain judge output.

## 2. Human labels

Two raters label independently, following [labeling-guide.md](labeling-guide.md):

- **Rater A (you)** labels all 100 items: `calibration/labels/me.csv`
- **Rater B (a friend)** labels the 50-item subset: `calibration/labels/friend.csv`

## 3. Judge scores, before and after

```powershell
uv run sup-evals calib judge --rubric-version v1     # naive rubrics: "rate 1-4"
uv run sup-evals calib judge --rubric-version v2     # procedure + anchors + length rule
```

## 4. Bias tests

```powershell
uv run sup-evals calib bias --rubric-version v1 --other-run results/local/qwen3-v1.run.jsonl
uv run sup-evals calib bias --rubric-version v2 --other-run results/local/qwen3-v1.run.jsonl
```

| Bias | Test | Fix in v2 |
|---|---|---|
| **Verbosity** | Score each answer as-is and again with a content-free filler paragraph appended. Report the mean score change (CI) and the share of answers whose score rose. An unbiased judge shows ≈ 0. | The rubric says length is irrelevant and padding never raises a score. The judge must list claims *before* scoring (the structured output puts `claims` before `score`). An anchor example shows an extra sentence that is harmless but unsupported. |
| **Position** | Pairwise comparison of two answers to the same question (prompt v2 vs v1, or the full answer vs its first paragraph), run in both orders. Report the flip rate and how often the first slot wins (unbiased ≈ 50%). | The pairwise rubric says position carries no information and allows ties. In code, `PairwiseJudge.compare_both_orders` runs both orders and turns a disagreement into a tie. |
| **Self-consistency** | Score each item 3 times. Report the share of items with differing scores, and the share where pass/fail flips. | `judge_samples: 3` (median) when the share of pass/fail flips is high enough to move gate metrics. |

## 5. Report

```powershell
uv run sup-evals calib report        # -> results/calibration.md, results/calibration.json
```

The report pairs every judge with every human rater, and also rater A with rater B. For each pair it
gives quadratic-weighted κ on the 1–4 scores, unweighted κ on pass/fail (what the gate uses), exact
and pass/fail agreement, and a confusion matrix.

**How to read it:** human–human κ is the ceiling. A judge is good enough for the gate when its
pass/fail κ against each human has a CI that overlaps the human–human κ. If v2 doesn't get there,
iterate on the rubric (never on the labels) and re-run step 3.

## Notes

- The judge model (`eval.yaml: judge_model`) is never one of the candidate models, so no model grades
  its own answers.
- Every judge score records the rubric version and hash. Graded results made with different rubric
  hashes are not comparable, and the gate's PR comment shows which judge was used.
- This module is generic (items, raters, rubrics), so other systems under test (e.g. knowyourdiff /
  KYD-Bench) can reuse it by producing an `items.jsonl`.
