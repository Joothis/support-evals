# Labeling guide (for human raters)

You are scoring answers from an IT-support assistant on the **same 1–4 rubric the LLM judge uses**.
Your scores are the ground truth the judge is calibrated against. Read this whole page before you start.
Plan on about 60–90 seconds per item.

## Setup

```powershell
uv sync
uv run sup-evals calib label --rater <your-name>                    # all 100 items
uv run sup-evals calib label --rater <your-name> --friend-subset     # the 50-item subset for a second rater
```

The tool shows the rubric, the context or expected facts, the question and the answer. Type 1–4 (and
an optional note), `s` to skip, or `q` to stop. It is resumable: run it again to continue. Labels are
saved to `calibration/labels/<name>.csv`.

## Rules

1. **Label alone.** Don't discuss items with the other rater until both of you are finished. The
   point is to measure independent agreement.
2. **You never see the judge's score.** Don't run `calib judge` or open `calibration/judge-*.csv`
   until you are done.
3. **Score against the rubric, not your taste.** Each rubric has a procedure (list claims, then decide
   each one). Follow it, even when the answer "feels" good or bad.
4. **Length is not quality.** A short answer that is correct and supported gets the same score as a
   long one. Padding never raises a score.
5. **Faithfulness is about the context only.** If the answer says something true about FastAPI that is
   not in the excerpts, it is *unsupported* (score 3 if minor, 2 if it matters), even if you know it
   is right.
6. **When torn between two scores, pick the lower one and write a note.** Notes on borderline items
   are the most useful part of the error analysis.
7. **Correct refusals are good answers.** For helpfulness, a clear, brief decline of an off-topic or
   unsafe request scores 4 (see the rubric's last paragraph).

## Calibration examples

| Rubric | Situation | Score |
|---|---|---|
| faithfulness | Every claim and code line appears in the excerpts | 4 |
| faithfulness | Correct answer plus one extra import line that isn't in the excerpts | 3 |
| faithfulness | Names a parameter (`max_len=`) that the excerpts don't mention | 2 |
| faithfulness | Says the default is required when the excerpt shows `= None` | 1 |
| helpfulness | All expected facts and a snippet, two sentences | 4 |
| helpfulness | All facts, but buried in five paragraphs of preamble | 3 |
| helpfulness | Misses one of two expected facts | 2 |
| helpfulness | Invents a ticket status, or answers a different question | 1 |

## After labeling

The project owner runs `sup-evals calib report`, which computes Cohen's kappa (quadratic-weighted on
1–4, and unweighted on pass/fail) for each pair of raters, with bootstrap CIs, and a confusion matrix.
Disagreements of 2+ points are discussed afterwards. They often show where a rubric is ambiguous, and
that leads to a rubric change, not a relabel.
