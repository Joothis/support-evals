"""Eval dashboard: score trends across dataset versions, prompts, models and commits.

uv run --group dashboard streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from sup_evals.history import load_all

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="support-evals", layout="wide")
st.title("support-evals: release-gate dashboard")

entries = load_all(ROOT / "results" / "history")
if not entries:
    st.info("No history yet. Run `sup-evals suite --out results/main --history main`.")
    st.stop()

rows = []
for e in entries:
    for group, metrics in e["metrics"].items():
        for metric, v in metrics.items():
            rows.append(
                {
                    "run": f"{e['git_sha']} · {e['label'] or e['prompt_version']}",
                    "when": pd.to_datetime(e["created_unix"], unit="s"),
                    "dataset": e["dataset_version"],
                    "model": e["model"],
                    "prompt": e["prompt_version"],
                    "gate": {True: "passed", False: "blocked", None: "–"}[e.get("gate_passed")],
                    "group": group,
                    "metric": metric,
                    "mean": v["mean"],
                    "lo": v["lo"],
                    "hi": v["hi"],
                    "n": v["n"],
                }
            )
df = pd.DataFrame(rows)

c1, c2, c3 = st.columns(3)
models = c1.multiselect("Model", sorted(df.model.unique()), default=sorted(df.model.unique()))
datasets = c2.multiselect("Dataset version", sorted(df.dataset.unique()), default=sorted(df.dataset.unique()))
group = c3.selectbox("Group", sorted(df.group.unique()), index=sorted(df.group.unique()).index("all"))
view = df[df.model.isin(models) & df.dataset.isin(datasets) & (df.group == group)]

metrics = [
    m
    for m in [
        "det_pass",
        "behavior",
        "recall@5",
        "judge_faithfulness_pass",
        "judge_helpfulness_pass",
        "tool_args",
        "fields_exact",
        "error",
    ]
    if m in set(view.metric)
]
chosen = st.multiselect("Metrics", metrics, default=metrics[:4])

st.subheader("Trend")
trend = view[view.metric.isin(chosen)].pivot_table(index="when", columns="metric", values="mean")
st.line_chart(trend)

st.subheader("Latest run per model × prompt")
latest = view.sort_values("when").groupby(["model", "prompt", "metric"]).tail(1)
table = (
    latest[latest.metric.isin(chosen)]
    .assign(
        score=lambda d: d.apply(lambda r: f"{r['mean'] * 100:.1f} [{r['lo'] * 100:.0f}, {r['hi'] * 100:.0f}]", axis=1)
    )
    .pivot_table(index=["model", "prompt", "dataset"], columns="metric", values="score", aggfunc="first")
)
st.dataframe(table, use_container_width=True)

st.subheader("Cost and latency")
ops = pd.DataFrame([{"run": f"{e['git_sha']} · {e['model']} · {e['prompt_version']}", **e["ops"]} for e in entries])
st.dataframe(ops, use_container_width=True)

st.subheader("Gate history")
st.dataframe(
    pd.DataFrame(
        [
            {
                "when": pd.to_datetime(e["created_unix"], unit="s"),
                "sha": e["git_sha"],
                "label": e["label"],
                "gate": e.get("gate_passed"),
            }
            for e in entries
        ]
    ),
    use_container_width=True,
)

calib = ROOT / "results" / "calibration.json"
if calib.exists():
    st.subheader("Judge calibration")
    st.json(json.loads(calib.read_text(encoding="utf-8")))
