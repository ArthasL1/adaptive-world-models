"""Prepare slide data and a timed script from the completed study.

Reads archived summaries only. It does not run or modify experiments.
"""

import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation"


def read_csv(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def select(rows, **keys):
    matches = [row for row in rows if all(row[k] == str(v) for k, v in keys.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one record for {keys}, found {len(matches)}")
    row = matches[0]
    return {key: float(row[key]) for key in ("mean", "sd")}


def clock(seconds):
    return f"{seconds // 60}:{seconds % 60:02d}"


def main():
    talk = json.loads((OUT / "talk.json").read_text(encoding="utf-8"))
    source_paths = [
        "results/sinusoid_reproduction_v1/summary.csv",
        "results/cartpole_fairness_v1/test/summary.csv",
        "results/reacher_budget_v1/test/summary.csv",
        "paper/main.tex",
    ]
    sine, cart, reach = [read_csv(path) for path in source_paths[:3]]
    data = {"sine": [], "cartpole": [], "reacher": []}
    for k in [5, 10, 20]:
        data["sine"].append(
            {
                "k": k,
                **{
                    method: select(
                        sine, method=method, budget=k, protocol="validation_rate", step=5
                    )
                    for method in ["maml", "pretrained"]
                },
            }
        )
    for k in [20, 100]:
        for group in ["single", "composition", "ood"]:
            data["cartpole"].append(
                {
                    "k": k,
                    "group": group,
                    **{
                        method: {
                            metric: select(
                                cart,
                                group=group,
                                budget=k,
                                method=method,
                                candidate="selected",
                                metric=metric,
                            )
                            for metric in ["h100_nmse", "h100_p95"]
                        }
                        for method in ["maml", "pooled164"]
                    },
                }
            )
            for arm in ["updates300", "updates1500"]:
                data["reacher"].append(
                    {
                        "k": k,
                        "group": group,
                        "arm": arm,
                        **{
                            method: {
                                metric: select(
                                    reach,
                                    arm=arm,
                                    group=group,
                                    budget=k,
                                    method=method,
                                    candidate="selected",
                                    metric=metric,
                                )
                                for metric in ["h100_nmse", "h100_p95", "teacher_nmse"]
                            }
                            for method in ["maml", "finetune"]
                        },
                    }
                )
    data["sources"] = {
        path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in source_paths
    }
    (OUT / "data.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    assert sum(s["seconds"] for s in talk["slides"]) == 540
    words = sum(len(re.findall(r"\b[\w]+(?:[-'][\w]+)*\b", s["script"])) for s in talk["slides"])
    lines = [
        f"# {talk['title']}",
        "",
        "## English presentation script",
        "",
        "Nine minutes of presentation, followed by one minute of questions.",
        "",
        f"The script contains approximately {words} spoken words. The time allocations are rehearsal targets, not measured delivery times. Aim for a clear pace with short pauses for the charts. If rehearsal runs long, shorten explanations rather than rushing the results.",
        "",
        "Slides 1-10 present the main narrative. Slides 11-13 provide a quick review of the complete results and research context, with ten seconds allocated to each. Slide 14 is the final Thank you / Questions screen. All thirteen content slides fit within the nine-minute talk.",
        "",
        "The script uses a single-presenter voice. The team may assign sections without implying individual research contributions.",
        "",
        "| Slide | Topic | Window | Duration |",
        "| --- | --- | --- | --- |",
    ]
    elapsed = 0
    for slide in talk["slides"]:
        end = elapsed + slide["seconds"]
        slide["window"] = f"{clock(elapsed)}-{clock(end)}"
        lines.append(
            f"| {slide['number']} | {slide['title']} | {slide['window']} | {slide['seconds']} s |"
        )
        elapsed = end
    lines += ["| 14 | Thank you / Questions | 9:00-10:00 | 60 s |", ""]
    for slide in talk["slides"]:
        lines += [
            f"## Slide {slide['number']}: {slide['title']}",
            "",
            f"**Timing:** {slide['window']} ({slide['seconds']} seconds)",
            "",
            slide["script"],
            "",
            f"**Delivery cue:** {slide['cue']}",
            "",
        ]
    lines += [
        "## Questions: 9:00-10:00",
        "",
        "Keep each answer to about 20-30 seconds. Return to the complete comparison tables on slides 11-12 when useful. See [the Q&A preparation](qa_notes.md) for suggested answers.",
        "",
    ]
    (OUT / "speaker_script.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "talk.json").write_text(json.dumps(talk, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "spoken_words": words,
                "talk_seconds": elapsed,
                "words_by_slide": {s["number"]: len(s["script"].split()) for s in talk["slides"]},
                "data_records": {k: len(data[k]) for k in ["sine", "cartpole", "reacher"]},
            }
        )
    )


if __name__ == "__main__":
    main()
