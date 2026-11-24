"""Prepare slide data and an English script from the completed study.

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
    timed = talk.get("timing_mode", "timed") == "timed"
    if timed:
        assert sum(s["seconds"] for s in talk["slides"]) == talk["main_seconds"]
    closing = talk["closing"]
    words = sum(len(re.findall(r"\b[\w]+(?:[-'][\w]+)*\b", s["script"])) for s in [*talk["slides"], closing])
    lines = [
        f"# {talk['title']}",
        "",
        "## English presentation script",
        "",
        "This explanatory draft prioritizes clarity and complete evidence. Timing will be set after content review.",
        "",
        f"The script contains approximately {words} spoken words. Pause at the original MAML figure and result figures so the audience can identify inputs, comparisons, and axes before interpreting the results.",
        "",
        "Slides 1-4 introduce the application, MAML with the original paper figure, and the evaluation. Slides 5-11 present the experiments and complete comparisons. Slides 12-13 connect the findings to prior research and conclude. Slide 14 is the final Thank you / Questions screen.",
        "",
        "The script uses a single-presenter voice. The team may assign sections without implying individual research contributions.",
        "",
        "| Slide | Topic |",
        "| --- | --- |",
    ]
    elapsed = 0
    for slide in talk["slides"]:
        if timed:
            end = elapsed + slide["seconds"]
            slide["window"] = f"{clock(elapsed)}-{clock(end)}"
            elapsed = end
        lines.append(f"| {slide['number']} | {slide['title']} |")
    lines += [f"| {len(talk['slides']) + 1} | Thank you / Questions |", ""]
    for slide in talk["slides"]:
        lines += [
            f"## Slide {slide['number']}: {slide['title']}",
            "",
            *([f"**Timing:** {slide['window']} ({slide['seconds']} seconds)", ""] if timed else []),
            slide["script"],
            "",
            f"**Delivery cue:** {slide['cue']}",
            "",
        ]
    lines += [
        f"## Slide {len(talk['slides']) + 1}: Thank you / Questions",
        "",
        closing["script"],
        "",
        f"**Delivery cue:** {closing['cue']}",
        "",
        "## Questions",
        "",
        "Return to the complete comparison tables on slides 7 and 10 when useful. See [the Q&A preparation](qa_notes.md) for suggested answers. Keep explanations focused on the question and distinguish measured results from possible mechanisms.",
        "",
    ]
    (OUT / "speaker_script.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "talk.json").write_text(json.dumps(talk, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "spoken_words": words,
                "talk_seconds": elapsed if timed else None,
                "words_by_slide": {
                    **{s["number"]: len(s["script"].split()) for s in talk["slides"]},
                    len(talk["slides"]) + 1: len(closing["script"].split()),
                },
                "data_records": {k: len(data[k]) for k in ["sine", "cartpole", "reacher"]},
            }
        )
    )


if __name__ == "__main__":
    main()
