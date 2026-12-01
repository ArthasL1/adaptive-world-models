"""Generate compact paper assets from the completed, sealed structure experiment."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
EXPERIMENT = ROOT / "results/reacher_structured_v1"


def read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def value(rows, **fields):
    matches = [r for r in rows if all(r[k] == str(v) for k, v in fields.items())]
    assert len(matches) == 1, (fields, len(matches))
    return matches[0]


def fmt(row):
    return rf"{float(row['mean']):.3f} $\pm$ {float(row['sd']):.3f}"


def table(name, columns, header, rows):
    text = [
        rf"\begin{{tabular}}{{{columns}}}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (PAPER / "tables" / name).write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")


def main():
    completion = json.loads((EXPERIMENT / "completion.json").read_text())
    assert completion["status"] == "completed" and completion["test_records_audited"] == 7776
    for path, expected in completion["artifact_hashes"].items():
        assert hashlib.sha256((EXPERIMENT / path).read_bytes()).hexdigest() == expected, path
    sources = [
        "results/reacher_structured_v1/completion.json",
        "results/reacher_structured_v1/test_seal.json",
        "results/reacher_structured_v1/test_diagnostics/summary.csv",
        "results/reacher_structured_v1/test_diagnostics/paired_contrasts.csv",
        "results/reacher_structured_v1/test_diagnostics/independent_audit.json",
        "results/reacher_structured_v1/validation/training_metadata.json",
        "results/reacher_geometry_v1/summary.csv",
        "results/reacher_geometry_v1/gate.json",
        "results/reacher_geometry_v1/independent_audit.json",
        "configs/reacher_geometry.json",
        "configs/reacher_structured.json",
        "configs/reacher_structure_test.json",
        "src/adaptive_world_models/reacher_structured.py",
    ]
    rows = read(ROOT / sources[2])
    lines = []
    labels = {
        "raw": "Residual",
        "output_projection": "Output projection",
        "recursive_projection": "Recursive projection",
        "angular_increment": "Angular increments",
    }
    for k in (20, 100):
        for method, name in (("maml", "MAML"), ("finetune", "FT")):
            for mode, label in labels.items():
                fields = {
                    "group": "ood",
                    "budget": k,
                    "method": method,
                    "adaptation": "selected",
                    "mode": mode,
                }
                mean, tail = (value(rows, **fields, metric=m) for m in ("h100_nmse", "h100_p95"))
                lines.append(rf"{k} & {name} & {label} & {fmt(mean)} & {fmt(tail)} \\")
            if method == "maml":
                lines.append(r"\addlinespace[2pt]")
        if k == 20:
            lines.append(r"\midrule")
    table(
        "reacher_structure.tex", "rllrr", r"$K$ & Learner & Predictor & H100 mean & H100 p95", lines
    )

    cp = read(ROOT / "results/cartpole_fairness_v1/test/summary.csv")
    lines = []
    for k in (20, 100):
        for group, name in (
            ("single", "Single"),
            ("composition", "Combination"),
            ("ood", "Out of range"),
        ):
            values = [
                value(cp, group=group, budget=k, method=method, candidate="selected", metric=metric)
                for method in ("maml", "pooled164")
                for metric in ("h100_nmse", "h100_p95")
            ]
            lines.append(rf"{k} & {name} & " + " & ".join(fmt(r) for r in values) + r" \\")
    table(
        "cartpole_summary.tex",
        "rlrrrr",
        r"$K$ & Group & MAML mean & MAML p95 & FT mean & FT p95",
        lines,
    )

    # Curves come from archived predictions; this script never evaluates or trains a model.
    curves = defaultdict(list)
    meta = json.loads((EXPERIMENT / "test_diagnostics/provenance.json").read_text())
    trace_hashes = {}
    for seed in range(3):
        directory = ROOT / "outputs/reacher_structured_v1/test_diagnostics"
        paths = [directory / f"seed_{seed}_traces.npz", directory / f"seed_{seed}_trace_index.csv"]
        for path in paths:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest == meta["output_hashes"][path.name]
            trace_hashes[path.relative_to(ROOT).as_posix()] = digest
        indices = read(paths[1])
        with np.load(paths[0], allow_pickle=False) as arrays:
            for identity, terms in zip(indices, arrays["terms"], strict=True):
                if identity["adaptation"] == "selected":
                    key = (
                        seed,
                        identity["group"],
                        int(identity["budget"]),
                        identity["method"],
                        identity["mode"],
                    )
                    curves[key].append(terms[..., 0].mean(0))
    compact_curves = []
    for (seed, group, budget, method, mode), items in sorted(curves.items()):
        curve = np.mean(items, axis=0)
        for step, score in enumerate(curve, 1):
            compact_curves.append(
                {
                    "seed": seed,
                    "group": group,
                    "budget": budget,
                    "method": method,
                    "mode": mode,
                    "horizon": step,
                    "nmse": float(score),
                }
            )
        reference = value(
            rows,
            group=group,
            budget=budget,
            method=method,
            mode=mode,
            adaptation="selected",
            metric="h100_nmse",
        )
        assert np.isclose(curve[-1], float(reference[f"seed_{seed}"]), rtol=1e-6)
    curve_path = PAPER / "figures/reacher_structure_curves.csv"
    with curve_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(compact_curves[0]))
        writer.writeheader()
        writer.writerows(compact_curves)
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(5.5, 3.0), sharex=True)
    styles = [
        ("maml", "raw", "MAML residual", "#777777", ":"),
        ("maml", "recursive_projection", "MAML projected", "#0072B2", "--"),
        ("maml", "angular_increment", "MAML angular", "#0072B2", "-"),
        ("finetune", "angular_increment", "FT angular", "#D55E00", "-"),
    ]
    for r, k in enumerate((20, 100)):
        for c, (group, name) in enumerate(
            (("single", "Single"), ("composition", "Combination"), ("ood", "Out of range"))
        ):
            ax = axes[r, c]
            for method, mode, label, color, style in styles:
                values = np.stack(
                    [np.mean(curves[seed, group, k, method, mode], axis=0) for seed in range(3)]
                )
                mean, sd = values.mean(0), values.std(0, ddof=1)
                ax.plot(
                    range(1, 101), mean, color=color, linestyle=style, linewidth=1.1, label=label
                )
                if mode == "angular_increment":
                    ax.fill_between(
                        range(1, 101),
                        np.maximum(0, mean - sd),
                        mean + sd,
                        color=color,
                        alpha=0.12,
                        linewidth=0,
                    )
            ax.set_title(f"{name}, K={k}", pad=3)
            ax.set_ylim(bottom=0)
            ax.set_xlim(0, 100)
            ax.set_xticks([0, 50, 100])
            ax.grid(alpha=0.15)
            if c == 0:
                ax.set_ylabel("State NMSE")
            if r == 1:
                ax.set_xlabel("Prediction horizon", labelpad=2)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.015),
        handlelength=1.5,
        columnspacing=0.8,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=0.6, w_pad=0.7, pad=0.2)
    for extension in ("pdf", "png"):
        fig.savefig(PAPER / "figures" / f"reacher_structure.{extension}", dpi=220)
    plt.close(fig)

    manifest_path = PAPER / "evidence_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for path, digest in manifest["source_hashes"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    manifest["source_hashes"].update(
        {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources}
    )
    manifest.update(
        date="2026-12-01",
        status="Report integrates the completed geometry-preserving Reacher study",
        structured_trace_hashes=trace_hashes,
        historical_preservation_scope="Experiment-time manuscript hashes remain historical; the subsequent report revision was explicitly authorized.",
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                "new_tables": 2,
                "new_figures": 1,
                "curve_records": len(compact_curves),
                "verified_new_trace_files": len(trace_hashes),
                "evidence_sources": len(manifest["source_hashes"]),
            }
        )
    )


if __name__ == "__main__":
    main()
