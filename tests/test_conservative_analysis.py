"""Check that favorable pooled means cannot bypass the predeclared stopping gate."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "analyze_conservative", ROOT / "scripts/analyze_conservative.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture():
    protocol = json.loads((ROOT / "configs/cartpole_conservative.json").read_text())
    selected = {f"{m}:{k}": {"strength": 0.5} for m in ("maml", "finetune") for k in (20, 100)}
    cells = [
        {
            "seed": str(s),
            "collection": str(c),
            "split": g,
            "budget": k,
            "method": m,
            "variant": v,
            "h100_nmse": e,
            "h100_p95": e * 2,
            "h100_max": e * 3,
        }
        for s in range(3)
        for c in range(3)
        for g in ("test_single", "test_composition", "test_ood")
        for k in ("20", "100")
        for m in ("maml", "finetune")
        for v, e in (("full", 1), ("frozen", 0.8), ("selected", 0.5))
    ]
    return cells, selected, protocol


def test_gate_accepts_consistent_improvement():
    cells, selected, protocol = fixture()
    result = module.decision_gate(cells, selected, protocol)
    assert result["maml"]["passed"] and result["finetune"]["passed"]


def test_favorable_grand_mean_cannot_hide_bad_collection():
    cells, selected, protocol = fixture()
    for row in cells:
        if (
            row["method"] == "maml"
            and row["variant"] == "selected"
            and row["split"] == "test_ood"
            and row["budget"] == "20"
        ):
            value = 1.1 if row["collection"] == "0" else 0.1
            row.update(h100_nmse=value, h100_p95=2 * value, h100_max=3 * value)
    result = module.decision_gate(cells, selected, protocol)
    assert not result["maml"]["passed"] and result["finetune"]["passed"]
    failed = [r["criterion"] for r in result["maml"]["checks"] if not r["passed"]]
    assert failed == ["collection_0_h100_nmse_improves", "collection_0_h100_p95_improves"]


def test_zero_or_full_selection_is_not_a_conservative_adaptation_gain():
    cells, selected, protocol = fixture()
    for strength in (0, 1):
        selected["maml:20"]["strength"] = strength
        result = module.decision_gate(cells, selected, protocol)
        assert not result["maml"]["passed"]
