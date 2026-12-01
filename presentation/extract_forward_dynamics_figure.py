"""Extract the original forward-dynamics network detail from Byravan et al."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://arxiv.org/pdf/2110.03363"
EXPECTED_SHA256 = "8e31498f59d3ac90aa124891c1b039a10223844cf2de21b0ab3da6dd4caecdd6"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=ROOT / ".local/pptx-v17/source/byravan2022.pdf")
    args = parser.parse_args()
    if not args.pdf.exists():
        args.pdf.parent.mkdir(parents=True, exist_ok=True)
        downloader = shutil.which("curl.exe") or shutil.which("curl")
        if downloader is None:
            raise RuntimeError("Provide the original PDF with --pdf, or install curl.")
        subprocess.run([downloader, "--location", "--fail", "--max-time", "45", "--output", str(args.pdf), URL], check=True)
    source_hash = hashlib.sha256(args.pdf.read_bytes()).hexdigest()
    if source_hash != EXPECTED_SHA256:
        raise ValueError("The source PDF changed. Review the figure before changing the recorded crop.")
    renderer = shutil.which("pdftoppm")
    if renderer is None:
        raise RuntimeError("Poppler pdftoppm is required on PATH.")
    # One rectangular crop retains the complete forward-network detail. It
    # excludes the separate kinematics panel and the article's explanatory prose.
    bbox = [113, 85, 380, 159]
    dpi = 600
    left, top, right, bottom = [round(value * dpi / 72) for value in bbox]
    prefix = ROOT / "presentation/figures/forward_dynamics_original"
    subprocess.run([renderer, "-f", "19", "-singlefile", "-r", str(dpi),
                    "-x", str(left), "-y", str(top), "-W", str(right - left),
                    "-H", str(bottom - top), "-png", str(args.pdf), str(prefix)], check=True)
    output = prefix.with_suffix(".png")
    manifest = {
        "source_url": URL,
        "reference": "Byravan et al. (2021). Evaluating Model-Based Planning and Planner Amortization for Continuous Control. arXiv:2110.03363v1. Subsequently published at ICLR 2022.",
        "source_pdf_sha256": source_hash,
        "figure": "Figure 5, upper forward-dynamics network detail",
        "pdf_page_one_based": 19,
        "crop_points_top_left": bbox,
        "dpi": dpi,
        "dimensions_pixels": [right - left, bottom - top],
        "output": "presentation/figures/forward_dynamics_original.png",
        "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "transformation": "Direct rasterization of one original PDF region. No redrawing, recoloring, relabeling, or rearrangement. The lower kinematics panel, layer legend, explanatory prose, and article caption are outside the crop. Slide attribution identifies the network detail.",
        "scope": "A published example of state-and-action prediction. Its separate 256-unit MLPs, per-observation grouping, and timestep scaling are source-architecture details. Our study uses a shared residual MLP with two 64-unit tanh hidden layers and evaluates prediction adaptation.",
    }
    (ROOT / "presentation/forward_dynamics_figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"figure": str(output), "sha256": manifest["output_sha256"]}))


if __name__ == "__main__":
    main()
