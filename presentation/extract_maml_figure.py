"""Extract the original MAML Figure 1 from the official ICML paper PDF."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
URL = "https://proceedings.mlr.press/v70/finn17a/finn17a.pdf"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=ROOT / ".local/pptx-paper-figure/finn17a.pdf")
    args = parser.parse_args()
    if not args.pdf.exists():
        args.pdf.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=60) as response:
            args.pdf.write_bytes(response.read())
    renderer = shutil.which("pdftoppm")
    if renderer is None:
        raise RuntimeError("Poppler pdftoppm is required on PATH.")
    # PDF points, measured from the page's top-left corner. Preserve the entire
    # diagram and legend, excluding the caption and surrounding article text.
    bbox = [330, 66, 522, 172]
    dpi = 600
    scale = dpi / 72
    x, y, right, bottom = [round(v * scale) for v in bbox]
    prefix = ROOT / "presentation/figures/maml_figure1"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [renderer, "-f", "2", "-singlefile", "-r", str(dpi),
         "-x", str(x), "-y", str(y), "-W", str(right - x), "-H", str(bottom - y),
         "-png", str(args.pdf), str(prefix)], check=True,
    )
    image = prefix.with_suffix(".png")
    manifest = {
        "source_url": URL,
        "citation": "Finn, C., Abbeel, P., and Levine, S. (2017). Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks. ICML, PMLR 70:1126-1135.",
        "source_pdf_sha256": hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
        "figure": 1,
        "pdf_page_one_based": 2,
        "crop_points_top_left": bbox,
        "dpi": dpi,
        "output": str(image.relative_to(ROOT)).replace("\\", "/"),
        "output_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "transformation": "Direct PDF-region rasterization. No redrawing, recoloring, or annotation. Original diagram and legend retained. Caption replaced with slide attribution.",
    }
    (ROOT / "presentation/method_figure_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"figure": str(image), "sha256": manifest["output_sha256"]}))


if __name__ == "__main__":
    main()
