"""Build the submission archives in dist/.

    python scripts/make_submission.py [--scenes train_7k truck_7k playroom_7k]

dist/finalproj.zip         code + finalproj-report.pdf + the original CUDA rasterizer
dist/finalproj-scenes.zip  trained models for viewer.py (unzip inside the 3DGS folder)

Only source files are packed: no virtualenv, datasets, training outputs, build
products (.dll/.so/.lib), caches, or LaTeX intermediates.
"""

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_RASTERIZER = ROOT.parent / "gaussian-splatting" / "submodules" / "diff-gaussian-rasterization"

CODE_FILES = ["README.md", "LICENSE.md", "requirements.txt", ".gitignore",
              "train.py", "render.py", "metrics.py", "full_eval.py", "convert.py", "viewer.py"]
CODE_DIRS = ["arguments", "scene", "gaussian_renderer", "utils", "lpipsPyTorch", "scripts", "rasterizer_hip"]
SKIP_DIRS = {"__pycache__", ".git", ".github", "build", "dist", "test", "doc", ".venv"}
SKIP_SUFFIXES = {".pyc", ".dll", ".lib", ".exp", ".so", ".pyd", ".o", ".obj"}


def walk(base: Path):
    for p in sorted(base.rglob("*")):
        rel = p.relative_to(base)
        if p.is_dir() or any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel.parts):
            continue
        if p.suffix.lower() in SKIP_SUFFIXES:
            continue
        yield p, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*", default=None,
                    help="model folders under output/benchmarks (default: all finished 7K models)")
    args = ap.parse_args()
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)

    # 1. Code + report.
    code_zip = dist / "finalproj.zip"
    top = "3DGS"
    n = 0
    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in CODE_FILES:
            z.write(ROOT / f, f"{top}/{f}"); n += 1
        for d in CODE_DIRS:
            for p, rel in walk(ROOT / d):
                z.write(p, f"{top}/{d}/{rel.as_posix()}"); n += 1
        z.write(ROOT / "report" / "main.pdf", f"{top}/finalproj-report.pdf"); n += 1
        if UPSTREAM_RASTERIZER.is_dir():
            for p, rel in walk(UPSTREAM_RASTERIZER):
                z.write(p, f"{top}/original_cuda_rasterizer/{rel.as_posix()}"); n += 1
        else:
            print(f"WARNING: {UPSTREAM_RASTERIZER} not found; original CUDA rasterizer not included")
    print(f"{code_zip}: {n} files, {code_zip.stat().st_size / 2**20:.1f} MB")

    # 2. Trained scenes.
    bench = ROOT / "output" / "benchmarks"
    names = args.scenes if args.scenes is not None else sorted(
        d.name for d in bench.iterdir() if (d / "point_cloud" / "iteration_7000" / "point_cloud.ply").exists())
    scenes_zip = dist / "finalproj-scenes.zip"
    with zipfile.ZipFile(scenes_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name in names:
            m = bench / name
            for f in ["cameras.json", "cfg_args", "point_cloud/iteration_7000/point_cloud.ply"]:
                z.write(m / f, f"output/benchmarks/{name}/{f}")
    print(f"{scenes_zip}: {', '.join(names)}, {scenes_zip.stat().st_size / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
