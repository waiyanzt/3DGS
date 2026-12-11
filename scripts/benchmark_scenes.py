"""Train, evaluate and time several scenes; write a summary table.

    $env:HIP_VISIBLE_DEVICES = "1"
    python scripts/benchmark_scenes.py                                  # the 4 sample scenes
    python scripts/benchmark_scenes.py --scenes data/tandt/truck --iterations 7000

For every scene this runs the paper's schedule (default 30K iterations), saving
and scoring at 7K and at the final iteration, then:
  * render.py + metrics.py  -> PSNR / SSIM / LPIPS on the held-out test views
  * counts the Gaussians    -> model size
  * times rendering         -> FPS at training resolution, over the test cameras
Results go to output/benchmarks/results.json and results.md.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DEFAULT_SCENES = ["data/tandt/train", "data/tandt/truck", "data/db/playroom", "data/db/drjohnson"]


def run(cmd, check=True):
    print(">>", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    rc = subprocess.run(cmd, cwd=ROOT, check=check).returncode
    return time.perf_counter() - t0, rc


def train_with_resume(py, scene, model, iterations, checkpoints, every=2500, max_restarts=5):
    """Train, saving a checkpoint every `every` iterations. If the process dies
    (e.g. an intermittent GPU fault), resume from the newest checkpoint."""
    ckpt_its = list(range(every, iterations, every))
    base = [py, "train.py", "-s", scene, "-m", str(model), "--eval", "--disable_viewer", "--quiet",
            "--iterations", str(iterations),
            "--test_iterations", *map(str, checkpoints),
            "--save_iterations", *map(str, checkpoints),
            "--checkpoint_iterations", *map(str, ckpt_its)]
    total, restarts = 0.0, 0
    while True:
        ckpts = sorted(model.glob("chkpnt*.pth"), key=lambda f: int(f.stem[6:]))
        cmd = base + (["--start_checkpoint", str(ckpts[-1])] if ckpts else [])
        secs, rc = run(cmd, check=False)
        total += secs
        if rc == 0:
            for f in model.glob("chkpnt*.pth"):
                f.unlink()
            return total, restarts
        restarts += 1
        print(f"!! training exited with code {rc}; restart {restarts}/{max_restarts} from checkpoint", flush=True)
        if restarts > max_restarts:
            raise RuntimeError(f"training of {scene} failed {restarts} times")


def count_gaussians(ply):
    from plyfile import PlyData
    return PlyData.read(str(ply))["vertex"].count


def measure_fps(model_dir, iteration, n_frames=60):
    """Average render time over the test cameras at the resolution used in training."""
    import torch
    from types import SimpleNamespace
    from gaussian_renderer import render
    from scene import GaussianModel
    import viewer

    cams = json.load(open(model_dir / "cameras.json"))
    g = GaussianModel(3)
    g.load_ply(str(model_dir / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"))
    pipe = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False)
    bg = torch.zeros(3, device="cuda")
    width = min(1600, cams[0]["width"])              # train.py downscales wider images to 1.6K
    minicams = [viewer.FlyCamera(c, width).minicam() for c in cams[:n_frames]]
    with torch.no_grad():
        for mc in minicams[:5]:
            render(mc, g, pipe, bg)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for mc in minicams:
            render(mc, g, pipe, bg)
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000 / len(minicams)
    res = f"{width}x{minicams[0].image_height}"
    del g
    torch.cuda.empty_cache()
    return ms, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=DEFAULT_SCENES)
    ap.add_argument("--iterations", type=int, default=30000)
    ap.add_argument("--out", default="output/benchmarks")
    ap.add_argument("--fps-only", nargs=2, metavar=("MODEL", "ITER"), help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.fps_only:  # child-process mode: print timing as JSON and exit
        ms, res = measure_fps(Path(args.fps_only[0]), int(args.fps_only[1]))
        print(json.dumps({"ms": ms, "res": res}))
        return

    py = sys.executable
    out_root = ROOT / args.out
    out_root.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "results.json"
    summary = json.load(open(summary_path)) if summary_path.exists() else {}
    checkpoints = sorted({7000, args.iterations} if args.iterations > 7000 else {args.iterations})

    for scene in args.scenes:
        name = Path(scene).name
        if all(f"{name}@{it}" in summary for it in checkpoints):
            print(f"skip {name}: already in {summary_path}", flush=True)
            continue
        model = out_root / f"{name}_{args.iterations // 1000}k"
        train_s, restarts = train_with_resume(py, scene, model, args.iterations, checkpoints)
        for it in checkpoints:
            run([py, "render.py", "-m", str(model), "--iteration", str(it), "--skip_train", "--quiet"])
        run([py, "metrics.py", "-m", str(model)])
        metrics = json.load(open(model / "results.json"))
        for it in checkpoints:
            m = metrics[f"ours_{it}"]
            ply = model / "point_cloud" / f"iteration_{it}" / "point_cloud.ply"
            # Measure in a child process so this script never holds GPU memory
            # while the next scene trains (on a 16 GB card that matters).
            fps_out = subprocess.run([py, __file__, "--fps-only", str(model), str(it)], cwd=ROOT, check=True,
                                     capture_output=True, text=True).stdout.strip().splitlines()[-1]
            ms, res = json.loads(fps_out)["ms"], json.loads(fps_out)["res"]
            summary[f"{name}@{it}"] = {
                "scene": name, "iterations": it, "psnr": m["PSNR"], "ssim": m["SSIM"], "lpips": m["LPIPS"],
                "gaussians": count_gaussians(ply), "render_ms": ms, "fps": 1000 / ms, "resolution": res,
                "train_minutes_full_run": train_s / 60, "restarts": restarts,
            }
            json.dump(summary, open(summary_path, "w"), indent=1)
            print(json.dumps(summary[f"{name}@{it}"]), flush=True)

    lines = ["| Scene | Iter | PSNR | SSIM | LPIPS | Gaussians | FPS | Resolution | Train time (full run) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in summary.values():
        lines.append(f"| {r['scene']} | {r['iterations'] // 1000}K | {r['psnr']:.2f} | {r['ssim']:.3f} | "
                     f"{r['lpips']:.3f} | {r['gaussians']:,} | {r['fps']:.0f} | {r['resolution']} | "
                     f"{r['train_minutes_full_run']:.1f} min |")
    (out_root / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
