"""Demo: predict SeasonDepth validation images with published networks, score them with the
unmodified eval_code/evaluation.py and compare with Table 3 of the paper.

PASS: average AbsRel within 10 % of the paper and average a1 within 0.05, for the first model.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

from fetch_data import fetch

HERE = os.path.dirname(os.path.abspath(__file__))
EVALUATOR = os.path.join(HERE, "..", "eval_code", "evaluation.py")
# Table 3: AbsRel avg, a1 avg, AbsRel var (1e-2), a1 var (1e-2), AbsRel rel. range, 1-a1 rel. range
PAPER = {
    "monodepth2": (0.256, 0.624, 0.0311, 0.0532, 0.235, 0.229),
    "megadepth": (0.515, 0.417, 0.0874, 0.0285, 0.200, 0.107),
    "bts": (0.676, 0.209, 0.545, 0.0650, 0.405, 0.129),
    "packnet": (0.722, 0.421, 0.187, 0.0705, 0.186, 0.155),
}
ROW = "[demo] {:<22}{:>8}{:>8}{:>10}{:>10}{:>8}{:>8}"


def evaluate(predictions, depth, results):
    """Run the upstream evaluator and return its six numbers."""
    command = [sys.executable, EVALUATOR, "--pred_pth", predictions, "--gt_pth", depth, "--results_pth", results]
    done = subprocess.run(command, check=True, capture_output=True, text=True)
    numbers = re.findall(r"^(?:AbsRel|a1) [^:]*: (\S+)$", done.stdout, re.MULTILINE)
    if len(numbers) != 6:
        raise RuntimeError(done.stdout + done.stderr)
    return tuple(float(n) for n in numbers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=sorted(PAPER), default=["monodepth2"])
    parser.add_argument("--every", type=int, default=50, help="use every N-th image; 1 = full validation set")
    parser.add_argument("--archive", help="local copy of SeasonDepth_testset.zip")
    parser.add_argument("--disparity", action="store_true", help="also score the raw disparity (diagnostic)")
    options = parser.parse_args()

    root = os.environ.get("DATA_DIR") or tempfile.mkdtemp(prefix="seasondepth_")
    data = os.path.join(root, f"every{options.every}")
    total, chosen = fetch(data, options.every, options.archive)
    work = tempfile.mkdtemp(prefix="run_", dir=root)
    scores = {}
    for name in options.models:
        out = os.path.join(work, name)
        command = [sys.executable, os.path.join(HERE, "predict.py"), "--model", name,
                   "--images", os.path.join(data, "images", "all"), "--out", os.path.join(out, "depth"),
                   "--weights", os.path.join(root, "weights")]
        if options.disparity:
            command += ["--disparity-out", os.path.join(out, "disparity")]
        subprocess.run(command, check=True)
        for kind in ("depth", "disparity") if options.disparity else ("depth",):
            scores[name, kind] = evaluate(os.path.join(out, kind), os.path.join(data, "depth"),
                                          os.path.join(out, "results_" + kind))
            print(f"[demo] {name} {kind}: {scores[name, kind]}", flush=True)

    print(f"[demo] {len(chosen)} of {total} validation images; paper = Table 3 (all images)")
    print(ROW.format("model", "AbsRel", "a1", "var e-2", "var e-2", "rng", "rng"))
    passed = {}
    for (name, kind), ours in scores.items():
        paper = PAPER[name]
        print(ROW.format(name + " paper", *paper))
        verdict = ""
        if kind == "depth":
            passed[name] = abs(ours[0] - paper[0]) <= 0.1 * paper[0] and abs(ours[1] - paper[1]) <= 0.05
            verdict = "  ok" if passed[name] else "  differs"
        print(ROW.format(f"{name} {kind}", *ours) + verdict)
    first = options.models[0]
    print(f"[demo] RESULT: {'PASS' if passed[first] else 'FAIL'} ({first}; "
          f"{sum(passed.values())}/{len(passed)} models within AbsRel 10 % and a1 0.05)")
    return 0 if passed[first] else 1


if __name__ == "__main__":
    sys.exit(main())
