"""Command line interface.

    python -m neuroreplicate download            # fetch the EDF files from PhysioNet
    python -m neuroreplicate alpha               # experiment 1: Berger effect
    python -m neuroreplicate mi                  # experiment 2: motor imagery / BCI
    python -m neuroreplicate report              # write results/REPORT.md + docs/summary.json
    python -m neuroreplicate all --subjects 1-20 # everything, on a subset
"""
import argparse
import time
from pathlib import Path

from .data import ROOT, load_config, parse_subjects, download


def main():
    ap = argparse.ArgumentParser(prog="neuroreplicate")
    ap.add_argument("command", choices=["download", "alpha", "mi", "report", "all"])
    ap.add_argument("--subjects", help="override config, e.g. 1-20 or 1,2,3")
    ap.add_argument("--config", help="path to a config.yaml")
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()

    cfg = load_config(a.config)
    subjects = parse_subjects(a.subjects or cfg["dataset"]["subjects"], cfg["dataset"]["exclude"])
    out = Path(a.out)
    t0 = time.time()

    if a.command in ("download", "all"):
        runs = sorted(set(cfg["alpha"]["runs"].values()) | set(cfg["motor_imagery"]["runs"]))
        print(f"Downloading runs {runs} for {len(subjects)} subjects from PhysioNet ...")
        download(subjects, runs, cfg)
    if a.command in ("alpha", "all"):
        from . import alpha
        print(f"Experiment 1 (alpha), {len(subjects)} subjects")
        alpha.run(subjects, cfg, out)
    if a.command in ("mi", "all"):
        from . import motor_imagery
        print(f"Experiment 2 (motor imagery), {len(subjects)} subjects")
        motor_imagery.run(subjects, cfg, out)
    if a.command in ("report", "all"):
        from .report import write_report
        write_report(out, cfg)
    print(f"Done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
