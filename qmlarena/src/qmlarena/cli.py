"""Command line interface.

    qmlarena list                      # show available models / datasets / noise
    qmlarena run configs/quick.yaml    # run a benchmark and write a report
    qmlarena report results/quick/results.csv
"""

from __future__ import annotations

import argparse
import importlib
import sys

from qmlarena import datasets as _datasets  # noqa: F401  (register built-ins)
from qmlarena import models as _models  # noqa: F401
from qmlarena import noise as _noise  # noqa: F401
from qmlarena.config import ExperimentConfig
from qmlarena.registry import DATASETS, MODELS, NOISE
from qmlarena.report import make_report
from qmlarena.runner import run_experiment


def _cmd_list(_args) -> int:
    for title, reg in [("Models", MODELS), ("Datasets", DATASETS), ("Noise models", NOISE)]:
        print(f"\n{title}:")
        for e in reg:
            fam = f"[{e.meta['family']}] " if "family" in e.meta else ""
            print(f"  {e.name:<20} {fam}{e.meta.get('description', '')}")
    return 0


def _cmd_run(args) -> int:
    for module in args.plugin or []:
        importlib.import_module(module)  # lets users register their own models
    cfg = ExperimentConfig.from_yaml(args.config)
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.seeds:
        cfg.seeds = args.seeds
    df = run_experiment(cfg)
    report = make_report(df, cfg.output_dir)
    print(f"\nResults: {cfg.output_dir}/results.csv\nReport:  {report}")
    return 0


def _cmd_report(args) -> int:
    print(make_report(args.results, args.output_dir))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="qmlarena", description="Fair quantum vs classical ML benchmarks")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list registered models, datasets and noise models").set_defaults(func=_cmd_list)

    run = sub.add_parser("run", help="run a benchmark from a YAML config")
    run.add_argument("config")
    run.add_argument("--output-dir", help="override output_dir from the config")
    run.add_argument("--seeds", type=int, nargs="+", help="override the seeds")
    run.add_argument("--plugin", action="append",
                     help="python module to import first (registers custom models); repeatable")
    run.set_defaults(func=_cmd_run)

    rep = sub.add_parser("report", help="rebuild report.md and figures from a results.csv")
    rep.add_argument("results")
    rep.add_argument("--output-dir")
    rep.set_defaults(func=_cmd_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
