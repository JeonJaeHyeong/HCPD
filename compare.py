"""
Print every scored run under results/ as one table per dataset.

    python compare.py                   # every run
    python compare.py --dataset wos
    python compare.py --seeds           # runs identical up to the seed in exp_tag -> mean ± std
"""
import argparse
import collections
import glob
import json
import os
import re
import statistics

from config import NUM_LAYERS

_TAG_RE = re.compile(r"^n\d+_seed\d+$")
_SEED_RE = re.compile(r"^(n\d+_seed)(\d+)$")


def discover(root):
    """(dataset, exp_tag, run label, metrics) for every eval5k_scores.json under root."""
    for path in sorted(glob.glob(f"{root}/**/eval5k_scores.json", recursive=True)):
        parts = os.path.relpath(os.path.dirname(path), root).split(os.sep)
        exp_tag = next((p for p in parts if _TAG_RE.match(p)), "-")
        dataset = next((p for p in parts if p in NUM_LAYERS), "?")
        label = "/".join(p for p in parts if p not in (exp_tag, dataset))
        m = json.load(open(path))["overall_metrics"]
        yield dataset, exp_tag, label, {k: m[f"{k}_f1"] * 100 for k in ("micro", "macro", "example")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--seeds", action="store_true", help="aggregate n{N}_seed* runs to mean ± std")
    args = ap.parse_args()

    rows = collections.defaultdict(list)
    for dataset, exp_tag, label, m in discover(args.root):
        if args.dataset in (None, dataset):
            rows[dataset].append((exp_tag, label, m))

    for dataset in sorted(rows):
        print(f"\n### {dataset}")
        print(f"{'exp_tag':12s} {'run':64s} {'Micro':>11s} {'Macro':>11s} {'Example':>11s}")
        groups = collections.defaultdict(list)
        for exp_tag, label, m in rows[dataset]:
            mt = _SEED_RE.match(exp_tag) if args.seeds else None
            groups[(mt.group(1) + "*" if mt else exp_tag, label)].append(m)
        for (tag, label), ms in sorted(groups.items()):
            def agg(k):
                vals = [m[k] for m in ms]
                return (f"{vals[0]:.2f}" if len(vals) == 1
                        else f"{statistics.mean(vals):.2f}±{statistics.stdev(vals):.2f}")
            n = f"   (n={len(ms)})" if len(ms) > 1 else ""
            print(f"{tag:12s} {label[:64]:64s} {agg('micro'):>11s} {agg('macro'):>11s} {agg('example'):>11s}{n}")
    if not rows:
        print(f"(no scored runs under {args.root})")


if __name__ == "__main__":
    main()
