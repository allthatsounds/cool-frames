"""
Compare benchmark runs of two versions of cool_frames made on one machine.

Usage::

    python benchmarks/compare_runs.py --base base1.json base2.json \\
        --new new1.json new2.json [--threshold 15]

Each file is a ``--benchmark-json`` result. A benchmark's time is the fastest
round over all runs of its version: interference can only make a round slower,
so the minimum is the figure least affected by it.

The two versions have to be timed on the same machine. GitHub hands out
runners with different CPUs, and the same commit differs by more than a factor
of two between them.

Prints a table. Each benchmark slower than the threshold also gets a GitHub
``::warning::`` line. The exit code is always 0.
"""

import argparse
import json


def fastest(paths):
    """Fastest round in seconds per benchmark, over all the given result files."""
    best = {}
    for path in paths:
        with open(path) as f:
            for bench in json.load(f)["benchmarks"]:
                name, t = bench["fullname"], bench["stats"]["min"]
                best[name] = min(t, best.get(name, t))
    return best


def main():
    parser = argparse.ArgumentParser(description="Compare two versions' benchmark runs.")
    parser.add_argument("--base", nargs="+", required=True)
    parser.add_argument("--new", nargs="+", required=True)
    parser.add_argument("--threshold", type=float, default=15.0, help="slowdown in percent")
    args = parser.parse_args()

    base, new = fastest(args.base), fastest(args.new)
    print(f"{'base':>12} {'new':>12} {'change':>8}  benchmark")
    for name in sorted(base.keys() | new.keys()):
        if name not in base or name not in new:
            print(
                f"{'':>12} {'':>12} {'':>8}  {name} (only in {'new' if name in new else 'base'})"
            )
            continue
        change = 100 * (new[name] / base[name] - 1)
        print(f"{1e3 * base[name]:>9.3f} ms {1e3 * new[name]:>9.3f} ms {change:>+7.1f}%  {name}")
        if change > args.threshold:
            print(f"::warning::{name} is {change:.0f}% slower than the base branch")


if __name__ == "__main__":
    main()
