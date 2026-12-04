"""Project-weighted coverage of the depth allocations at mean depth five.

Reads fixed-rankings/assignment.csv (prefix hits summed over queries per project
and scorer) and the aligned link counts in ../benchmarks/projects.csv, and
writes fixed-rankings/coverage.csv. For each scorer it compares score-based
allocation with uniform Top-5 on the share of each project's aligned reference
links that the selected prefixes contain, weighting the thirteen class projects
equally. The paired test enumerates all 2^13 sign assignments of the project
differences (two-sided).

Usage, from this directory:
    python coverage.py
"""
import csv
import itertools
import pathlib
import statistics

HERE = pathlib.Path(__file__).resolve().parent
INVENTORY = HERE.parent / "benchmarks" / "projects.csv"
ASSIGNMENT = HERE / "fixed-rankings" / "assignment.csv"
OUTPUT = HERE / "fixed-rankings" / "coverage.csv"


def aligned_links():
    with INVENTORY.open(encoding="utf-8", newline="") as stream:
        links = {r["project"]: int(r["aligned_reference_links"])
                 for r in csv.DictReader(stream) if r["evaluation"] == "main"}
    if len(links) != 13:
        raise SystemExit(f"expected 13 class projects in {INVENTORY}, found {len(links)}")
    return links


def sign_flip_p(diffs):
    observed = abs(sum(diffs))
    hits = 0
    for signs in itertools.product((1, -1), repeat=len(diffs)):
        if abs(sum(s * d for s, d in zip(signs, diffs))) >= observed - 1e-12:
            hits += 1
    return hits / 2 ** len(diffs)


def main():
    links = aligned_links()
    rows = [r for r in csv.DictReader(ASSIGNMENT.open()) if r["project"] in links]
    out = []
    for scorer in sorted({r["scorer"] for r in rows}):
        group = [r for r in rows if r["scorer"] == scorer]
        if len(group) != 13:
            raise SystemExit(f"{scorer}: expected 13 projects, found {len(group)}")
        share = {
            key: [float(r[key]) / links[r["project"]] for r in group]
            for key in ("score_hits", "uniform_hits", "shuffled_hits")
        }
        diffs = [s - u for s, u in zip(share["score_hits"], share["uniform_hits"])]
        out.append({
            "scorer": scorer,
            "pooled_score_hits": sum(float(r["score_hits"]) for r in group),
            "pooled_uniform_hits": sum(float(r["uniform_hits"]) for r in group),
            "pooled_reassigned_hits": sum(float(r["shuffled_hits"]) for r in group),
            "share_score": statistics.mean(share["score_hits"]),
            "share_uniform": statistics.mean(share["uniform_hits"]),
            "share_reassigned": statistics.mean(share["shuffled_hits"]),
            "delta_score_minus_uniform": statistics.mean(diffs),
            "wins": sum(d > 1e-12 for d in diffs),
            "ties": sum(abs(d) <= 1e-12 for d in diffs),
            "losses": sum(d < -1e-12 for d in diffs),
            "p_exact_two_sided": sign_flip_p(diffs),
        })
    with OUTPUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    for row in out:
        print(row)


if __name__ == "__main__":
    main()
