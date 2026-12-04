"""Score the unchanged primary prompt twice on its three repeat projects."""
import csv
import json
from statistics import mean

from run_llm import (HERE, ORIGINAL_LEDGER_SHA256, ROBUST, file_hash,
                     finished, history, load_inputs, parse, read_rows, request)


def read_run(events, row):
    if not finished(events, row, "primary"):
        raise ValueError("Incomplete primary judgment")
    body = request(row, "primary")
    sent = [e for e in events if e["event"] == "request"]
    if not sent or any(e["request"] != body for e in sent):
        raise ValueError("Model settings, candidate display order or prompt text differ")
    result = events[-1]
    judged = set()
    if result["event"] == "valid":
        judged = {c["id"] for c in parse(result["response"])["candidates"] if c["is_link"]}
    threads = {cli_event["thread_id"] for e in events for cli_event in e.get("events", [])
               if cli_event["type"] == "thread.started"}
    if result["event"] == "valid" and not threads:
        raise ValueError("Missing CLI thread provenance")
    return judged, threads, sent[0]["timestamp"], result["timestamp"]


def main():
    ledger = HERE/"raw/requests-responses.jsonl"
    if file_hash(ledger) != ORIGINAL_LEDGER_SHA256:
        raise ValueError("Original ledger checksum mismatch")
    original, repeated = history(ledger), history(HERE/"raw/repeat-primary.jsonl")
    labels_path = HERE/"inputs/evaluation.jsonl"
    manifest = json.loads((HERE/"inputs/manifest.json").read_text())
    assert file_hash(labels_path) == manifest["artifacts"][labels_path.name]
    labels = {(r["project"], r["query_id"]): r for r in read_rows(labels_path)}
    primary = {(r["project"], r["query_id"], "primary"): r for r in load_inputs() if r["project"] in ROBUST}
    if len(primary) != 242 or set(primary) != set(repeated):
        raise ValueError("A complete second run of the same 242 queries is required")
    paired = {p: [] for p in ROBUST}
    for key, row in primary.items():
        first, first_threads, _, first_end = read_run(original[key], row)
        second, second_threads, second_start, _ = read_run(repeated[key], row)
        if first_threads & second_threads or second_start <= first_end:
            raise ValueError("Judgments must come from independent, consecutive runs")
        gold = labels[key[:2]]
        truth = set(gold["correct"])
        def f1(selected):
            return 2*len(selected & truth)/max(1, len(selected) + gold["gold_count"])
        paired[row["project"]].append((f1(first), f1(second), first != second))
    with (HERE/"results/conditions.csv").open() as f:
        baseline = {r["project"]: float(r["f1"]) for r in csv.DictReader(f) if r["condition"] == "C4"}
    rows = []
    for p in ("albergate", "Maven", "Seam2"):
        pairs = paired[p]
        first, second, changed = zip(*pairs)
        a, b = mean(first), mean(second)
        assert abs(a-baseline[p]) < 1e-12 and len(pairs) == manifest["projects"][p]["queries"]
        rows.append(dict(project=p, queries=len(pairs), first_c4_f1=a, repeat_c4_f1=b,
                         delta=b-a, changed_link_sets=sum(changed)))
    path = HERE/"results/primary-repeat.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
    for r in rows:
        print(r["project"], r["queries"], f'{r["first_c4_f1"]:.6f}', f'{r["repeat_c4_f1"]:.6f}',
              f'{r["delta"]:+.6f}', flush=True)


if __name__ == "__main__":
    main()

