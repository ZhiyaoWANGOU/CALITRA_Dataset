"""Rebuild CALITRA's jEdit 4.3 issue-to-file reference set from its two upstream inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import javalang


def index_sources(source_root):
    """Index every top-level Java type, including secondary types in a file."""
    owners = {}
    bodies = {}
    for path in sorted(source_root.rglob("*.java")):
        file_id = path.relative_to(source_root).as_posix()
        text = path.read_text(encoding="latin-1")
        tree = javalang.parse.parse(text)
        package = tree.package.name + "." if tree.package else ""
        for declaration in tree.types:
            name = package + declaration.name
            if name in owners:
                raise ValueError(f"Ambiguous top-level type {name}: {owners[name]} and {file_id}")
            owners[name] = file_id
        bodies[file_id] = "".join(text.split())
    return owners, bodies


def containing_file(signature, owners):
    declaring_type = signature.split("(", 1)[0].rsplit(".", 1)[0]
    # Nested types can be qualified with either a dot or a dollar sign.
    while declaring_type not in owners:
        end = max(declaring_type.rfind("."), declaring_type.rfind("$"))
        if end < 0:
            raise ValueError(f"No source file contains the type declaring {signature}")
        declaring_type = declaring_type[:end]
    return owners[declaring_type]


def rebuild(benchmark, source_root):
    owners, source_bodies = index_sources(source_root)
    signatures = (benchmark / "Corpus-jEdit4.3.mapping").read_text(encoding="utf-8").splitlines()
    bodies = (benchmark / "Corpus-jEdit4.3.corpusRaw").read_text(encoding="latin-1").splitlines()
    if len(signatures) != len(bodies) or len(signatures) != 6413:
        raise ValueError("Expected 6,413 corresponding method signatures and bodies")
    candidates = set()
    for signature, body in zip(signatures, bodies):
        file_id = containing_file(signature, owners)
        if "".join(body.split()) not in source_bodies[file_id]:
            raise ValueError(f"Method body does not match {file_id}: {signature}")
        candidates.add(file_id)

    queries = sorted((benchmark / "ListOfQueryIDs.txt").read_text(encoding="utf-8").splitlines())
    method_link_count = 0
    links = []
    for issue in queries:
        lines = (benchmark / "GoldSets" / issue).read_text(encoding="utf-8").splitlines()
        methods = [line.strip() for line in lines if line.strip()]
        files = {containing_file(signature, owners) for signature in methods}
        if not files <= candidates:
            raise ValueError(f"Issue {issue} references a file outside the method corpus")
        links.append(sorted(files))
        method_link_count += len(methods)

    reference = dict(requirement_names=queries, code_names=sorted(candidates), links=links,
                     policy="Union of published relevant methods by containing source file; no query filtering.")
    return reference, method_link_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path, help="TraceLab-CDK dataset directory named jEdit4.3")
    parser.add_argument("source", type=Path, help="jEdit/ root extracted from jedit4.3source.tar.bz2")
    parser.add_argument("output", type=Path, help="Destination JSON file")
    args = parser.parse_args()
    reference, method_links = rebuild(args.benchmark, args.source)
    payload = (json.dumps(reference, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    inventory = Path(__file__).resolve().parents[1] / "projects.csv"
    with inventory.open(encoding="utf-8", newline="") as stream:
        expected = next(row for row in csv.DictReader(stream) if row["project"] == "jEdit 4.3")
    if digest != expected["reference_sha256"] or method_links != 748:
        raise ValueError(f"Result differs from the benchmark: {method_links} method links, SHA-256 {digest}")
    args.output.write_bytes(payload)
    pairs = sum(len(files) for files in reference["links"])
    print(f"{len(reference['requirement_names'])} issues, {len(reference['code_names'])} files, "
          f"{method_links} method links, {pairs} issue-file pairs; SHA-256 {digest}")


if __name__ == "__main__":
    main()
