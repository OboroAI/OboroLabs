"""Verify and summarize the historical ThunderLLM tables offline."""
import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FLAGS = ("status", "complete", "qualified", "runtime_qualification", "prime_sample_excluded")


def load_tables(directory=ROOT):
    catalog = json.loads((directory / "catalog.json").read_text(encoding="utf-8"))
    paths = {p.stem: p for p in (directory / "data").glob("*.csv")}
    if catalog.keys() != paths.keys():
        raise ValueError("catalog and CSV names differ")
    tables = {}
    for key, record in catalog.items():
        payload = paths[key].read_bytes()
        if hashlib.sha256(payload).hexdigest() != record["sha256"]:
            raise ValueError(f"{key}: digest mismatch")
        reader = csv.DictReader(io.StringIO(payload.decode("ascii")), strict=True)
        fields = reader.fieldnames
        if not fields or len(fields) != len(set(fields)):
            raise ValueError(f"{key}: invalid header")
        rows = list(reader)
        if not rows or len(rows) != record["rows"]:
            raise ValueError(f"{key}: row count mismatch")
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f"{key}: irregular row")
        tables[key] = rows
    return catalog, tables


def summarize(rows, metric, reference=None, group=(), filters=()):
    """Group a metric or a paired percentage change, retaining qualification flags."""
    fields = rows[0].keys()
    groups = list(dict.fromkeys([*group, *(f for f in FLAGS if f in fields)]))
    columns = [*groups, metric, *(f for f, _ in filters)]
    if reference:
        columns.append(reference)
    for field in columns:
        if field not in fields:
            raise ValueError(f"unknown column {field}")
    buckets = defaultdict(list)
    for row in rows:
        if any(row[f] != v for f, v in filters):
            continue
        bucket = buckets[tuple(row[f] for f in groups)]
        if not row[metric] or (reference and not row[reference]):
            bucket.append(None)
            continue
        value = float(row[metric])
        if reference:
            base = float(row[reference])
            if not base or not math.isfinite(base):
                raise ValueError("reference must be finite and nonzero")
            value = 100 * (value / base - 1)
        if not math.isfinite(value):
            raise ValueError("nonfinite value")
        bucket.append(value)
    if not buckets:
        raise ValueError("no matching rows")
    results = []
    for key, entries in sorted(buckets.items()):
        values = [v for v in entries if v is not None]
        stats = (statistics.median(values), min(values), max(values)) if values else (None,) * 3
        results.append((*key, len(values), len(entries) - len(values), *stats))
    return [*groups, "n_values", "missing", "median", "min", "max"], results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", nargs="?", help="omit to list and verify all tables")
    parser.add_argument("metric", nargs="?", help="omit to print the selected table")
    parser.add_argument("--reference", help="report 100 * (metric / reference - 1) per row")
    parser.add_argument("--group", action="append", default=[], metavar="COLUMN")
    parser.add_argument("--where", action="append", default=[], metavar="COLUMN=VALUE")
    args = parser.parse_args()
    if not args.metric and (args.reference or args.group or args.where):
        parser.error("grouping, filters and comparisons require a metric")
    conditions = []
    for term in args.where:
        if "=" not in term:
            parser.error("--where requires COLUMN=VALUE")
        conditions.append(term.split("=", 1))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    try:
        catalog, tables = load_tables()
        if not args.table:
            writer.writerow(["study", "table", "rows"])
            writer.writerows((item["study"], name, item["rows"]) for name, item in catalog.items())
        elif args.table not in tables:
            parser.error(f"unknown table {args.table}")
        elif args.metric:
            header, results = summarize(
                tables[args.table], args.metric, args.reference, args.group, conditions
            )
            writer.writerow(header)
            writer.writerows(results)
        else:
            rows = tables[args.table]
            writer.writerow(rows[0].keys())
            writer.writerows(row.values() for row in rows)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
