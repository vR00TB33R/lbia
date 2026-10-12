#!/usr/bin/env python3
"""Summarize bench-api.py JSONL results."""

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def valid_seconds(value):
    """Return a finite, nonnegative duration, or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return float(value)


def percentile95(values):
    """Nearest-rank p95, matching bench-api.py."""
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def new_group():
    return {
        "requests": 0,
        "successes": 0,
        "errors": 0,
        "latencies": [],
        "missing_latency": 0,
        "tool_passes": 0,
        "tool_checks": 0,
    }


def find_files(inputs):
    found = set()

    for name in inputs:
        path = Path(name)

        if path.is_dir():
            found.update(p.resolve() for p in path.glob("*.jsonl"))
        elif path.is_file() and path.suffix == ".jsonl":
            found.add(path.resolve())
        else:
            raise ValueError(
                f"Expected a directory or .jsonl file: {name}"
            )

    if not found:
        raise ValueError("No .jsonl files found.")

    return sorted(found)


def print_table(headers, rows):
    widths = [
        max(len(str(row[i])) for row in [headers] + rows)
        for i in range(len(headers))
    ]

    def format_row(row):
        return "  ".join(
            str(value).ljust(widths[i])
            for i, value in enumerate(row)
        )

    print(format_row(headers))
    print("  ".join("-" * width for width in widths))

    for row in rows:
        print(format_row(row))


def main():
    parser = argparse.ArgumentParser(
        description="Summarize bench-api.py JSONL results."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Result directories or individual .jsonl files",
    )
    parser.add_argument(
        "--by-case",
        action="store_true",
        help="Show a separate row for each case",
    )
    args = parser.parse_args()

    try:
        files = find_files(args.paths)
    except ValueError as exc:
        parser.error(str(exc))

    groups = defaultdict(new_group)
    skipped = 0

    for path in files:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)

                    if not isinstance(record, dict):
                        raise ValueError("record must be a JSON object")

                    # Distinguish benchmark records from unrelated JSON.
                    if "response" not in record and "error" not in record:
                        raise ValueError("missing response and error fields")

                    candidate = str(
                        record.get("candidate") or path.stem
                    )
                    endpoint = str(
                        record.get("endpoint") or "unknown"
                    )

                    key = (candidate, endpoint)

                    if args.by_case:
                        key += (str(record.get("case") or "unknown"),)

                except (json.JSONDecodeError, ValueError) as exc:
                    skipped += 1
                    print(
                        f"WARNING: {path.name}:{line_number}: {exc}",
                        file=sys.stderr,
                    )
                    continue

                group = groups[key]
                group["requests"] += 1

                # Failed-request durations are intentionally excluded
                # from successful-request latency statistics.
                if "error" in record:
                    group["errors"] += 1
                    continue

                group["successes"] += 1
                seconds = valid_seconds(record.get("seconds"))

                if seconds is None:
                    group["missing_latency"] += 1
                else:
                    group["latencies"].append(seconds)

                # Only explicitly recorded boolean checks are scored.
                tool_pass = record.get("tool_pass")
                if isinstance(tool_pass, bool):
                    group["tool_checks"] += 1
                    group["tool_passes"] += int(tool_pass)

    if not groups:
        print("No valid benchmark records found.", file=sys.stderr)
        return 1

    headers = ["Candidate", "Endpoint"]
    if args.by_case:
        headers.append("Case")

    headers += [
        "Requests",
        "OK",
        "Errors",
        "Timed",
        "Median(s)",
        "P95(s)",
        "Mean(s)",
        "Tool checks",
    ]

    rows = []

    for key, group in sorted(groups.items()):
        values = group["latencies"]

        if values:
            median = f"{statistics.median(values):.3f}"
            p95 = f"{percentile95(values):.3f}"
            mean = f"{statistics.mean(values):.3f}"
        else:
            median = p95 = mean = "-"

        checks = group["tool_checks"]
        if checks:
            passes = group["tool_passes"]
            tool_result = (
                f"{passes}/{checks} ({100 * passes / checks:.1f}%)"
            )
        else:
            tool_result = "-"

        rows.append(
            list(key)
            + [
                group["requests"],
                group["successes"],
                group["errors"],
                len(values),
                median,
                p95,
                mean,
                tool_result,
            ]
        )

    print_table(headers, rows)

    total_requests = sum(g["requests"] for g in groups.values())
    total_errors = sum(g["errors"] for g in groups.values())
    missing_latency = sum(
        g["missing_latency"] for g in groups.values()
    )

    print(
        f"\nFiles: {len(files)} | "
        f"Requests: {total_requests} | "
        f"Request errors: {total_errors} | "
        f"Skipped records: {skipped}"
    )
    print("Latency statistics include successful requests only.")

    if missing_latency:
        print(
            f"WARNING: {missing_latency} successful records had "
            "missing or invalid seconds."
        )

    print(
        "Tool checks summarize recorded tool_pass values; "
        "they are not a full agent-success score."
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())