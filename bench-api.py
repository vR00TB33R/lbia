#!/usr/bin/env python3

import argparse
import copy
import json
import math
import pathlib
import random
import statistics
import time
import urllib.request


def post(base, endpoint, body):
    request = urllib.request.Request(
        base.rstrip("/") + endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)


def tool_score(response, expected):
    message = response["choices"][0]["message"]
    calls = message.get("tool_calls") or []

    if expected is None:
        return len(calls) == 0

    if len(calls) != 1:
        return False

    function = calls[0]["function"]
    arguments = function["arguments"]

    if isinstance(arguments, str):
        arguments = json.loads(arguments)

    return (
        function["name"] == expected["name"]
        and arguments == expected["arguments"]
    )


parser = argparse.ArgumentParser()
parser.add_argument("--base", required=True)
parser.add_argument("--model", required=True, help="Server API model ID")
parser.add_argument("--label", required=True, help="Full candidate identity")
parser.add_argument("--cases", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--repeats", type=int, default=3)
args = parser.parse_args()

if args.repeats < 1:
    parser.error("--repeats must be at least 1")

cases = [
    json.loads(line)
    for line in pathlib.Path(args.cases).read_text().splitlines()
    if line.strip()
]

if not cases:
    parser.error("The case file is empty")

output = pathlib.Path(args.out)
output.parent.mkdir(parents=True, exist_ok=True)

# Warmup request; excluded from recorded measurements.
warmup = copy.deepcopy(cases[0]["request"])
warmup["model"] = args.model
warmup["stream"] = False
post(args.base, cases[0]["endpoint"], warmup)

jobs = [
    (case, repeat)
    for repeat in range(args.repeats)
    for case in cases
]
random.Random(42).shuffle(jobs)

latencies = []
errors = 0
scored = []

with output.open("w", encoding="utf-8") as file:
    for case, repeat in jobs:
        body = copy.deepcopy(case["request"])
        body["model"] = args.model
        body["stream"] = False

        if case["endpoint"] != "/v1/embeddings":
            body["seed"] = 42 + repeat

        started = time.perf_counter()
        record = {
            "candidate": args.label,
            "model": args.model,
            "case": case["id"],
            "repeat": repeat,
            "endpoint": case["endpoint"],
            "request": body,
        }

        try:
            response = post(args.base, case["endpoint"], body)
            elapsed = time.perf_counter() - started
            record["seconds"] = elapsed
            record["response"] = response
            latencies.append(elapsed)

            if "expected_tool" in case:
                try:
                    passed = tool_score(response, case["expected_tool"])
                except (KeyError, TypeError, ValueError):
                    passed = False

                record["tool_pass"] = passed
                scored.append(passed)

        except Exception as exc:
            record["seconds"] = time.perf_counter() - started
            record["error"] = str(exc)
            errors += 1

        file.write(json.dumps(record, ensure_ascii=False) + "\n")
        file.flush()

print(f"Saved: {output}")
print(f"Requests: {len(jobs)}, request errors: {errors}")

if latencies:
    ordered = sorted(latencies)
    p95 = ordered[math.ceil(0.95 * len(ordered)) - 1]
    print(
        f"Successful-request latency: "
        f"median={statistics.median(ordered):.3f}s, "
        f"p95={p95:.3f}s"
    )

if scored:
    print(f"Tool checks: {sum(scored)}/{len(scored)} passed")
