#!/usr/bin/env python3
"""What the model wrote when a reply came back with neither text nor a tool call.

Reads an agentic-suite output dir run with CAPTURE_EMPTY=1: the router's empty_replies.jsonl (each empty reply, with
its request id) and the servers' request_logs/ (the raw generated text of every request, before the reasoning and
tool-call parsers). Joins them by request id and sorts each empty reply by what its raw text holds.

usage: python benchmark/agentic/empty_replies.py <out_dir> [--show N]
"""

import argparse
import collections
import glob
import json
import os
import re


def classify(raw):
    if raw is None:
        return "raw text not found in request_logs"
    if "</think>" not in raw:
        return "reasoning never closed (all output went to reasoning)"
    after = raw.split("</think>", 1)[1]
    if not after.strip():
        return "nothing after the reasoning"
    if "<tool_call>" in after or "<function=" in after:
        body = after.split("<tool_call>", 1)[-1]
        if re.search(r'^\s*\{\s*"name"', body):
            return "tool call written as JSON (parser expects <function=...> XML)"
        if re.search(r"<function=[^>\s]+>", body):
            return "XML tool call the parser could not read"
        return "garbled tool call"
    return "other"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("out_dir")
    ap.add_argument("--show", type=int, default=2, help="examples to print per kind")
    a = ap.parse_args()

    cap = os.path.join(a.out_dir, "empty_replies.jsonl")
    empties = [json.loads(line) for line in open(cap) if line.strip()]
    want = {e["response"].get("id") for e in empties}

    raw = {}  # request id -> raw generated text
    for f in glob.glob(os.path.join(a.out_dir, "request_logs", "**", "*.log*"), recursive=True):
        for line in open(f, errors="replace"):
            if '"request.finished"' not in line:
                continue
            try:
                d = json.loads(line[line.index("{") :])
            except Exception:
                continue
            rid = d.get("rid")
            if isinstance(rid, list):
                rid = rid[0] if rid else None
            if rid in want:
                out = d.get("out") or {}
                raw[rid] = out.get("text") if isinstance(out, dict) else None

    kinds = collections.defaultdict(list)
    for e in empties:
        rid = e["response"].get("id")
        kinds[classify(raw.get(rid))].append((e, raw.get(rid)))

    print(
        f"{len(empties)} empty replies; raw text found for {sum(1 for e in empties if e['response'].get('id') in raw)}"
    )
    for k, v in sorted(kinds.items(), key=lambda kv: -len(kv[1])):
        print(f"\n== {k}: {len(v)}")
        for e, r in v[: a.show]:
            ch = e["response"]["choices"][0]
            print(
                f"  id={e['response'].get('id')} finish={ch.get('finish_reason')} usage={e['response'].get('usage')}"
            )
            if r is not None:
                tail = r.split("</think>", 1)[1] if "</think>" in r else r
                print(
                    "  raw after reasoning (last 600 chars):",
                    json.dumps(tail[-600:], ensure_ascii=False),
                )
            else:
                rc = (ch.get("message") or {}).get("reasoning_content") or ""
                print("  reasoning (last 400 chars):", json.dumps(rc[-400:], ensure_ascii=False))


if __name__ == "__main__":
    main()
