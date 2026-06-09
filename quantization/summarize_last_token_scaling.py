#!/usr/bin/env python3
import glob
import json
import os
import re


RESULT_DIR = "./quantization/results/last_token_output_scaling"


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def parse_name(path):
    name = os.path.basename(path)

    # examples:
    # compute_only_full_logits_b1_s128.json
    # server_realistic_last_logits_b1_s128.json

    pattern = r"^(compute_only|server_realistic)_(full_logits|last_logits)_b(\d+)_s(\d+)\.json$"
    m = re.match(pattern, name)
    if not m:
        return None

    mode = m.group(1)
    output_mode = m.group(2)
    batch_size = int(m.group(3))
    seq_len = int(m.group(4))

    return mode, output_mode, batch_size, seq_len


def main():
    rows = []

    for path in glob.glob(os.path.join(RESULT_DIR, "*.json")):
        parsed = parse_name(path)
        if parsed is None:
            continue

        mode, output_mode, batch_size, seq_len = parsed
        data = load_json(path)

        rows.append({
            "mode": mode,
            "output_mode": output_mode,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "avg_latency_ms": data["avg_latency_ms"],
            "min_latency_ms": data["min_latency_ms"],
            "max_latency_ms": data["max_latency_ms"],
            "throughput_samples_per_sec": data["throughput_samples_per_sec"],
        })

    rows.sort(key=lambda x: (x["mode"], x["seq_len"], x["output_mode"]))

    print("")
    print("mode,output_mode,batch_size,seq_len,avg_latency_ms,min_latency_ms,max_latency_ms,throughput_samples_per_sec")

    for r in rows:
        print(
            f"{r['mode']},"
            f"{r['output_mode']},"
            f"{r['batch_size']},"
            f"{r['seq_len']},"
            f"{r['avg_latency_ms']:.6f},"
            f"{r['min_latency_ms']:.6f},"
            f"{r['max_latency_ms']:.6f},"
            f"{r['throughput_samples_per_sec']:.6f}"
        )


if __name__ == "__main__":
    main()

