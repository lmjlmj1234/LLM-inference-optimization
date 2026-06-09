import argparse
import os

import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True, help="input benchmark csv")
    parser.add_argument("--outdir", type=str, required=True, help="output figure directory")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.csv)

    # 统一排序
    df = df.sort_values(["batch", "seq_len"]).reset_index(drop=True)

    # 1) 每个 batch 一张 latency 图
    for batch in sorted(df["batch"].unique()):
        sub = df[df["batch"] == batch].sort_values("seq_len")

        plt.figure(figsize=(7, 5))
        plt.plot(sub["seq_len"], sub["no_cache_decode_s"] * 1000, marker="o", label="no cache")
        plt.plot(sub["seq_len"], sub["v1_cache_decode_s"] * 1000, marker="o", label="kv cache v1")
        plt.plot(sub["seq_len"], sub["v2_cache_decode_s"] * 1000, marker="o", label="kv cache v2")

        plt.xlabel("Sequence Length")
        plt.ylabel("Decode Latency (ms)")
        plt.title(f"Latency vs Seq Len (batch={batch})")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        out = os.path.join(args.outdir, f"latency_batch{batch}.png")
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"saved: {out}")

    # 2) 每个 batch 一张 throughput 图
    for batch in sorted(df["batch"].unique()):
        sub = df[df["batch"] == batch].sort_values("seq_len")

        plt.figure(figsize=(7, 5))
        plt.plot(sub["seq_len"], sub["no_cache_tokens_s"], marker="o", label="no cache")
        plt.plot(sub["seq_len"], sub["v1_cache_tokens_s"], marker="o", label="kv cache v1")
        plt.plot(sub["seq_len"], sub["v2_cache_tokens_s"], marker="o", label="kv cache v2")

        plt.xlabel("Sequence Length")
        plt.ylabel("Throughput (tokens/s)")
        plt.title(f"Throughput vs Seq Len (batch={batch})")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        out = os.path.join(args.outdir, f"throughput_batch{batch}.png")
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"saved: {out}")

    # 3) 每个 batch 一张 speedup 图
    for batch in sorted(df["batch"].unique()):
        sub = df[df["batch"] == batch].sort_values("seq_len")

        plt.figure(figsize=(7, 5))
        plt.plot(sub["seq_len"], sub["v1_speedup_vs_no_cache"], marker="o", label="v1 vs no-cache")
        plt.plot(sub["seq_len"], sub["v2_speedup_vs_no_cache"], marker="o", label="v2 vs no-cache")
        plt.plot(sub["seq_len"], sub["v2_speedup_vs_v1"], marker="o", label="v2 vs v1")

        plt.axhline(1.0, linestyle="--", color="gray", linewidth=1)
        plt.xlabel("Sequence Length")
        plt.ylabel("Speedup")
        plt.title(f"Speedup vs Seq Len (batch={batch})")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        out = os.path.join(args.outdir, f"speedup_batch{batch}.png")
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"saved: {out}")

    # 4) 汇总图：v2 vs v1，不同 batch 放在同一张图
    plt.figure(figsize=(7, 5))
    for batch in sorted(df["batch"].unique()):
        sub = df[df["batch"] == batch].sort_values("seq_len")
        plt.plot(sub["seq_len"], sub["v2_speedup_vs_v1"], marker="o", label=f"batch={batch}")

    plt.axhline(1.0, linestyle="--", color="gray", linewidth=1)
    plt.xlabel("Sequence Length")
    plt.ylabel("Speedup (v2 / v1)")
    plt.title("V2 Speedup over V1")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    out = os.path.join(args.outdir, "v2_vs_v1_summary.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"saved: {out}")

    # 5) 简单打印结论表
    print("\n=== Summary Table ===")
    cols = [
        "dtype", "batch", "seq_len", "new_tokens",
        "no_cache_decode_s", "v1_cache_decode_s", "v2_cache_decode_s",
        "v1_speedup_vs_no_cache", "v2_speedup_vs_no_cache", "v2_speedup_vs_v1",
    ]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
