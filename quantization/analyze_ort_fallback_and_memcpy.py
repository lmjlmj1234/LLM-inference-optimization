import json
import glob
import collections
import os
import sys

# Usage:
#   python3 analyze_ort_fallback_and_memcpy.py
#   python3 analyze_ort_fallback_and_memcpy.py '*MIXED*decode*.json'
#   python3 analyze_ort_fallback_and_memcpy.py 'ort_profile_*decode*.json'

pattern = sys.argv[1] if len(sys.argv) >= 2 else "ort_profile_*.json"
paths = sorted(glob.glob(pattern))

if not paths:
    print(f"No profile json found for pattern: {pattern}")
    raise SystemExit(0)

def get_provider(args):
    for k in [
        "provider",
        "execution_provider",
        "op_provider",
        "kernel_provider",
    ]:
        if k in args:
            return args[k]
    return "UNKNOWN"

def as_float(x):
    try:
        return float(x)
    except Exception:
        return 0.0

for path in paths:
    print("=" * 120)
    print(path)

    with open(path, "r") as f:
        events = json.load(f)

    provider_dur = collections.Counter()
    provider_count = collections.Counter()
    op_count = collections.Counter()

    memcpy_events = []
    cpu_events = []
    all_nodes = []

    for e in events:
        cat = e.get("cat", "")
        name = e.get("name", "")
        dur = as_float(e.get("dur", 0.0))
        args = e.get("args", {}) or {}

        lower_name = str(name).lower()
        try:
            lower_args = json.dumps(args).lower()
        except Exception:
            lower_args = str(args).lower()

        is_memcpy = ("memcpy" in lower_name) or ("memcpy" in lower_args)
        if is_memcpy:
            memcpy_events.append((dur, name, args))

        if cat == "Node":
            provider = get_provider(args)
            op_name = args.get("op_name") or args.get("op") or args.get("op_name ") or "UNKNOWN_OP"

            provider_dur[provider] += dur
            provider_count[provider] += 1
            op_count[op_name] += 1

            all_nodes.append((dur, provider, op_name, name, args))

            if "CPU" in str(provider):
                cpu_events.append((dur, provider, op_name, name, args))

    print("\n[Provider duration]")
    if provider_dur:
        for provider, dur in provider_dur.most_common():
            print(f"  {provider:40s} count={provider_count[provider]:6d} dur={dur/1000.0:10.3f} ms")
    else:
        print("  No Node events found")

    print("\n[Op count top20]")
    for op, cnt in op_count.most_common(20):
        print(f"  {op:30s} {cnt}")

    print("\n[Memcpy events]")
    print("  count:", len(memcpy_events))
    for dur, name, args in sorted(memcpy_events, key=lambda x: x[0], reverse=True)[:30]:
        print(f"  dur={dur/1000.0:10.3f} ms name={name}")

    print("\n[CPU provider nodes]")
    print("  count:", len(cpu_events))
    for dur, provider, op_name, name, args in sorted(cpu_events, key=lambda x: x[0], reverse=True)[:30]:
        print(f"  dur={dur/1000.0:10.3f} ms provider={provider:30s} op={op_name:20s} name={name}")

    print("\n[Top all nodes]")
    for dur, provider, op_name, name, args in sorted(all_nodes, key=lambda x: x[0], reverse=True)[:30]:
        print(f"  dur={dur/1000.0:10.3f} ms provider={provider:30s} op={op_name:20s} name={name}")

    print("\n[Summary]")
    print(f"  total Node events: {len(all_nodes)}")
    print(f"  CPU provider nodes: {len(cpu_events)}")
    print(f"  Memcpy events: {len(memcpy_events)}")

    if cpu_events:
        print("  CPU fallback: YES or expected CPU session")
    else:
        print("  CPU fallback: no CPU provider node found")

    if memcpy_events:
        print("  Memcpy: profile-visible memcpy events found")
    else:
        print("  Memcpy: no profile-visible memcpy events found")
