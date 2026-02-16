"""
OneLaunchLM — Benchmark Utilities
Timing, throughput measurement, and chart generation.
"""

import time
import torch
import numpy as np


def get_gpu_info():
    """Detect GPU and print specs."""
    if not torch.cuda.is_available():
        print("WARNING: No CUDA GPU detected!")
        return None

    props = torch.cuda.get_device_properties(0)
    info = {
        "name": props.name,
        "sm_count": props.multi_processor_count,
        "total_memory_gb": props.total_mem / (1024**3),
        "compute_capability": f"{props.major}.{props.minor}",
        "arch": f"sm_{props.major}{props.minor}",
    }

    # Estimated peak memory bandwidth (GB/s)
    bandwidth_map = {
        "Tesla T4": 320,
        "NVIDIA T4": 320,
        "Tesla V100": 900,
        "NVIDIA A100": 1555,
        "A100-SXM4-40GB": 1555,
        "A100-SXM4-80GB": 2039,
        "A100-PCIE-40GB": 1555,
    }

    # Try to match GPU name
    info["bandwidth_gb_s"] = 320  # default to T4
    for key, bw in bandwidth_map.items():
        if key.lower() in props.name.lower():
            info["bandwidth_gb_s"] = bw
            break

    print(f"GPU: {info['name']} | "
          f"{info['total_memory_gb']:.0f}GB VRAM | "
          f"{info['sm_count']} SMs | "
          f"{info['bandwidth_gb_s']} GB/s bandwidth | "
          f"{info['arch']}")

    return info


def measure_hf_baseline(model, tokenizer, prompt, max_new_tokens=256,
                         num_warmup=2, num_runs=3):
    """Measure HuggingFace generate() baseline performance."""
    import torch

    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    # Warmup
    print(f"Warming up ({num_warmup} runs)...")
    for _ in range(num_warmup):
        with torch.no_grad():
            _ = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        torch.cuda.synchronize()

    # Timed runs
    times = []
    generated_text = None
    for i in range(num_runs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        times.append(elapsed)

        if generated_text is None:
            generated_ids = output[0][prompt_len:].cpu().tolist()
            generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
            num_generated = len(generated_ids)

    avg_time = np.mean(times)
    tok_per_sec = num_generated / avg_time

    result = {
        "method": "HuggingFace generate()",
        "prompt": prompt,
        "generated_text": generated_text,
        "num_tokens": num_generated,
        "avg_time_s": avg_time,
        "tok_per_sec": tok_per_sec,
        "times": times,
    }

    print(f"\nBaseline: HuggingFace generate() — {max_new_tokens} tokens")
    print(f"Generated: \"{generated_text[:100]}...\"")
    print(f"Speed: {tok_per_sec:.1f} tok/s | {avg_time:.2f} seconds")

    return result


def measure_cuda_kernel(launch_fn, setup_fn=None, cleanup_fn=None,
                         num_warmup=2, num_runs=5, label="CUDA kernel"):
    """
    Generic CUDA kernel benchmarking.

    Args:
        launch_fn: callable that launches the kernel and returns
                   (num_tokens, generated_ids or None)
        setup_fn: called before each run (e.g., to reset buffers)
        cleanup_fn: called after measurement
        num_warmup: warmup iterations
        num_runs: timed iterations
        label: display label
    """
    # Warmup
    for _ in range(num_warmup):
        if setup_fn:
            setup_fn()
        launch_fn()
        torch.cuda.synchronize()

    # Timed runs
    times = []
    num_tokens = 0
    for i in range(num_runs):
        if setup_fn:
            setup_fn()

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        result = launch_fn()
        end_event.record()
        torch.cuda.synchronize()

        elapsed_ms = start_event.elapsed_time(end_event)
        times.append(elapsed_ms / 1000.0)

        if isinstance(result, tuple):
            num_tokens = result[0]
        elif isinstance(result, int):
            num_tokens = result

    avg_time = np.mean(times)
    tok_per_sec = num_tokens / avg_time if avg_time > 0 else 0

    if cleanup_fn:
        cleanup_fn()

    return {
        "method": label,
        "num_tokens": num_tokens,
        "avg_time_s": avg_time,
        "tok_per_sec": tok_per_sec,
        "times": times,
    }


def compute_bandwidth_utilization(tok_per_sec, model_bytes, gpu_bandwidth_gb_s):
    """
    Compute memory bandwidth utilization.

    For batch-1 inference, each token requires reading all model weights once.
    Utilization = (model_bytes * tok_per_sec) / (bandwidth_bytes_per_sec)
    """
    bytes_per_sec = model_bytes * tok_per_sec
    peak_bytes_per_sec = gpu_bandwidth_gb_s * 1e9
    utilization = bytes_per_sec / peak_bytes_per_sec
    return utilization


def theoretical_max_tok_per_sec(model_bytes, gpu_bandwidth_gb_s):
    """Compute theoretical max tokens/sec (memory bandwidth bound)."""
    return (gpu_bandwidth_gb_s * 1e9) / model_bytes


def print_comparison(results, model_bytes=None, gpu_bandwidth_gb_s=None):
    """Print a comparison table of benchmark results."""
    print("\n" + "=" * 70)
    print(f"{'Method':<35} {'Tokens':<8} {'Time(s)':<10} {'Tok/s':<10} {'Speedup':<8}")
    print("=" * 70)

    baseline_tps = results[0]["tok_per_sec"] if results else 1

    for r in results:
        speedup = r["tok_per_sec"] / baseline_tps if baseline_tps > 0 else 0
        print(f"{r['method']:<35} {r['num_tokens']:<8} "
              f"{r['avg_time_s']:<10.3f} {r['tok_per_sec']:<10.1f} "
              f"{speedup:<8.2f}x")

    if model_bytes and gpu_bandwidth_gb_s:
        print("\n" + "-" * 70)
        theo_max = theoretical_max_tok_per_sec(model_bytes, gpu_bandwidth_gb_s)
        print(f"Theoretical max (bandwidth-bound): {theo_max:.0f} tok/s")
        for r in results:
            util = compute_bandwidth_utilization(
                r["tok_per_sec"], model_bytes, gpu_bandwidth_gb_s
            )
            print(f"  {r['method']:<33} {util*100:.1f}% bandwidth utilization")
    print("=" * 70)


def plot_comparison(results, title="OneLaunchLM Performance", save_path=None):
    """Generate bar chart comparing methods."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping plot")
        return

    methods = [r["method"] for r in results]
    tok_per_sec = [r["tok_per_sec"] for r in results]

    colors = ["#4285f4", "#ea4335", "#34a853", "#fbbc05"]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(range(len(methods)), tok_per_sec,
                  color=colors[:len(methods)], width=0.6)

    # Add value labels on bars
    for bar, val in zip(bars, tok_per_sec):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                f"{val:.0f}", ha="center", va="bottom", fontweight="bold")

    ax.set_ylabel("Tokens per Second")
    ax.set_title(title)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=15, ha="right")
    ax.set_ylim(0, max(tok_per_sec) * 1.2)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Chart saved to {save_path}")

    plt.show()


def plot_throughput_vs_length(results_by_length, title="Throughput vs Generation Length",
                               save_path=None):
    """
    Plot tok/s vs generation length for different methods.

    Args:
        results_by_length: dict of {method_name: [(length, tok_per_sec), ...]}
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping plot")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = ["#4285f4", "#ea4335", "#34a853", "#fbbc05"]
    for i, (method, data) in enumerate(results_by_length.items()):
        lengths = [d[0] for d in data]
        tps = [d[1] for d in data]
        ax.plot(lengths, tps, "o-", color=colors[i % len(colors)],
                label=method, linewidth=2, markersize=8)

    ax.set_xlabel("Generation Length (tokens)")
    ax.set_ylabel("Tokens per Second")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()


def plot_bandwidth_utilization(results, model_bytes, gpu_bandwidth_gb_s,
                                title="Memory Bandwidth Utilization",
                                save_path=None):
    """Plot bandwidth utilization as horizontal bar chart."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping plot")
        return

    methods = [r["method"] for r in results]
    utils = [
        compute_bandwidth_utilization(r["tok_per_sec"], model_bytes, gpu_bandwidth_gb_s) * 100
        for r in results
    ]

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["#4285f4", "#ea4335", "#34a853", "#fbbc05"]
    bars = ax.barh(range(len(methods)), utils,
                   color=colors[:len(methods)], height=0.5)

    for bar, val in zip(bars, utils):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center")

    ax.set_xlabel("Bandwidth Utilization (%)")
    ax.set_title(title)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods)
    ax.set_xlim(0, 100)
    ax.axvline(x=100, color="red", linestyle="--", alpha=0.5, label="Theoretical peak")
    ax.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()
