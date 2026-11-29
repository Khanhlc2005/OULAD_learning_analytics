"""Benchmark measurement utilities.

CSV contract (one row per repetition):
model, stage, run_id, run, time_seconds, ram_before_mb, peak_ram_mb,
ram_delta_mb, cpu_percent, throughput, n_items

RSS and CPU are sampled for the Python process and live descendants.
Sampling is every 10 ms: a very short-lived child process can finish between
samples and therefore be missed. Very short functions may also finish before
a meaningful RAM peak is observed, so peak RSS may be close to baseline.
"""
from __future__ import annotations

from concurrent.futures import process
import gc
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd
import psutil

BENCHMARK_COLUMNS = [
    "model", "stage", "run_id", "run", "time_seconds",
    "ram_before_mb", "peak_ram_mb", "ram_delta_mb",
    "cpu_percent", "throughput", "n_items",
]


def _process_tree_snapshot(process: psutil.Process) -> tuple[float, dict[int, float]]:
    """Return process-tree RSS in MB and cumulative CPU seconds by PID."""
    processes = [process]
    try:
        processes.extend(process.children(recursive=True))
    except (psutil.Error, OSError):
        pass

    rss_bytes = 0
    cpu_by_pid: dict[int, float] = {}
    for proc in processes:
        try:
            rss_bytes += proc.memory_info().rss
            cpu = proc.cpu_times()
            cpu_by_pid[proc.pid] = cpu.user + cpu.system
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return rss_bytes / (1024 ** 2), cpu_by_pid



def measure_function(
    func: Callable[[], object],
    *,
    model: str,
    stage: str,
    repeats: int = 3,
    n_items: int | None = None,
    run_id: str | None = None,
) -> list[dict]:
    """Measure callable using process CPU time and process-tree RSS."""

    if repeats < 3:
        raise ValueError("Benchmark cần chạy ít nhất 3 lần.")
    if not model or not str(model).strip():
        raise ValueError("model không được để trống.")
    if stage not in {"train", "inference"}:
        raise ValueError("stage phải là 'train' hoặc 'inference'.")
    if n_items is not None and n_items < 0:
        raise ValueError("n_items phải >= 0.")

    process = psutil.Process()
    batch_id = run_id or str(uuid.uuid4())
    results: list[dict] = []

    for run_number in range(1, repeats + 1):
        gc.collect()

        ram_before, _ = _process_tree_snapshot(process)

        # Lấy CPU time của tiến trình trước khi đo.
        cpu_before = process.cpu_times()
        cpu_before_seconds = cpu_before.user + cpu_before.system

        peak_ram = [ram_before]
        stop_monitor = threading.Event()

        def monitor_process_tree() -> None:
            while not stop_monitor.is_set():
                current_ram, _ = _process_tree_snapshot(process)
                peak_ram[0] = max(peak_ram[0], current_ram)
                stop_monitor.wait(0.01)

        monitor = threading.Thread(
            target=monitor_process_tree,
            daemon=True
        )
        monitor.start()

        # Bắt đầu đo sau khi monitor đã khởi động
        start_time = time.perf_counter()

        cpu_before = process.cpu_times()
        cpu_before_seconds = cpu_before.user + cpu_before.system

        try:
            func()
        finally:
            # Ghi nhận thời gian kết thúc hàm
            elapsed = time.perf_counter() - start_time

            cpu_after = process.cpu_times()
            cpu_after_seconds = cpu_after.user + cpu_after.system

            stop_monitor.set()
            monitor.join()

        ram_after, _ = _process_tree_snapshot(process)
        peak_ram[0] = max(peak_ram[0], ram_after)

        cpu_time = max(
            0.0,
            cpu_after_seconds - cpu_before_seconds
        )

        cpu_percent = (
            cpu_time / elapsed * 100
            if elapsed > 0 else 0.0
        )

        throughput = (
            n_items / elapsed
            if n_items is not None and elapsed > 0
            else None
        )

        results.append({
            "model": str(model),
            "stage": stage,
            "run_id": batch_id,
            "run": run_number,
            "time_seconds": elapsed,
            "ram_before_mb": ram_before,
            "peak_ram_mb": peak_ram[0],
            "ram_delta_mb": max(0.0, peak_ram[0] - ram_before),
            "cpu_percent": cpu_percent,
            "throughput": throughput,
            "n_items": n_items,
        })

    return results



def append_benchmark_runs(
    results: Iterable[dict] | pd.DataFrame,
    output_path: str | Path = "results/benchmark_runs.csv",
) -> Path:
    """Append measurement rows to results/benchmark_runs.csv."""
    frame = results.copy() if isinstance(results, pd.DataFrame) else pd.DataFrame(list(results))
    missing = [column for column in BENCHMARK_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Thiếu cột benchmark bắt buộc: {missing}")

    frame = frame.loc[:, BENCHMARK_COLUMNS]
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and path.stat().st_size > 0:
        existing_columns = list(pd.read_csv(path, nrows=0).columns)
        if existing_columns != BENCHMARK_COLUMNS:
            raise ValueError(
                "Schema benchmark_runs.csv không khớp. "
                "Hãy sao lưu và chuẩn hóa file cũ trước khi ghi tiếp."
            )
        frame.to_csv(path, mode="a", header=False, index=False)
    else:
        frame.to_csv(path, index=False)
    return path
