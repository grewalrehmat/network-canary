"""Generate clearly labeled synthetic network telemetry for the demo."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "latency_ms",
    "packet_loss_pct",
    "jitter_ms",
    "bandwidth_utilization_pct",
    "signal_strength_dbm",
    "router_cpu_pct",
    "queue_depth_packets",
    "retransmission_rate_pct",
]
TARGET = "degradation_next_5m"
FEATURE_LABELS = {
    "latency_ms": "Latency (ms)",
    "packet_loss_pct": "Packet loss (%)",
    "jitter_ms": "Jitter (ms)",
    "bandwidth_utilization_pct": "Bandwidth use (%)",
    "signal_strength_dbm": "Signal strength (dBm)",
    "router_cpu_pct": "Router CPU (%)",
    "queue_depth_packets": "Queue depth (packets)",
    "retransmission_rate_pct": "Retransmissions (%)",
}


def generate_telemetry(n_rows: int = 2400, seed: int = 42) -> pd.DataFrame:
    """Return reproducible synthetic snapshots and a five-minute risk label.

    A hidden operating regime creates realistic correlations (congestion tends to
    increase queues, latency and retransmissions). Labels come from a documented
    threshold score plus small boundary noise; no real network data is used.
    """
    if n_rows < 100:
        raise ValueError("n_rows must be at least 100 for a useful train/test split")
    rng = np.random.default_rng(seed)
    regimes = rng.choice([0, 1, 2], size=n_rows, p=[0.58, 0.29, 0.13])
    stress = np.choose(regimes, [0.0, 0.52, 1.0]) + rng.normal(0, 0.18, n_rows)
    stress = np.clip(stress, -0.35, 1.35)

    utilization = np.clip(44 + stress * 43 + rng.normal(0, 12, n_rows), 5, 100)
    latency = np.clip(24 + stress * 125 + (utilization / 100) ** 2 * 28 + rng.normal(0, 15, n_rows), 5, 350)
    jitter = np.clip(4 + stress * 35 + rng.normal(0, 8, n_rows), 0.2, 110)
    packet_loss = np.clip(0.12 + np.maximum(stress, 0) ** 1.7 * 5 + rng.normal(0, 0.9, n_rows), 0, 18)
    signal = np.clip(-48 - stress * 23 + rng.normal(0, 10, n_rows), -100, -30)
    cpu = np.clip(28 + stress * 55 + rng.normal(0, 13, n_rows), 4, 100)
    queue = np.clip(5 + stress * 73 + (utilization / 100) * 20 + rng.normal(0, 18, n_rows), 0, 300)
    retrans = np.clip(0.15 + packet_loss * 0.7 + np.maximum(stress, 0) * 1.4 + rng.normal(0, 0.8, n_rows), 0, 25)

    # A simple, explainable synthetic proxy for a near-term degradation event.
    score = (
        (latency > 115).astype(float)
        + (packet_loss > 2.1).astype(float)
        + (jitter > 30).astype(float)
        + (utilization > 91).astype(float)
        + (signal < -82).astype(float)
        + (cpu > 88).astype(float)
        + (queue > 90).astype(float)
        + (retrans > 3.0).astype(float)
    )
    # Small randomness around the boundary keeps the prediction task non-trivial.
    probability = 1 / (1 + np.exp(-1.05 * (score - 2.35)))
    labels = (rng.random(n_rows) < probability).astype(int)

    timestamps = pd.date_range("2025-01-01", periods=n_rows, freq="5min", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp_utc": timestamps.astype(str),
            "latency_ms": latency.round(2),
            "packet_loss_pct": packet_loss.round(3),
            "jitter_ms": jitter.round(2),
            "bandwidth_utilization_pct": utilization.round(2),
            "signal_strength_dbm": signal.round(2),
            "router_cpu_pct": cpu.round(2),
            "queue_depth_packets": queue.round(1),
            "retransmission_rate_pct": retrans.round(3),
            TARGET: labels,
            "data_origin": "synthetic_demo",
        }
    )
