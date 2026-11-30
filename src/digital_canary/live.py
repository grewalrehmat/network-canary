"""Opt-in local packet metadata capture and live telemetry sampling."""

from __future__ import annotations

import csv
from datetime import datetime
import ipaddress
import math
import platform
import re
import shutil
import socket
import subprocess
import threading
import time
from collections import Counter, deque


COUNTERS = ("bytes_sent", "bytes_recv", "packets_sent", "packets_recv", "errin", "errout", "dropin", "dropout")
MAX_PACKET_ROWS = 1000


def _psutil():
    try:
        import psutil
    except ImportError as exc:
        raise RuntimeError("Install project requirements to read local interface counters") from exc
    return psutil


def available_interfaces() -> list[str]:
    """Return interface names exposed by the local operating system."""
    return sorted(_psutil().net_io_counters(pernic=True).keys())


def interface_counters(interface: str) -> dict[str, int]:
    """Read aggregate OS counters for one interface; never reads packet content."""
    stats = _psutil().net_io_counters(pernic=True).get(interface)
    if stats is None:
        raise ValueError(f"Network interface {interface!r} is no longer available")
    return {name: int(getattr(stats, name, 0) or 0) for name in COUNTERS}


def counter_delta(before: dict[str, int], after: dict[str, int], elapsed_s: float) -> dict[str, float]:
    """Convert cumulative OS counters into rates for one sample interval."""
    seconds = max(float(elapsed_s), 0.001)
    sent = max(0, after["bytes_sent"] - before["bytes_sent"])
    received = max(0, after["bytes_recv"] - before["bytes_recv"])
    return {
        "tx_mbps": sent * 8 / seconds / 1_000_000,
        "rx_mbps": received * 8 / seconds / 1_000_000,
        "packets_sent": float(max(0, after["packets_sent"] - before["packets_sent"])),
        "packets_received": float(max(0, after["packets_recv"] - before["packets_recv"])),
        "interface_errors": float(sum(max(0, after[k] - before[k]) for k in ("errin", "errout"))),
        "interface_drops": float(sum(max(0, after[k] - before[k]) for k in ("dropin", "dropout"))),
    }


def validate_target(target: str) -> str:
    """Normalize an IPv4 address or fully qualified domain name."""
    value = target.strip().rstrip(".")
    try:
        return str(ipaddress.IPv4Address(value))
    except ipaddress.AddressValueError:
        pass
    try:
        value = value.encode("idna").decode("ascii").lower()
    except UnicodeError as exc:
        raise ValueError("Enter a valid fully qualified domain name or IPv4 address") from exc
    labels = value.split(".")
    valid_label = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
    if len(value) > 253 or len(labels) < 2 or any(not valid_label.fullmatch(label) for label in labels):
        raise ValueError("Enter a valid fully qualified domain name, such as example.com, or an IPv4 address")
    return value


def resolve_target_ipv4(target: str) -> str:
    """Resolve the entered FQDN once and return the IPv4 address to ping."""
    target = validate_target(target)
    try:
        return str(ipaddress.IPv4Address(target))
    except ipaddress.AddressValueError:
        pass
    try:
        answers = socket.getaddrinfo(target, None, family=socket.AF_INET, type=socket.SOCK_DGRAM)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve {target}: {exc}") from exc
    for answer in answers:
        try:
            return str(ipaddress.IPv4Address(answer[4][0]))
        except (IndexError, ipaddress.AddressValueError):
            continue
    raise ValueError(f"{target} has no IPv4 address (A record)")


def ping_once(target: str, timeout_s: float = 0.6) -> float | None:
    """Ping an already-resolved IPv4 address; return RTT milliseconds or None."""
    try:
        target = str(ipaddress.IPv4Address(target))
    except ipaddress.AddressValueError as exc:
        raise ValueError("Ping requires a resolved IPv4 address") from exc
    ping = shutil.which("ping")
    if ping is None:
        raise RuntimeError("The system ping utility was not found")
    os_name = platform.system()
    if os_name == "Darwin":
        command = [ping, "-n", "-c", "1", "-W", str(max(1, int(timeout_s * 1000))), target]
    elif os_name == "Windows":
        command = [ping, "-n", "1", "-w", str(max(1, int(timeout_s * 1000))), target]
    else:
        command = [ping, "-n", "-c", "1", "-W", str(max(1, math.ceil(timeout_s))), target]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout_s + 1.5, check=False)
    except subprocess.TimeoutExpired:
        return None
    output = result.stdout + "\n" + result.stderr
    match = re.search(r"time[=<]\s*([0-9.]+)\s*ms", output, flags=re.IGNORECASE)
    return float(match.group(1)) if result.returncode == 0 and match else None


def parse_packet_line(line: str) -> dict | None:
    """Parse TShark fields while retaining only time, frame length, and protocol."""
    try:
        fields = next(csv.reader([line]))
        epoch, length, protocol = (field.strip() for field in fields[:3])
        if not epoch or not length:
            return None
        epoch_seconds = float(epoch)
        stamp = datetime.fromtimestamp(epoch_seconds).astimezone().isoformat(timespec="milliseconds")
        return {"timestamp_local": stamp, "epoch_second": int(epoch_seconds), "frame_length_bytes": int(length), "protocol": protocol or "Other"}
    except (ValueError, StopIteration):
        return None


class LiveCaptureSession:
    """Background TShark header sampling plus one-second local telemetry updates."""

    def __init__(self, interface: str, target: str, duration_s: int = 20):
        if duration_s < 5 or duration_s > 60:
            raise ValueError("Capture duration must be between 5 and 60 seconds")
        target = validate_target(target)
        tshark = shutil.which("tshark")
        if tshark is None:
            raise RuntimeError("Wireshark TShark was not found. Install Wireshark to collect packet metadata.")
        self.interface = interface
        self.target = validate_target(target)
        self.target_ip = resolve_target_ipv4(self.target)
        self.duration_s = int(duration_s)
        self.started_monotonic = time.monotonic()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._finished = False
        self._error = ""
        self._packets = deque(maxlen=MAX_PACKET_ROWS)
        self._telemetry: list[dict] = []
        self._packet_total = 0
        self._protocols: Counter = Counter()
        self._packets_per_second: Counter = Counter()
        self._stderr_tail = ""
        command = [
            tshark, "-n", "-l", "-Q", "-s", "96", "-i", interface, "-a", f"duration:{duration_s}",
            "-T", "fields", "-E", "separator=,", "-E", "quote=d",
            "-e", "frame.time_epoch", "-e", "frame.len", "-e", "_ws.col.Protocol",
        ]
        try:
            self._process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        except OSError as exc:
            raise RuntimeError(f"Could not start TShark: {exc}") from exc
        self._packet_thread = threading.Thread(target=self._read_packets, name="digital-canary-packets", daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, name="digital-canary-tshark-errors", daemon=True)
        self._sample_thread = threading.Thread(target=self._sample_interface, name="digital-canary-live-sampler", daemon=True)
        self._packet_thread.start()
        self._stderr_thread.start()
        self._sample_thread.start()

    def stop(self) -> None:
        """Request an early stop; safe to call repeatedly from the UI."""
        self._stop.set()
        self._terminate_tshark()

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "elapsed_s": min(self.duration_s, time.monotonic() - self.started_monotonic),
                "active": not self._finished,
                "packets": list(self._packets),
                "telemetry": list(self._telemetry),
                "packet_total": self._packet_total,
                "protocols": dict(self._protocols),
                "packets_per_second": dict(self._packets_per_second),
                "error": self._error,
            }

    def _read_packets(self) -> None:
        assert self._process.stdout is not None
        for line in self._process.stdout:
            packet = parse_packet_line(line)
            if packet is None:
                continue
            with self._lock:
                self._packet_total += 1
                self._protocols[packet["protocol"]] += 1
                self._packets_per_second[packet["epoch_second"]] += 1
                self._packets.append(packet)
        code = self._process.wait()
        if code not in (None, 0) and not self._stop.is_set():
            self._stderr_thread.join(timeout=1)
            with self._lock:
                self._error = self._stderr_tail.strip()[-400:] or "TShark stopped unexpectedly. Check capture permissions and interface selection."

    def _read_stderr(self) -> None:
        if self._process.stderr:
            try:
                # Drain diagnostics while TShark runs so its pipe cannot block.
                for line in self._process.stderr:
                    self._stderr_tail = (self._stderr_tail + line)[-400:]
            except OSError:
                self._stderr_tail = ""

    def _terminate_tshark(self) -> None:
        if self._process.poll() is None:
            try:
                self._process.terminate()
                self._process.wait(timeout=2)
            except (subprocess.TimeoutExpired, OSError):
                try:
                    self._process.kill()
                except OSError:
                    pass

    def _sample_interface(self) -> None:
        try:
            psutil = _psutil()
            before = interface_counters(self.interface)
            previous_time = time.monotonic()
            started = previous_time
            deadline = started + self.duration_s
            tick = started + 1.0
            psutil.cpu_percent(interval=None)
            while time.monotonic() < deadline and not self._stop.is_set():
                self._stop.wait(max(0, tick - time.monotonic()))
                if self._stop.is_set() or time.monotonic() >= deadline:
                    break
                rtt = ping_once(self.target_ip)
                sampled_at = time.monotonic()
                after = interface_counters(self.interface)
                elapsed = max(sampled_at - previous_time, 0.001)
                row = {
                    "timestamp_local": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "elapsed_s": round(sampled_at - started, 2),
                    "interface": self.interface,
                    "ping_target": self.target,
                    "ping_ip": self.target_ip,
                    "rtt_ms": rtt,
                    "ping_ok": int(rtt is not None),
                    "cpu_pct": float(psutil.cpu_percent(interval=None)),
                    **counter_delta(before, after, elapsed),
                }
                with self._lock:
                    self._telemetry.append(row)
                before, previous_time = after, sampled_at
                tick += 1.0
        except Exception as exc:  # surfaced to the live UI, not silently swallowed
            with self._lock:
                self._error = str(exc)
        finally:
            self._stop.set()
            self._terminate_tshark()
            self._packet_thread.join(timeout=2)
            self._stderr_thread.join(timeout=1)
            with self._lock:
                self._finished = True


def live_summary(rows: list[dict]) -> dict[str, float]:
    """Summarize ping and throughput samples."""
    if not rows:
        return {"rtt_avg_ms": float("nan"), "jitter_ms": float("nan"), "packet_loss_pct": float("nan"), "rx_mbps": 0.0, "tx_mbps": 0.0}
    rtts = [float(row["rtt_ms"]) for row in rows if row["rtt_ms"] is not None]
    diffs = [abs(b - a) for a, b in zip(rtts, rtts[1:])]
    return {
        "rtt_avg_ms": sum(rtts) / len(rtts) if rtts else float("nan"),
        "jitter_ms": sum(diffs) / len(diffs) if diffs else float("nan"),
        "packet_loss_pct": 100 * (1 - sum(row["ping_ok"] for row in rows) / len(rows)),
        "rx_mbps": sum(row["rx_mbps"] for row in rows) / len(rows),
        "tx_mbps": sum(row["tx_mbps"] for row in rows) / len(rows),
    }


def live_assessment(rows: list[dict]) -> dict:
    """A clearly labeled live heuristic from ping RTT, missed probes, and jitter."""
    summary = live_summary(rows)
    if not rows or not any(row["ping_ok"] for row in rows):
        return {"score": None, "label": "No ping replies", "summary": summary}
    latency = min(summary["rtt_avg_ms"] / 200, 1) * 40
    loss = summary["packet_loss_pct"] * 0.4
    jitter = min(summary["jitter_ms"] / 100, 1) * 20 if not math.isnan(summary["jitter_ms"]) else 0
    score = round(min(100, latency + loss + jitter))
    if score < 20:
        label = "Few warning signs in this sample"
    elif score < 45:
        label = "Some warning signs in this sample"
    else:
        label = "Strong warning signs in this sample"
    return {"score": score, "label": label, "summary": summary}
