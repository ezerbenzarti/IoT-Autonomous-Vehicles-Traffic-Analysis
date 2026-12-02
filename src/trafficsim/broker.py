"""Minimal MQTT-style publish/subscribe broker and edge gateway.

The real deployment would use an MQTT broker (Mosquitto, EMQX) between field devices and the
platform. This in-process broker reproduces the parts that matter for the data pipeline: the
topic hierarchy, MQTT wildcard matching (`+` = one level, `#` = remaining levels), JSON payloads,
QoS-like delivery counters, and an edge gateway that aggregates high-frequency vehicle telemetry
before it is sent to the cloud.

Topic design
    city/loop/<segment_id>/measure         loop detector, every minute (count, occupancy, speed)
    city/signal/<node_id>/state            traffic-light phase changes
    city/av/<vehicle_id>/telemetry         connected-vehicle sensors (speed, acc, radar gap, TTC), 1 Hz
    city/av/<vehicle_id>/alert             safety alerts raised on the vehicle (TTC < 2 s, harsh brake)
    city/edge/<gateway_id>/summary         per-minute aggregates computed at the edge
"""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Callable


def topic_matches(pattern: str, topic: str) -> bool:
    """MQTT topic filter semantics."""
    p, t = pattern.split("/"), topic.split("/")
    for i, part in enumerate(p):
        if part == "#":
            return True
        if i >= len(t) or (part != "+" and part != t[i]):
            return False
    return len(p) == len(t)


class Broker:
    def __init__(self) -> None:
        self.subs: list[tuple[str, Callable[[str, dict], None]]] = []
        self.stats = defaultdict(lambda: {"messages": 0, "bytes": 0})

    def subscribe(self, pattern: str, callback: Callable[[str, dict], None]) -> None:
        self.subs.append((pattern, callback))

    def publish(self, topic: str, payload: dict) -> None:
        raw = json.dumps(payload, separators=(",", ":"))
        root = "/".join(topic.split("/")[:2])
        self.stats[root]["messages"] += 1
        self.stats[root]["bytes"] += len(raw.encode()) + len(topic)
        for pattern, cb in self.subs:
            if topic_matches(pattern, topic):
                cb(topic, json.loads(raw))


class EdgeGateway:
    """Subscribes to raw vehicle telemetry, raises alerts locally (low latency) and forwards only a
    per-minute summary upstream: this is what makes 1 Hz telemetry from thousands of vehicles
    affordable in bandwidth."""

    def __init__(self, broker: Broker, gateway_id: str = "gw-1", ttc_alert_s: float = 2.0):
        self.broker, self.gid, self.ttc_alert = broker, gateway_id, ttc_alert_s
        self.window: dict[int, list] = defaultdict(list)
        self.alerts = 0
        broker.subscribe("city/av/+/telemetry", self.on_telemetry)

    def on_telemetry(self, topic: str, m: dict) -> None:
        vid = topic.split("/")[2]
        if m["ttc_s"] is not None and m["ttc_s"] < self.ttc_alert or m["acc_ms2"] < -3.0:
            self.alerts += 1
            self.broker.publish(f"city/av/{vid}/alert", {"t_s": m["t_s"], "ttc_s": m["ttc_s"], "acc_ms2": m["acc_ms2"]})
        minute = int(m["t_s"] // 60)
        self.window[minute].append(m)

    def flush(self) -> list[dict]:
        out = []
        for minute, ms in sorted(self.window.items()):
            speeds = [x["speed_ms"] for x in ms]
            summary = {"minute": minute, "n": len(ms), "mean_speed_ms": sum(speeds) / len(speeds),
                       "stopped_share": sum(s < 1 for s in speeds) / len(speeds),
                       "harsh_brakes": sum(x["acc_ms2"] < -3.0 for x in ms)}
            self.broker.publish(f"city/edge/{self.gid}/summary", summary)
            out.append(summary)
        self.window.clear()
        return out
