"""
Precursor Detector
==================
Simulates the real-time behavioral anomaly scoring engine.
In production: fed by lidar/camera/V2X streams.
Here: simulates a stream of vehicle observations and scores anomalies
against the Risk DNA of the segment they're on.

This is the "what is this place likely to cause" layer fused with
"is anything behaving outside the norm for THIS location."

Usage:
    python precursor_detector.py --dna output/risk_dna.json --steps 200
"""

import json
import math
import random
import time
import argparse
from dataclasses import dataclass, field, asdict
from typing import Optional
from collections import deque


# ── Data Structures ────────────────────────────────────────────────────────────

@dataclass
class VehicleObservation:
    vehicle_id: str
    lat: float
    lon: float
    speed_ms: float          # m/s
    heading_deg: float       # 0–360
    acceleration: float      # m/s² (negative = braking)
    lane_offset_m: float     # deviation from lane center
    turn_signal: bool
    timestamp: float


@dataclass
class AnomalyEvent:
    vehicle_id: str
    segment_id: int
    segment_name: str
    timestamp: float
    anomaly_score: float          # 0–1, current instantaneous
    smoothed_score: float         # EMA-smoothed
    precursor_flags: list[str]
    risk_field: dict              # P(accident_type) active now
    readiness_level: str          # NORMAL / SENSING / PRELOAD / SOFT / HARD
    alert_triggered: bool


@dataclass
class VehicleState:
    vehicle_id: str
    history: deque = field(default_factory=lambda: deque(maxlen=30))
    smoothed_anomaly: float = 0.0
    current_segment_id: Optional[int] = None


# ── Precursor Detector ─────────────────────────────────────────────────────────

class PrecursorDetector:
    """
    Core engine: for each vehicle observation, compute a precursor anomaly
    score fused with the underlying Risk DNA of that road segment.
    """

    EMA_ALPHA = 0.40  # FIX: raised from 0.25 — vehicles don't stay on segment long
                      # enough for slow EMA to accumulate. 0.40 reaches PRELOAD
                      # threshold (~0.46) after ~4 consecutive anomalous readings.

    def __init__(self, risk_dna: list[dict]):
        # Index by segment_id for fast lookup
        self.segments = {seg["segment_id"]: seg for seg in risk_dna}
        self.vehicle_states: dict[str, VehicleState] = {}
        self.event_log: list[AnomalyEvent] = []
        # Segment-level running score: accumulates evidence across ALL vehicles
        # on a segment, not just per-vehicle. Decays 5% per step.
        self.segment_scores: dict[int, float] = {}

    # ── Public API ─────────────────────────────────────────────────────────────

    def process(self, obs: VehicleObservation) -> AnomalyEvent:
        """Process a single vehicle observation. Returns an AnomalyEvent."""
        state = self._get_or_create_state(obs.vehicle_id)
        state.history.append(obs)

        # Find nearest segment
        seg = self._snap_to_segment(obs.lat, obs.lon)
        state.current_segment_id = seg["segment_id"] if seg else None

        # Compute instantaneous anomaly score
        raw_score, flags = self._compute_anomaly_score(obs, state, seg)

        # EMA smoothing (prevents false spikes)
        state.smoothed_anomaly = (
            self.EMA_ALPHA * raw_score +
            (1 - self.EMA_ALPHA) * state.smoothed_anomaly
        )

        # Decay and update segment-level score (cross-vehicle evidence)
        seg_id = seg["segment_id"] if seg else -1
        prev_seg_score = self.segment_scores.get(seg_id, 0.0)
        # Decay by 3% per observation, then absorb this vehicle's reading
        decayed = prev_seg_score * 0.97
        self.segment_scores[seg_id] = min(decayed + raw_score * 0.05, 1.0)

        # Fuse with location prior + segment-level cross-vehicle evidence
        fused_score = self._fuse_with_location_prior(
            state.smoothed_anomaly, seg, self.segment_scores.get(seg_id, 0.0)
        )

        # Determine readiness level
        readiness = self._readiness_level(fused_score, seg)

        # Active risk field — what type of accident is most likely RIGHT NOW
        risk_field = self._active_risk_field(obs, seg, flags)

        event = AnomalyEvent(
            vehicle_id=obs.vehicle_id,
            segment_id=seg["segment_id"] if seg else -1,
            segment_name=seg["name"] if seg else "Unknown",
            timestamp=obs.timestamp,
            anomaly_score=round(raw_score, 4),
            smoothed_score=round(fused_score, 4),
            precursor_flags=flags,
            risk_field=risk_field,
            readiness_level=readiness,
            alert_triggered=readiness not in ("NORMAL", "SENSING"),
        )

        self.event_log.append(event)
        return event

    # ── Internal ───────────────────────────────────────────────────────────────

    def _get_or_create_state(self, vid: str) -> VehicleState:
        if vid not in self.vehicle_states:
            self.vehicle_states[vid] = VehicleState(vehicle_id=vid)
        return self.vehicle_states[vid]

    def _snap_to_segment(self, lat: float, lon: float) -> Optional[dict]:
        best, best_d = None, float("inf")
        for seg in self.segments.values():
            d = _haversine_m(lat, lon, seg["center_lat"], seg["center_lon"])
            if d < best_d:
                best_d = d
                best = seg
        return best if best_d < 500 else None

    def _compute_anomaly_score(
        self,
        obs: VehicleObservation,
        state: VehicleState,
        seg: Optional[dict],
    ) -> tuple[float, list[str]]:
        """
        Score = how far is this vehicle behaving outside the norm for this segment?
        Returns (score 0–1, list of triggered precursor flags).
        """
        score = 0.0
        flags = []
        expected_speed = (seg["geometry"]["max_speed"] * 0.44704) if seg else 13.4  # m/s

        # ── Speed anomaly ──────────────────────────────────────────────────
        speed_ratio = obs.speed_ms / max(expected_speed, 1)
        if speed_ratio > 1.25:
            delta = min((speed_ratio - 1.25) * 1.5, 0.35)
            score += delta
            flags.append(f"SPEEDING +{(speed_ratio-1)*100:.0f}%")
        elif speed_ratio < 0.4 and len(state.history) > 3:
            score += 0.15
            flags.append("SUDDEN_SLOWDOWN")

        # ── Hard braking ───────────────────────────────────────────────────
        if obs.acceleration < -3.5:
            score += min(abs(obs.acceleration) * 0.06, 0.30)
            flags.append(f"HARD_BRAKE {obs.acceleration:.1f}m/s²")
        elif obs.acceleration < -2.0:
            score += 0.08
            flags.append("MODERATE_BRAKE")

        # ── Lane deviation ─────────────────────────────────────────────────
        max_lanes = seg["geometry"]["lanes"] if seg else 2
        lane_width = 3.5  # metres
        if abs(obs.lane_offset_m) > lane_width * 0.4:
            score += min(abs(obs.lane_offset_m) / (lane_width * 1.5), 0.25)
            flags.append(f"LANE_DRIFT {obs.lane_offset_m:.1f}m")

        # ── Erratic heading (from history) ─────────────────────────────────
        if len(state.history) >= 3:
            headings = [h.heading_deg for h in list(state.history)[-4:]]
            heading_var = _circular_variance(headings)
            if heading_var > 25:
                score += min(heading_var / 120, 0.20)
                flags.append(f"ERRATIC_HEADING var={heading_var:.0f}°")

        # ── Unsignalled merge / turn ───────────────────────────────────────
        if len(state.history) >= 5:
            recent_headings = [h.heading_deg for h in list(state.history)[-5:]]
            heading_change = abs(_angle_diff(recent_headings[-1], recent_headings[0]))
            if heading_change > 15 and not obs.turn_signal:
                score += 0.18
                flags.append(f"UNSIGNALLED_TURN {heading_change:.0f}°")

        # ── Time-of-day multiplier ─────────────────────────────────────────
        if seg:
            hour = int((obs.timestamp % 86400) / 3600)
            hour_risk = seg["hour_relative_risk"].get(str(hour), 1.0)
            score *= hour_risk

        return min(score, 1.0), flags

    def _fuse_with_location_prior(
        self, sensor_score: float, seg: Optional[dict], seg_score: float = 0.0
    ) -> float:
        """
        Three-way Bayesian-style fusion:
          1. Vehicle sensor anomaly (real-time)
          2. Location historical risk prior (Risk DNA)
          3. Segment-level cross-vehicle evidence (other vehicles on same segment)

        FIX: old formula only scaled the sensor score, never raised floor
        for genuinely dangerous segments. New formula adds location prior
        as an additive floor so high-risk segments start closer to threshold.

        P(danger | obs, location, peers) ∝
            w_s × sensor + w_l × location_prior + w_p × peer_evidence
        """
        if not seg:
            return min(sensor_score + seg_score * 0.3, 1.0)

        prior = seg["composite_risk_score"] / 100.0  # 0–1

        # Three-component weighted sum
        w_sensor = 0.60   # real-time vehicle behaviour
        w_prior  = 0.25   # historical location risk (floor effect)
        w_peers  = 0.15   # cross-vehicle segment evidence

        # Location prior contributes even with zero sensor reading:
        # a high-risk segment at high hour is already elevated
        hour_now = 12  # TODO: pass timestamp; using midday default
        fused = (
            w_sensor * sensor_score +
            w_prior  * prior +           # additive floor from location
            w_peers  * seg_score
        )
        return round(min(fused, 1.0), 4)

    def _readiness_level(self, score: float, seg: Optional[dict]) -> str:
        if not seg:
            thresholds = {"heightened_sensing": 0.30, "preload_actuators": 0.55,
                          "soft_intervention": 0.75, "hard_intervention": 0.90}
        else:
            thresholds = seg["readiness_levels"]

        if score >= thresholds["hard_intervention"]:
            return "HARD"
        elif score >= thresholds["soft_intervention"]:
            return "SOFT"
        elif score >= thresholds["preload_actuators"]:
            return "PRELOAD"
        elif score >= thresholds["heightened_sensing"]:
            return "SENSING"
        return "NORMAL"

    def _active_risk_field(
        self, obs: VehicleObservation, seg: Optional[dict], flags: list[str]
    ) -> dict:
        """
        Compute P(accident_type | current observation + location).
        Adjusts base probabilities from Risk DNA given what's actively detected.

        FIX: zero-incident segments had flat 0.1667 uniform prior.
        Now uses geometry-derived non-uniform prior so risk field has
        discriminating power even without crash data.
        """
        if not seg:
            return {}

        base = dict(seg["accident_type_probabilities"])

        # FIX: detect flat prior (all values within 0.001 of 1/6)
        # and replace with geometry-informed prior
        vals = list(base.values())
        is_flat = max(vals) - min(vals) < 0.002
        if is_flat:
            geo = seg.get("geometry", {})
            base = _geometry_prior(geo)
        # Boost relevant types based on flags
        if any("BRAKE" in f for f in flags):
            base["rear_end"] = min(base["rear_end"] * 2.2, 0.95)
        if any("LANE_DRIFT" in f or "TURN" in f for f in flags):
            base["sideswipe"] = min(base["sideswipe"] * 1.8, 0.95)
        if any("SPEEDING" in f for f in flags):
            base["fixed_object"] = min(base["fixed_object"] * 2.0, 0.95)
            base["head_on"] = min(base["head_on"] * 1.5, 0.95)
        if any("ERRATIC" in f for f in flags):
            base["pedestrian"] = min(base["pedestrian"] * 1.6, 0.95)

        # Re-normalise
        total = sum(base.values())
        return {k: round(v / total, 4) for k, v in base.items()}

    def summary_stats(self) -> dict:
        if not self.event_log:
            return {}
        scores = [e.smoothed_score for e in self.event_log]
        alerts = [e for e in self.event_log if e.alert_triggered]
        level_counts = {}
        for e in self.event_log:
            level_counts[e.readiness_level] = level_counts.get(e.readiness_level, 0) + 1
        return {
            "total_observations": len(self.event_log),
            "alerts_triggered": len(alerts),
            "alert_rate_pct": round(len(alerts) / len(self.event_log) * 100, 1),
            "mean_anomaly_score": round(sum(scores) / len(scores), 4),
            "max_anomaly_score": round(max(scores), 4),
            "readiness_distribution": level_counts,
            "top_flags": _top_flags(self.event_log, n=5),
        }


# ── Simulator ──────────────────────────────────────────────────────────────────

class TrafficSimulator:
    """
    Generates a realistic stream of vehicle observations around a set of road segments.
    Used for demonstration when no live sensor feed is available.
    """

    def __init__(self, risk_dna: list[dict], seed: int = 42):
        self.segments = risk_dna
        self.rng = random.Random(seed)
        self.vehicles: dict[str, dict] = {}
        self._init_vehicles(n=8)

    def _init_vehicles(self, n: int):
        for i in range(n):
            seg = self.rng.choice(self.segments)
            self.vehicles[f"V{i+1:03d}"] = {
                "segment": seg,
                "lat": seg["center_lat"] + self.rng.gauss(0, 0.0005),
                "lon": seg["center_lon"] + self.rng.gauss(0, 0.0005),
                "speed_ms": self.rng.uniform(8, 20),
                "heading_deg": self.rng.uniform(0, 360),
                "is_anomalous": self.rng.random() < 0.25,  # 25% vehicles drive erratically
            }

    def _respawn_near_segment(self, v: dict) -> None:
        """Teleport a vehicle back near a random segment (prevents off-map drift)."""
        seg = self.rng.choice(self.segments)
        v["lat"]       = seg["center_lat"] + self.rng.gauss(0, 0.0003)
        v["lon"]       = seg["center_lon"] + self.rng.gauss(0, 0.0003)
        v["speed_ms"]  = self.rng.uniform(6, 18)
        v["heading_deg"] = self.rng.uniform(0, 360)

    def next_observations(self, timestamp: float) -> list[VehicleObservation]:
        obs_list = []
        for vid, v in self.vehicles.items():
            # FIX: respawn vehicle if it has drifted more than 600m from any segment
            min_d = min(
                math.sqrt((v["lat"] - s["center_lat"])**2 + (v["lon"] - s["center_lon"])**2) * 111_000
                for s in self.segments[:50]  # check first 50 for perf
            )
            if min_d > 600:
                self._respawn_near_segment(v)

            # Move vehicle
            speed = v["speed_ms"]
            if v["is_anomalous"]:
                speed *= self.rng.uniform(0.6, 1.6)

            # FIX: cap speed to a realistic maximum (130 km/h = 36 m/s)
            speed = min(speed, 36.0)

            heading_rad = math.radians(v["heading_deg"])
            dt = 1.0
            v["lat"] += speed * dt * math.cos(heading_rad) / 111_000
            v["lon"] += speed * dt * math.sin(heading_rad) / (111_000 * math.cos(math.radians(v["lat"])))
            v["heading_deg"] += self.rng.gauss(0, 3 if not v["is_anomalous"] else 12)
            v["speed_ms"] = max(2, min(speed + self.rng.gauss(0, 0.5 if not v["is_anomalous"] else 2.0), 36.0))

            accel = self.rng.gauss(0, 0.4)
            if v["is_anomalous"] and self.rng.random() < 0.15:
                accel = self.rng.uniform(-6, -2)  # hard braking

            lane_offset = self.rng.gauss(0, 0.3 if not v["is_anomalous"] else 1.2)

            obs_list.append(VehicleObservation(
                vehicle_id=vid,
                lat=v["lat"],
                lon=v["lon"],
                speed_ms=v["speed_ms"],
                heading_deg=v["heading_deg"] % 360,
                acceleration=accel,
                lane_offset_m=lane_offset,
                turn_signal=self.rng.random() < 0.05,
                timestamp=timestamp,
            ))
        return obs_list


# ── Geometry-Based Accident Type Prior ────────────────────────────────────────

def _geometry_prior(geo: dict) -> dict:
    """
    When a segment has no crash history, estimate accident type probabilities
    from road geometry. Based on NHTSA crash type distributions by road class.

    Rules derived from NHTSA FARS 2021 crash type × road feature statistics:
    - High speed → elevated head_on and fixed_object
    - Multilane  → elevated sideswipe and angle
    - Low speed urban → elevated pedestrian and angle
    - Curved     → elevated fixed_object and head_on
    """
    # Start from national base rates (NHTSA 2021)
    p = {
        "rear_end":     0.290,
        "sideswipe":    0.190,
        "angle":        0.220,
        "head_on":      0.050,
        "pedestrian":   0.130,
        "fixed_object": 0.120,
    }

    is_high_speed  = geo.get("is_high_speed", False)
    is_multilane   = geo.get("is_multilane", False)
    curvature      = geo.get("curvature_index", 0)
    max_speed      = geo.get("max_speed", 35)

    if is_high_speed:
        p["head_on"]      *= 2.1
        p["fixed_object"] *= 1.8
        p["pedestrian"]   *= 0.4   # fewer pedestrians on high-speed roads
        p["rear_end"]      *= 1.2

    if is_multilane:
        p["sideswipe"]    *= 1.7
        p["angle"]        *= 1.4
        p["head_on"]      *= 0.6   # divided road reduces head-on

    if curvature > 10:  # moderate curve
        p["fixed_object"] *= 1.5
        p["head_on"]      *= 1.3

    if max_speed <= 25:  # urban low-speed
        p["pedestrian"]   *= 1.8
        p["angle"]        *= 1.3   # intersection-heavy
        p["rear_end"]      *= 0.8

    # Normalise to sum=1
    total = sum(p.values())
    return {k: round(v / total, 4) for k, v in p.items()}


# ── Helpers ────────────────────────────────────────────────────────────────────

def _haversine_m(lat1, lon1, lat2, lon2) -> float:
    R = 6_371_000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
    return 2 * R * math.asin(math.sqrt(a))


def _circular_variance(angles_deg: list[float]) -> float:
    if len(angles_deg) < 2:
        return 0.0
    rads = [math.radians(a) for a in angles_deg]
    sin_m = sum(math.sin(r) for r in rads) / len(rads)
    cos_m = sum(math.cos(r) for r in rads) / len(rads)
    R = math.sqrt(sin_m**2 + cos_m**2)
    return math.degrees(math.sqrt(max(0, -2 * math.log(R)))) if R < 1 else 0.0


def _angle_diff(a: float, b: float) -> float:
    diff = (a - b + 180) % 360 - 180
    return diff


def _top_flags(events: list[AnomalyEvent], n: int = 5) -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for e in events:
        for f in e.precursor_flags:
            key = f.split()[0]  # just the flag type, not the value
            counts[key] = counts.get(key, 0) + 1
    return sorted(counts.items(), key=lambda x: -x[1])[:n]


# ── CLI Entrypoint ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Precursor Detector Simulator")
    parser.add_argument("--dna", type=str, default="output/risk_dna.json")
    parser.add_argument("--steps", type=int, default=100, help="Simulation steps")
    parser.add_argument("--out", type=str, default="output/precursor_events.json")
    args = parser.parse_args()

    with open(args.dna) as f:
        risk_dna = json.load(f)

    detector = PrecursorDetector(risk_dna)
    simulator = TrafficSimulator(risk_dna)

    print(f"\n🔍 Precursor Detector — running {args.steps} simulation steps")
    print("=" * 50)

    start_ts = time.time()
    alerts_seen = set()

    for step in range(args.steps):
        ts = start_ts + step
        observations = simulator.next_observations(ts)
        for obs in observations:
            event = detector.process(obs)
            if event.alert_triggered and event.vehicle_id not in alerts_seen:
                alerts_seen.add(event.vehicle_id)
                print(f"  ⚠️  [{event.readiness_level}] {event.vehicle_id} on '{event.segment_name}'"
                      f"  score={event.smoothed_score:.3f}"
                      f"  flags={event.precursor_flags[:2]}")

    stats = detector.summary_stats()
    print(f"\n📊 Summary:")
    print(f"  Observations : {stats['total_observations']}")
    print(f"  Alerts       : {stats['alerts_triggered']} ({stats['alert_rate_pct']}%)")
    print(f"  Mean score   : {stats['mean_anomaly_score']}")
    print(f"  Readiness    : {stats['readiness_distribution']}")
    print(f"  Top flags    : {stats['top_flags']}")

    import os, json as json_
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # Serialise events (convert dataclasses to dicts)
    events_out = [asdict(e) for e in detector.event_log]
    with open(args.out, "w") as f:
        json_.dump({"events": events_out, "summary": stats}, f, indent=2)
    print(f"\n✅ Events saved to {args.out}")