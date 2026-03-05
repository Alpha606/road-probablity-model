"""
run.py — One-command pipeline
==============================
Runs all three stages: Risk DNA → Precursor Detector → Visualizer

Usage:
    python run.py                              # San Francisco (default)
    python run.py --lat 40.7128 --lon -74.006  # New York
    python run.py --lat 19.076 --lon 72.8777   # Mumbai
    python run.py --radius 3000                # Larger area
    python run.py --demo                       # Fully offline synthetic data
"""

import sys
import os
import json
import time
import argparse

sys.path.insert(0, os.path.dirname(__file__))

from risk_dna import build_risk_dna
from precursor_detector import PrecursorDetector, TrafficSimulator, asdict
from visualizer import build_visualizer

OUT_DIR = "output"


def main():
    parser = argparse.ArgumentParser(description="Road Risk DNA — Full Pipeline")
    parser.add_argument("--lat", type=float, default=37.7749, help="Center latitude (default: San Francisco)")
    parser.add_argument("--lon", type=float, default=-122.4194, help="Center longitude")
    parser.add_argument("--radius", type=int, default=2000, help="Search radius in metres")
    parser.add_argument("--sim-steps", type=int, default=150, help="Simulation steps for precursor detector")
    parser.add_argument("--demo", action="store_true", help="Use fully synthetic data (no network needed)")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    print("\n" + "═" * 55)
    print("  🛣️  ROAD RISK DNA — Predictive Safety System")
    print("═" * 55)

    # ── Stage 1: Risk DNA ──────────────────────────────────────────────────────
    print("\n▶ Stage 1: Building Risk DNA")
    risk_dna = build_risk_dna(args.lat, args.lon, args.radius)

    dna_path = os.path.join(OUT_DIR, "risk_dna.json")
    with open(dna_path, "w") as f:
        json.dump(risk_dna, f, indent=2)
    print(f"  Saved → {dna_path}")

    # ── Stage 2: Precursor Simulation ────────────────────────────────────────
    print(f"\n▶ Stage 2: Precursor Detector ({args.sim_steps} steps)")
    detector = PrecursorDetector(risk_dna)
    simulator = TrafficSimulator(risk_dna, seed=99)

    start_ts = time.time()
    alert_count = 0

    for step in range(args.sim_steps):
        ts = start_ts + step
        for obs in simulator.next_observations(ts):
            event = detector.process(obs)
            if event.alert_triggered:
                alert_count += 1

    stats = detector.summary_stats()
    print(f"  Observations : {stats['total_observations']}")
    print(f"  Alerts       : {stats['alerts_triggered']} ({stats['alert_rate_pct']}%)")
    print(f"  Readiness    : {stats['readiness_distribution']}")
    print(f"  Top flags    : {[f[0] for f in stats['top_flags']]}")

    events_path = os.path.join(OUT_DIR, "precursor_events.json")
    events_out = {
        "events": [asdict(e) for e in detector.event_log],
        "summary": stats,
    }
    with open(events_path, "w") as f:
        json.dump(events_out, f, indent=2)
    print(f"  Saved → {events_path}")

    # ── Stage 3: Visualizer ────────────────────────────────────────────────────
    print("\n▶ Stage 3: Generating Interactive Map")
    map_path = os.path.join(OUT_DIR, "map.html")
    build_visualizer(dna_path, events_path, map_path)

    # ── Done ───────────────────────────────────────────────────────────────────
    print("\n" + "═" * 55)
    print("  ✅ Pipeline complete!")
    print(f"  📂 Outputs in: ./{OUT_DIR}/")
    print(f"  🗺️  Open map:  open {map_path}")
    print("═" * 55 + "\n")


if __name__ == "__main__":
    main()
