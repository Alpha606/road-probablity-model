
# Road Risk DNA 🛣️
### A Miniature Predictive Road Safety System — Open Source

> "Don't predict accidents. Predict the conditions that precede accidents."

---

## What This Is

Most road safety systems treat every intersection the same — they only react to what their sensors see *right now*. This project adds something missing: **location memory**.

Every road segment gets a **Risk DNA** — a structured probability profile built from historical accident/near-miss data, fused with real-time behavioral observations. The result: a system that can pre-stage safety responses *before* a human driver could even perceive danger.

This is a working miniature of a larger idea: a **Bayesian risk field** layered over a physical map, where every point in space carries a dynamic probability distribution of what bad thing might happen here, right now.

---

## The Core Idea

```
Risk(location, time, conditions) =
    P(accident_type | historical_data)
    × P(trigger_event | real_time_sensors)
    × severity_weight
```

**Three layers:**

1. **Risk DNA (static prior)** — Built from historical crash + near-miss data per road segment. Stores accident type probabilities, peak risk windows, weather multipliers, geometry factors.

2. **Behavioral Anomaly Scoring (real-time)** — Detects vehicles behaving outside the norm *for this specific location*. A car doing 45mph on a highway is fine. The same speed approaching a known merge ramp is a 3-sigma anomaly.

3. **Graduated Readiness (fusion)** — Combines the prior with live observations. Pre-stages responses at probabilistic thresholds — no binary on/off, just increasingly ready.

---

## Graduated Readiness Levels

| Score | Level | Action |
|-------|-------|--------|
| 20–35% | 🟡 SENSING | Increased sensor sampling rate |
| 40–55% | 🟠 PRELOAD | Seatbelt tensioners armed, brake pressure primed |
| 60–75% | 🔴 SOFT | Slight deceleration, increased wheel resistance |
| 80–90% | 🟣 HARD | Full system intervention |

The key insight: **you only need 40% confidence to arm the brakes silently**. You don't need 90% certainty for every step — which is how you solve the false-positive problem that plagues current ADAS systems.

---

## Stack

- **Python 3.10+** — All logic
- **OpenStreetMap / Overpass API** — Road geometry (free, no key)
- **NHTSA FARS API** — Crash records (free, open data)
- **Leaflet.js + Chart.js** — Interactive HTML map (self-contained)
- **No ML framework needed** — Bayesian scoring runs on pure Python + numpy

Runs fully on **Mac M1** (Apple Silicon native).

---

## Quick Start

```bash
# Clone
git clone https://github.com/Alpha606/road-probablity-model.git
cd road-probablity-model

# Install
pip install -r requirements.txt

# Run (San Francisco, default)
python run.py

# Run for a different city
python run.py --lat 40.7128 --lon -74.0060 --radius 2000   # New York
python run.py --lat 19.076 --lon 72.8777                   # Mumbai
python run.py --lat 51.5074 --lon -0.1278                  # London

# Open the map
open output/map.html
```

---

## Output

```
output/
  risk_dna.json          # Risk DNA for all road segments
  precursor_events.json  # Simulated detection events + stats
  map.html               # Interactive risk map (open in any browser)
```

---

## How Risk DNA Is Computed

For each road segment:

```python
RiskDNA = {
  "composite_risk_score": 0–100,
  "accident_type_probabilities": {
    "rear_end": 0.29,
    "sideswipe": 0.19,
    "pedestrian": 0.13,
    ...
  },
  "peak_risk_windows": ["17:00–19:00"],
  "weather_risk_multipliers": {
    "rain": 1.8,
    "fog": 2.3,
    "ice": 3.4
  },
  "readiness_levels": {
    "heightened_sensing": 0.28,
    "preload_actuators": 0.48,
    "soft_intervention": 0.68,
    "hard_intervention": 0.85,
  }
}
```

High-risk segments get **lower trigger thresholds** — the system is more alert precisely where history says it should be.

---

## Precursor Flags (What The Detector Watches For)

| Flag | Meaning |
|------|---------|
| `SPEEDING +X%` | Vehicle exceeds expected speed for this segment |
| `SUDDEN_SLOWDOWN` | Speed drops to <40% of expected without signal |
| `HARD_BRAKE` | Deceleration < −3.5 m/s² |
| `LANE_DRIFT` | Lateral offset > 40% of lane width |
| `ERRATIC_HEADING` | Heading variance > 25° over last 4 observations |
| `UNSIGNALLED_TURN` | >15° heading change without turn signal |

These are **precursors**, not accidents — they exist 3–8 seconds before impact. That's the intervention window.

---

## What Makes This Different From Existing ADAS

| | Current ADAS | Road Risk DNA |
|---|---|---|
| **Awareness** | Sensor data only | Sensor + location history |
| **Prediction target** | Trajectory | Intent + precursor state |
| **Risk model** | Generic per-vehicle | Location-specific prior |
| **Response** | Binary (act/don't) | Graduated readiness |
| **Learning** | Per-vehicle | Fleet-wide, location-anchored |

---

## What's Next (V2 Ideas)

- [ ] Real NHTSA FARS data integration (state-by-state)
- [ ] Near-miss data from dashcam/telematics (the real signal gold mine)
- [ ] Intent state machine: `COMMITTED_LANE → CONSIDERING_MERGE → COMMITTED_MERGE`
- [ ] V2X (vehicle-to-vehicle) multi-agent interaction scoring
- [ ] Live dashboard with streaming vehicle feed
- [ ] Per-intersection turn movement risk (not just segment-level)

---

## The Bigger Idea

Near-miss events happen **200–400x more frequently** than actual accidents, contain the same precursor signals, and are increasingly detectable through fleet telemetry. If you anchor your risk model in near-miss patterns rather than accidents alone, you have orders of magnitude more training signal.

That data layer — a **near-miss database infrastructure anchored to geography** — is the actual moat. Everything else is modeling on top of it.

---

## Contributing

Pull requests welcome. Focus areas:
- Real data connectors (NHTSA, state DOT APIs)
- Better curvature / geometry analysis
- Intersection-specific risk (not just road segments)
- Mobile demo (Flutter/React Native overlay on Google Maps)

---

## License

MIT — use it, build on it, publish it.

---

*Built as a proof-of-concept for the idea that road safety AI should know where it is, not just what it sees.*
=======
