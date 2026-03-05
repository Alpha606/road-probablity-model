"""
Risk DNA Visualizer
===================
Generates a self-contained interactive HTML map showing:
  - Road segments coloured by composite risk score
  - Click any segment → full Risk DNA panel
  - Precursor events overlay (alert circles)
  - Time-of-day risk slider

Usage:
    python visualizer.py --dna output/risk_dna.json --events output/precursor_events.json --out output/map.html
"""

import json
import argparse
import math


RISK_GRADIENT = [
    (0,   "#2ecc71"),   # green
    (25,  "#f1c40f"),   # yellow
    (50,  "#e67e22"),   # orange
    (75,  "#e74c3c"),   # red
    (100, "#8e44ad"),   # purple — extreme
]


def risk_color(score: float) -> str:
    score = max(0, min(100, score))
    for i in range(len(RISK_GRADIENT) - 1):
        s0, c0 = RISK_GRADIENT[i]
        s1, c1 = RISK_GRADIENT[i + 1]
        if s0 <= score <= s1:
            t = (score - s0) / (s1 - s0)
            return _lerp_hex(c0, c1, t)
    return RISK_GRADIENT[-1][1]


def _lerp_hex(c0: str, c1: str, t: float) -> str:
    r0, g0, b0 = int(c0[1:3], 16), int(c0[3:5], 16), int(c0[5:7], 16)
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    r = int(r0 + (r1 - r0) * t)
    g = int(g0 + (g1 - g0) * t)
    b = int(b0 + (b1 - b0) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def build_segment_geojson(risk_dna: list[dict]) -> dict:
    features = []
    for seg in risk_dna:
        color = risk_color(seg["composite_risk_score"])
        features.append({
            "type": "Feature",
            "properties": {
                "id": seg["segment_id"],
                "name": seg["name"],
                "highway": seg["highway_type"],
                "score": seg["composite_risk_score"],
                "incidents": seg["total_incidents"],
                "near_miss_rate": seg["near_miss_rate"],
                "anomaly_threshold": seg["anomaly_threshold"],
                "color": color,
                "top_accident_type": max(
                    seg["accident_type_probabilities"],
                    key=seg["accident_type_probabilities"].get
                ),
                "top_accident_prob": max(seg["accident_type_probabilities"].values()),
                "peak_hours": seg["peak_risk_windows"],
                "readiness": seg["readiness_levels"],
                "accident_probs": seg["accident_type_probabilities"],
                "geometry_info": seg["geometry"],
                "weather_risk": seg["weather_risk_multipliers"],
                "hour_risk": seg["hour_relative_risk"],
            },
            "geometry": {
                "type": "Point",
                "coordinates": [seg["center_lon"], seg["center_lat"]],
            },
        })
    return {"type": "FeatureCollection", "features": features}


def build_alert_geojson(events_data: dict) -> dict:
    if not events_data:
        return {"type": "FeatureCollection", "features": []}

    # Deduplicate: keep max score per vehicle
    vehicle_max: dict[str, dict] = {}
    for e in events_data.get("events", []):
        if e["alert_triggered"]:
            vid = e["vehicle_id"]
            if vid not in vehicle_max or e["smoothed_score"] > vehicle_max[vid]["smoothed_score"]:
                vehicle_max[vid] = e

    features = []
    for e in vehicle_max.values():
        level_colors = {
            "SENSING": "#f1c40f",
            "PRELOAD": "#e67e22",
            "SOFT":    "#e74c3c",
            "HARD":    "#8e44ad",
        }
        color = level_colors.get(e["readiness_level"], "#999")
        # We don't have exact lat/lon in events, so we'd use segment center
        # In a real system, vehicle lat/lon would be in the event
        features.append({
            "type": "Feature",
            "properties": {
                "vehicle_id": e["vehicle_id"],
                "score": e["smoothed_score"],
                "level": e["readiness_level"],
                "flags": e["precursor_flags"],
                "color": color,
                "segment": e["segment_name"],
            },
            "geometry": {
                "type": "Point",
                # Dummy coordinates; real system uses vehicle GPS
                "coordinates": [0, 0],
            },
        })
    return {"type": "FeatureCollection", "features": features}


def render_html(
    risk_dna: list[dict],
    events_data: dict,
    center_lat: float,
    center_lon: float,
) -> str:
    seg_geojson = json.dumps(build_segment_geojson(risk_dna))
    summary = events_data.get("summary", {}) if events_data else {}
    summary_json = json.dumps(summary)

    # Precompute hour risk chart data across all segments
    all_hour_risk = {}
    for h in range(24):
        vals = [seg["hour_relative_risk"].get(str(h), 1.0) for seg in risk_dna]
        all_hour_risk[h] = round(sum(vals) / len(vals), 3) if vals else 1.0

    hour_risk_json = json.dumps(all_hour_risk)

    top5 = risk_dna[:5]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Road Risk DNA — Predictive Safety Map</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap" rel="stylesheet"/>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  :root {{
    --bg: #0a0c10;
    --surface: #111318;
    --border: #1e2228;
    --text: #e8eaf0;
    --muted: #6b7280;
    --accent: #00d4ff;
    --warn: #ff6b35;
    --safe: #2ecc71;
    --font-mono: 'Space Mono', monospace;
    --font-sans: 'DM Sans', sans-serif;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}

  body {{
    background: var(--bg);
    color: var(--text);
    font-family: var(--font-sans);
    height: 100vh;
    display: grid;
    grid-template-columns: 380px 1fr;
    grid-template-rows: 56px 1fr;
    overflow: hidden;
  }}

  /* ── Header ── */
  header {{
    grid-column: 1 / -1;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    padding: 0 24px;
    gap: 16px;
  }}

  .logo {{
    font-family: var(--font-mono);
    font-size: 13px;
    letter-spacing: 0.12em;
    color: var(--accent);
    text-transform: uppercase;
  }}

  .tagline {{
    font-size: 12px;
    color: var(--muted);
    flex: 1;
  }}

  .status-bar {{
    display: flex;
    gap: 20px;
    font-family: var(--font-mono);
    font-size: 11px;
  }}

  .stat {{ color: var(--muted); }}
  .stat span {{ color: var(--text); }}

  /* ── Sidebar ── */
  aside {{
    background: var(--surface);
    border-right: 1px solid var(--border);
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 0;
  }}

  aside::-webkit-scrollbar {{ width: 4px; }}
  aside::-webkit-scrollbar-track {{ background: transparent; }}
  aside::-webkit-scrollbar-thumb {{ background: var(--border); border-radius: 2px; }}

  .panel {{
    padding: 20px;
    border-bottom: 1px solid var(--border);
  }}

  .panel-title {{
    font-family: var(--font-mono);
    font-size: 10px;
    letter-spacing: 0.14em;
    color: var(--muted);
    text-transform: uppercase;
    margin-bottom: 14px;
  }}

  /* ── Risk Card (selected segment) ── */
  #risk-card {{ display: none; }}

  .risk-score-ring {{
    display: flex;
    align-items: center;
    gap: 16px;
    margin-bottom: 16px;
  }}

  .score-circle {{
    width: 64px;
    height: 64px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    font-family: var(--font-mono);
    font-size: 18px;
    font-weight: 700;
    border: 3px solid;
  }}

  .seg-name {{
    font-size: 15px;
    font-weight: 600;
    line-height: 1.3;
    margin-bottom: 3px;
  }}

  .seg-meta {{
    font-size: 11px;
    color: var(--muted);
    font-family: var(--font-mono);
  }}

  /* ── Accident type bars ── */
  .type-bars {{ display: flex; flex-direction: column; gap: 6px; margin-bottom: 4px; }}

  .type-row {{
    display: grid;
    grid-template-columns: 110px 1fr 42px;
    align-items: center;
    gap: 8px;
    font-size: 11px;
  }}

  .type-label {{ color: var(--muted); font-family: var(--font-mono); }}

  .bar-track {{
    background: var(--border);
    border-radius: 2px;
    height: 5px;
    overflow: hidden;
  }}

  .bar-fill {{
    height: 100%;
    border-radius: 2px;
    transition: width 0.4s ease;
  }}

  .type-pct {{ color: var(--text); text-align: right; font-family: var(--font-mono); }}

  /* ── Readiness thresholds ── */
  .readiness-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }}

  .readiness-item {{
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 10px;
  }}

  .readiness-label {{
    font-size: 9px;
    font-family: var(--font-mono);
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 2px;
  }}

  .readiness-value {{
    font-size: 15px;
    font-family: var(--font-mono);
    font-weight: 700;
  }}

  /* ── Top risk segments list ── */
  .seg-list {{ display: flex; flex-direction: column; gap: 2px; }}

  .seg-item {{
    display: grid;
    grid-template-columns: 8px 1fr auto;
    align-items: center;
    gap: 10px;
    padding: 8px 10px;
    border-radius: 6px;
    cursor: pointer;
    transition: background 0.15s;
    font-size: 12px;
  }}

  .seg-item:hover {{ background: var(--bg); }}

  .seg-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
  }}

  .seg-score {{
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--muted);
  }}

  /* ── Hour chart ── */
  #hourChart {{ max-height: 120px; }}

  /* ── Legend ── */
  .legend {{
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
  }}

  .legend-item {{
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 10px;
    color: var(--muted);
    font-family: var(--font-mono);
  }}

  .legend-dot {{
    width: 10px;
    height: 10px;
    border-radius: 50%;
    flex-shrink: 0;
  }}

  /* ── Placeholder ── */
  .placeholder {{
    text-align: center;
    padding: 30px 16px;
    color: var(--muted);
    font-size: 12px;
    line-height: 1.6;
  }}

  .placeholder .icon {{
    font-size: 28px;
    margin-bottom: 10px;
    display: block;
  }}

  /* ── Map ── */
  #map {{
    background: #0d0f14;
    z-index: 0;
  }}

  /* ── Tooltip ── */
  .leaflet-tooltip {{
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    font-family: var(--font-mono) !important;
    font-size: 11px !important;
    border-radius: 4px !important;
    padding: 4px 8px !important;
  }}

  .readiness-badge {{
    display: inline-block;
    padding: 2px 7px;
    border-radius: 3px;
    font-family: var(--font-mono);
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-left: 6px;
  }}

  .badge-NORMAL  {{ background: #1a2e1a; color: #2ecc71; }}
  .badge-SENSING {{ background: #2e2a10; color: #f1c40f; }}
  .badge-PRELOAD {{ background: #2e1a0a; color: #e67e22; }}
  .badge-SOFT    {{ background: #2e0f0f; color: #e74c3c; }}
  .badge-HARD    {{ background: #1e0a2e; color: #a855f7; }}

  .divider {{
    height: 1px;
    background: var(--border);
    margin: 12px 0;
  }}

  .weather-grid {{
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }}

  .weather-chip {{
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 4px 8px;
    font-size: 10px;
    font-family: var(--font-mono);
    display: flex;
    gap: 5px;
    align-items: center;
  }}

  .weather-mult {{ color: var(--warn); font-weight: 700; }}
</style>
</head>
<body>

<header>
  <div class="logo">⬡ Road Risk DNA</div>
  <div class="tagline">Predictive Safety Field — Location-Anchored Risk Scoring</div>
  <div class="status-bar">
    <div class="stat">Segments <span>{len(risk_dna)}</span></div>
    <div class="stat">Alerts <span>{summary.get('alerts_triggered', 0)}</span></div>
    <div class="stat">Alert Rate <span>{summary.get('alert_rate_pct', 0)}%</span></div>
    <div class="stat">Mean Score <span>{summary.get('mean_anomaly_score', '—')}</span></div>
  </div>
</header>

<aside>
  <!-- Selected segment panel -->
  <div class="panel" id="risk-card">
    <div class="panel-title">Segment Risk DNA</div>

    <div class="risk-score-ring">
      <div class="score-circle" id="card-circle">—</div>
      <div>
        <div class="seg-name" id="card-name">—</div>
        <div class="seg-meta" id="card-meta">—</div>
      </div>
    </div>

    <div class="panel-title" style="margin-bottom:10px">Accident Type Probabilities</div>
    <div class="type-bars" id="card-type-bars"></div>

    <div class="divider"></div>

    <div class="panel-title" style="margin-bottom:10px">Weather Risk Multipliers</div>
    <div class="weather-grid" id="card-weather"></div>

    <div class="divider"></div>

    <div class="panel-title" style="margin-bottom:10px">Graduated Readiness Thresholds</div>
    <div class="readiness-grid" id="card-readiness"></div>
  </div>

  <!-- Default placeholder -->
  <div class="panel" id="placeholder">
    <div class="placeholder">
      <span class="icon">🗺️</span>
      Click any circle on the map to inspect its <strong>Risk DNA</strong> — historical accident patterns, precursor thresholds, and weather multipliers.
    </div>
  </div>

  <!-- Hour risk chart -->
  <div class="panel">
    <div class="panel-title">Network-Wide Hour Risk Profile</div>
    <canvas id="hourChart"></canvas>
  </div>

  <!-- Top risk segments -->
  <div class="panel">
    <div class="panel-title">Highest Risk Segments</div>
    <div class="seg-list" id="top-seg-list"></div>
  </div>

  <!-- Legend -->
  <div class="panel">
    <div class="panel-title">Risk Score Legend</div>
    <div class="legend">
      <div class="legend-item"><div class="legend-dot" style="background:#2ecc71"></div>0–25 Low</div>
      <div class="legend-item"><div class="legend-dot" style="background:#f1c40f"></div>25–50 Moderate</div>
      <div class="legend-item"><div class="legend-dot" style="background:#e67e22"></div>50–75 High</div>
      <div class="legend-item"><div class="legend-dot" style="background:#e74c3c"></div>75–90 Critical</div>
      <div class="legend-item"><div class="legend-dot" style="background:#8e44ad"></div>90+ Extreme</div>
    </div>
  </div>
</aside>

<div id="map"></div>

<script>
const SEGMENTS = {seg_geojson};
const HOUR_RISK = {hour_risk_json};
const CENTER = [{center_lat}, {center_lon}];

// ── Map init ──────────────────────────────────────────────────────────────────
const map = L.map('map', {{
  center: CENTER,
  zoom: 14,
  zoomControl: true,
}});

L.tileLayer('https://{{s}}.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}{{r}}.png', {{
  attribution: '© OpenStreetMap contributors © CARTO',
  subdomains: 'abcd',
  maxZoom: 19,
}}).addTo(map);

// ── Plot segments ─────────────────────────────────────────────────────────────
const markers = {{}};

SEGMENTS.features.forEach(f => {{
  const p = f.properties;
  const [lon, lat] = f.geometry.coordinates;
  const radius = 8 + p.score / 12;

  const circle = L.circleMarker([lat, lon], {{
    radius,
    fillColor: p.color,
    fillOpacity: 0.85,
    color: p.color,
    weight: 1.5,
    opacity: 0.9,
  }}).addTo(map);

  circle.bindTooltip(`${{p.name}} — ${{p.score.toFixed(1)}}`, {{sticky: true}});
  circle.on('click', () => showRiskCard(p));
  markers[p.id] = circle;
}});

// ── Risk card ─────────────────────────────────────────────────────────────────
function showRiskCard(p) {{
  document.getElementById('placeholder').style.display = 'none';
  const card = document.getElementById('risk-card');
  card.style.display = 'block';

  // Score circle
  const circle = document.getElementById('card-circle');
  circle.textContent = p.score.toFixed(0);
  circle.style.borderColor = p.color;
  circle.style.color = p.color;

  document.getElementById('card-name').textContent = p.name;
  document.getElementById('card-meta').innerHTML =
    `${{p.highway}} &nbsp;·&nbsp; ${{p.incidents}} incidents &nbsp;·&nbsp; near-miss rate ${{(p.near_miss_rate * 100).toFixed(0)}}%`;

  // Accident type bars
  const typeColors = {{
    rear_end: '#3498db',
    sideswipe: '#9b59b6',
    angle: '#e67e22',
    head_on: '#e74c3c',
    pedestrian: '#1abc9c',
    fixed_object: '#95a5a6',
  }};

  const probs = p.accident_probs;
  const sorted = Object.entries(probs).sort((a, b) => b[1] - a[1]);
  const barsEl = document.getElementById('card-type-bars');
  barsEl.innerHTML = sorted.map(([type, prob]) => {{
    const pct = (prob * 100).toFixed(1);
    const w = (prob * 100).toFixed(0);
    const color = typeColors[type] || '#999';
    const label = type.replace('_', ' ');
    return `<div class="type-row">
      <span class="type-label">${{label}}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${{w}}%;background:${{color}}"></div></div>
      <span class="type-pct">${{pct}}%</span>
    </div>`;
  }}).join('');

  // Weather
  const weatherEl = document.getElementById('card-weather');
  const wIcons = {{clear:'☀️', rain:'🌧️', fog:'🌫️', snow:'❄️', ice:'🧊'}};
  weatherEl.innerHTML = Object.entries(p.weather_risk).map(([w, m]) =>
    `<div class="weather-chip">${{wIcons[w] || ''}} ${{w}} <span class="weather-mult">×${{m.toFixed(2)}}</span></div>`
  ).join('');

  // Readiness
  const readEl = document.getElementById('card-readiness');
  const rLabels = {{
    heightened_sensing: 'Sensing',
    preload_actuators: 'Preload',
    soft_intervention: 'Soft',
    hard_intervention: 'Hard',
  }};
  const rColors = {{
    heightened_sensing: '#f1c40f',
    preload_actuators: '#e67e22',
    soft_intervention: '#e74c3c',
    hard_intervention: '#8e44ad',
  }};
  readEl.innerHTML = Object.entries(p.readiness).map(([k, v]) =>
    `<div class="readiness-item">
      <div class="readiness-label">${{rLabels[k] || k}}</div>
      <div class="readiness-value" style="color:${{rColors[k] || '#fff'}}">${{(v * 100).toFixed(0)}}%</div>
    </div>`
  ).join('');
}}

// ── Hour risk chart ───────────────────────────────────────────────────────────
const ctx = document.getElementById('hourChart').getContext('2d');
new Chart(ctx, {{
  type: 'bar',
  data: {{
    labels: Array.from({{length: 24}}, (_, i) => i % 6 === 0 ? `${{i}}h` : ''),
    datasets: [{{
      data: Object.values(HOUR_RISK),
      backgroundColor: Object.values(HOUR_RISK).map(v =>
        v > 1.5 ? 'rgba(231,76,60,0.7)' : v > 1.2 ? 'rgba(230,126,34,0.7)' : 'rgba(46,204,113,0.5)'
      ),
      borderRadius: 2,
      borderSkipped: false,
    }}],
  }},
  options: {{
    responsive: true,
    plugins: {{ legend: {{ display: false }} }},
    scales: {{
      x: {{ grid: {{ color: '#1e2228' }}, ticks: {{ color: '#6b7280', font: {{ size: 9 }} }} }},
      y: {{ grid: {{ color: '#1e2228' }}, ticks: {{ color: '#6b7280', font: {{ size: 9 }} }}, min: 0 }},
    }},
  }},
}});

// ── Top segment list ──────────────────────────────────────────────────────────
const listEl = document.getElementById('top-seg-list');
const top5 = SEGMENTS.features.slice(0, 5);
listEl.innerHTML = top5.map((f, i) => {{
  const p = f.properties;
  return `<div class="seg-item" onclick='showRiskCard(${{JSON.stringify(p).replace(/'/g,"&#39;")}})'>
    <div class="seg-dot" style="background:${{p.color}}"></div>
    <span>${{p.name}}</span>
    <span class="seg-score">${{p.score.toFixed(1)}}</span>
  </div>`;
}}).join('');
</script>
</body>
</html>"""


def build_visualizer(dna_path: str, events_path: str, out_path: str):
    with open(dna_path) as f:
        risk_dna = json.load(f)

    events_data = {}
    try:
        with open(events_path) as f:
            events_data = json.load(f)
    except FileNotFoundError:
        pass

    if not risk_dna:
        print("No Risk DNA data found.")
        return

    center_lat = sum(s["center_lat"] for s in risk_dna) / len(risk_dna)
    center_lon = sum(s["center_lon"] for s in risk_dna) / len(risk_dna)

    html = render_html(risk_dna, events_data, center_lat, center_lon)

    import os
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(html)
    print(f"✅ Map saved to {out_path}")
    print(f"   Open in browser: open {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dna", default="output/risk_dna.json")
    parser.add_argument("--events", default="output/precursor_events.json")
    parser.add_argument("--out", default="output/map.html")
    args = parser.parse_args()
    build_visualizer(args.dna, args.events, args.out)
