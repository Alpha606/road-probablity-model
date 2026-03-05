"""
api_check.py — Crash Data API Diagnostics
==========================================
Tests every public crash data API endpoint we rely on,
shows exactly why each is failing and what to do about it.

Usage:
    python api_check.py
    python api_check.py --lat 19.076 --lon 72.8777   # Mumbai
"""

import requests
import json
import argparse
import sys
import math

RESET  = "\033[0m"
BOLD   = "\033[1m"
RED    = "\033[91m"
YELLOW = "\033[93m"
GREEN  = "\033[92m"
CYAN   = "\033[96m"
DIM    = "\033[2m"

def ok(msg):   print(f"  \033[92m✓\033[0m  {msg}")
def fail(msg): print(f"  \033[91m✗\033[0m  {msg}")
def warn(msg): print(f"  \033[93m⚠\033[0m  {msg}")
def info(msg): print(f"  \033[2m·\033[0m  {msg}")
def header(msg):
    print(f"\n{BOLD}{CYAN}{msg}{RESET}")
    print(f"{CYAN}{'─' * len(msg)}{RESET}")


def check_internet():
    header("0 — Basic Internet Connectivity")
    targets = [
        ("Google DNS",     "https://8.8.8.8",           False),
        ("Google",         "https://www.google.com",     True),
        ("GitHub",         "https://github.com",         True),
    ]
    any_ok = False
    for name, url, verify in targets:
        try:
            r = requests.get(url, timeout=5, verify=verify)
            ok(f"{name} reachable  ({r.status_code})")
            any_ok = True
        except requests.exceptions.SSLError as e:
            warn(f"{name} SSL error — {e}")
        except requests.exceptions.ConnectionError:
            fail(f"{name} unreachable")
        except Exception as e:
            fail(f"{name} — {type(e).__name__}: {e}")
    return any_ok


def check_nhtsa_socrata(lat, lon, radius_m=2000):
    header("1 — NHTSA FARS via BTS ArcGIS FeatureServer (geodata.bts.gov)")
    info("Dataset: FARS Fatal Motor Vehicle Accidents 2021-2023 — no API key required")
    info("URL: https://services.arcgis.com/xOi1kZaI0eWDREZv/.../FeatureServer/0/query")
    info("NOTE: Socrata endpoint (data.transportation.gov/resource/9bhg-hcku) returned 404 — dead")
    info("NOTE: CrashViewer (crashviewer.nhtsa.dot.gov) returns 403 — WAF blocks scripts")

    r_deg_lat = radius_m / 111_000
    r_deg_lon = radius_m / (111_000 * math.cos(math.radians(lat)))
    min_lat, max_lat = lat - r_deg_lat, lat + r_deg_lat
    min_lon, max_lon = lon - r_deg_lon, lon + r_deg_lon

    # BTS ArcGIS endpoint — the correct live endpoint as of 2025
    # (Socrata 9bhg-hcku = 404 dead, CrashViewer = 403 WAF blocked)
    arcgis_url = "https://services.arcgis.com/xOi1kZaI0eWDREZv/arcgis/rest/services/NTAD_Fatality_Analysis_Reporting_System_2023/FeatureServer/0/query"
    envelope = f"{min_lon},{min_lat},{max_lon},{max_lat}"

    # Test 1: connectivity
    print()
    info("Test 1: Connectivity to services.arcgis.com...")
    try:
        r = requests.get("https://services.arcgis.com", timeout=8)
        ok(f"ArcGIS reachable  (HTTP {r.status_code})")
    except Exception as e:
        fail(f"Cannot reach services.arcgis.com — {type(e).__name__}: {e}")
        return False

    # Test 2: FeatureServer metadata — check layer exists and has lat/lon fields
    print()
    info("Test 2: FARS 2023 FeatureServer layer metadata...")
    meta_url = arcgis_url.replace("/query", "")
    try:
        r = requests.get(meta_url, params={"f": "json"}, timeout=10)
        info(f"HTTP {r.status_code}")
        if r.status_code == 200:
            data = r.json()
            name = data.get("name", "?")
            ok(f"Layer alive: {name}")
            fields = [f["name"] for f in data.get("fields", [])]
            info(f"Fields: {fields[:12]}")
            if "LATITUDE" in fields and "LONGITUD" in fields:
                ok("Has LATITUDE + LONGITUD fields ✓")
            else:
                warn(f"Expected LATITUDE/LONGITUD, found: {fields}")
        else:
            fail(f"HTTP {r.status_code}: {r.text[:200]}")
            return False
    except Exception as e:
        fail(f"{type(e).__name__}: {e}")
        return False

    # Test 3: spatial bounding box query
    print()
    info(f"Test 3: Spatial query for ({lat:.4f}, {lon:.4f}) ±{radius_m}m...")
    try:
        r = requests.get(arcgis_url, params={
            "geometry":          envelope,
            "geometryType":      "esriGeometryEnvelope",
            "inSR":              "4326",
            "spatialRel":        "esriSpatialRelIntersects",
            "outFields":         "LATITUDE,LONGITUD,HOUR,MAN_COLLNAME,INJ_SEV",
            "returnGeometry":    "false",
            "resultRecordCount": "5",
            "f":                 "json",
        }, timeout=20)
        info(f"HTTP {r.status_code}")
        if r.status_code == 200:
            data = r.json()
            features = data.get("features", [])
            if features:
                ok(f"Query returned {len(features)} records in bounding box ✓")
                s = features[0]["attributes"]
                info(f"Sample: LAT={s.get('LATITUDE','?')}  LON={s.get('LONGITUD','?')}  "
                     f"HOUR={s.get('HOUR','?')}  TYPE={s.get('MAN_COLLNAME','?')}")
                return True
            else:
                warn("0 records in bounding box")
                info("→ FARS is US-only. Non-US coordinates return 0.")
                info("→ Test with SF: python api_check.py --lat 37.7749 --lon -122.4194")
                return "empty"
        else:
            fail(f"HTTP {r.status_code}: {r.text[:300]}")
    except Exception as e:
        fail(f"{type(e).__name__}: {e}")

    return False


def check_nhtsa_crashviewer(lat, lon):
    header("2 — NHTSA CrashViewer API (crashviewer.nhtsa.dot.gov)")
    info("State-level FARS data — no API key required")
    info("URL: https://crashviewer.nhtsa.dot.gov/CrashAPI/crashes/GetCrashesByLocation")

    print()
    info("Test 1: Site connectivity...")
    try:
        r = requests.get("https://crashviewer.nhtsa.dot.gov", timeout=8)
        ok(f"Site reachable  (HTTP {r.status_code})")
    except Exception as e:
        fail(f"Cannot reach crashviewer.nhtsa.dot.gov — {type(e).__name__}: {e}")
        return False

    print()
    info("Test 2: GetCrashesByLocation endpoint (CA, 2022)...")
    url = "https://crashviewer.nhtsa.dot.gov/CrashAPI/crashes/GetCrashesByLocation"
    params = {"fromCaseYear": 2022, "toCaseYear": 2022, "state": 6, "format": "json"}
    try:
        r = requests.get(url, params=params, timeout=15)
        info(f"HTTP {r.status_code}")
        if r.status_code == 200:
            try:
                data = r.json()
                if isinstance(data, list) and data:
                    ok(f"Returned {len(data)} records")
                    info(f"Keys: {list(data[0].keys())[:6]}")
                    # Check if lat/lon fields exist
                    has_lat = any("lat" in k.lower() or "latitude" in k.lower() for k in data[0].keys())
                    has_lon = any("lon" in k.lower() or "longitude" in k.lower() for k in data[0].keys())
                    if has_lat and has_lon:
                        ok("Has lat/lon fields — can be filtered to bounding box")
                    else:
                        warn(f"No lat/lon fields found — cannot filter by coordinates")
                        info(f"Available fields: {list(data[0].keys())}")
                elif isinstance(data, dict):
                    warn(f"Got dict response (possible error): {str(data)[:200]}")
                else:
                    warn("Empty response")
            except Exception as e:
                fail(f"JSON parse error: {e}")
                info(f"Raw response: {r.text[:300]}")
        else:
            fail(f"HTTP {r.status_code}: {r.text[:300]}")
    except Exception as e:
        fail(f"{type(e).__name__}: {e}")

    return False


def check_osm(lat, lon, radius_m=500):
    header("3 — OpenStreetMap Overpass API")
    info("Road geometry — no API key required")

    endpoints = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    ]

    query = f"""
    [out:json][timeout:10];
    way["highway"~"primary|secondary"](around:{radius_m},{lat},{lon});
    out 3;
    """

    for url in endpoints:
        short = url.split("/")[2]
        print()
        info(f"Trying {short}...")
        try:
            r = requests.post(url, data={"data": query}, timeout=15)
            if r.status_code == 200:
                data = r.json()
                elements = data.get("elements", [])
                ok(f"{short} → {len(elements)} road elements returned")
                return url
            else:
                warn(f"{short} → HTTP {r.status_code}")
        except Exception as e:
            fail(f"{short} → {type(e).__name__}: {e}")

    fail("All Overpass endpoints unreachable")
    return None


def check_international_alternatives(lat, lon):
    header("4 — International Crash Data Alternatives")
    info("NHTSA FARS is US-only. For other countries:")
    print()

    is_india = (8 <= lat <= 37 and 68 <= lon <= 97)
    is_uk    = (49 <= lat <= 61 and -8 <= lon <= 2)
    is_eu    = (36 <= lat <= 71 and -10 <= lon <= 40)

    if is_india:
        info(f"📍 Detected: India ({lat:.2f}, {lon:.2f})")
        print()

        # iRASTE / DATAMEET
        header_inline = lambda s: print(f"\n  {BOLD}{s}{RESET}")
        header_inline("Option A — data.gov.in (Indian Open Data)")
        info("Road accidents: https://data.gov.in/catalog/road-accidents-india")
        info("No API key needed for CSV download")
        info("→ Has state/district level data, not lat/lon — needs geocoding step")

        header_inline("Option B — Open City Data (Mumbai MCGM)")
        info("Mumbai: https://portal.mcgm.gov.in  (inconsistent availability)")

        header_inline("Option C — OSM-based near-miss proxy")
        info("Use road geometry features as accident risk proxy:")
        info("  - Narrow roads (< 5m width)")
        info("  - Uncontrolled intersections")
        info("  - Speed bumps / hazard markers in OSM tags")
        info("→ This is what our geometry prior does — already implemented")

        # Test data.gov.in
        print()
        info("Testing data.gov.in connectivity...")
        try:
            r = requests.get("https://data.gov.in", timeout=8)
            ok(f"data.gov.in reachable  (HTTP {r.status_code})")

            # Try their API
            r2 = requests.get(
                "https://data.gov.in/api/datastore/resource.json",
                params={"resource_id": "6176b7d0-7061-4b84-a3e8-f7884e4dd6d2", "limit": 5},
                timeout=10,
            )
            info(f"Road accidents dataset: HTTP {r2.status_code}")
            if r2.status_code == 200:
                ok("data.gov.in API works — but needs API key for full access")
                info("→ Register free at https://data.gov.in/user/register")
            elif r2.status_code == 401:
                warn("data.gov.in requires API key")
                info("→ Free registration at https://data.gov.in/user/register")
                info("→ Add to request: api-key=YOUR_KEY")
        except Exception as e:
            fail(f"data.gov.in unreachable — {type(e).__name__}")

    elif is_uk:
        info(f"📍 Detected: UK ({lat:.2f}, {lon:.2f})")
        info("→ UK STATS19: https://data.gov.uk/dataset/cb7ae6f0-4be6-4935-9277-47e5ce24a11f")
        info("→ No API key needed, direct CSV download")
        info("→ Has exact lat/lon coordinates")

    elif is_eu:
        info(f"📍 Detected: Europe ({lat:.2f}, {lon:.2f})")
        info("→ European Road Safety Observatory: https://road-safety.transport.ec.europa.eu")
        info("→ Individual country open data portals vary by country")

    else:
        info(f"📍 Coordinates: ({lat:.2f}, {lon:.2f})")
        info("→ WHO Global Status Report on Road Safety: aggregate data only")
        info("→ OpenStreetMap geometry-based proxy is the best available option")
        info("→ Our geometry prior handles this case already")

    print()
    info("Option D — Synthetic data (current fallback)")
    info("Our synthetic data is NHTSA-distribution-matched and scales with area.")
    info("For a blog demo, this is sufficient and honestly labelled.")


def print_summary(results: dict):
    header("SUMMARY & RECOMMENDATIONS")
    print()

    if results.get("internet") is False:
        fail("No internet connection — all APIs will fail")
        info("→ Check your network. Run again once connected.")
        return

    socrata = results.get("socrata")
    osm     = results.get("osm")

    if socrata is True:
        ok("NHTSA FARS (Socrata) works → real US crash data will load")
    elif socrata == "empty":
        warn("NHTSA FARS reachable but returns 0 records for this location")
        info("→ US-only dataset. Use geometry prior for international locations.")
    else:
        fail("NHTSA FARS unavailable")
        info("→ No API key needed — this is a connectivity or endpoint issue")

    if osm:
        ok(f"OSM Overpass works via {osm.split('/')[2]}")
    else:
        fail("All OSM Overpass endpoints unreachable")
        info("→ Road geometry will use synthetic fallback")

    print()
    info("Current model behaviour for your location:")
    lat = results.get("lat", 37.77)
    is_india = (8 <= lat <= 37)
    if is_india:
        info("  Mumbai/India → NHTSA returns 0 records (expected, US-only)")
        info("  → Geometry prior is your best crash proxy for now")
        info("  → data.gov.in has Indian road accident data if you want to integrate it")
    else:
        info("  US location → NHTSA should return real data if connectivity is OK")


def main():
    parser = argparse.ArgumentParser(description="Crash API Diagnostics")
    parser.add_argument("--lat", type=float, default=37.7749)
    parser.add_argument("--lon", type=float, default=-122.4194)
    args = parser.parse_args()

    print(f"\n{BOLD}{CYAN}╔══════════════════════════════════════════╗")
    print(f"║   Crash Data API Diagnostics             ║")
    print(f"║   lat={args.lat:.4f}  lon={args.lon:.4f}     ║")
    print(f"╚══════════════════════════════════════════╝{RESET}")

    results = {"lat": args.lat, "lon": args.lon}

    results["internet"] = check_internet()
    results["socrata"]  = check_nhtsa_socrata(args.lat, args.lon)
    check_nhtsa_crashviewer(args.lat, args.lon)
    results["osm"]      = check_osm(args.lat, args.lon)
    check_international_alternatives(args.lat, args.lon)
    print_summary(results)
    print()


if __name__ == "__main__":
    main()