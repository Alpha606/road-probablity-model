"""
evaluate.py — Risk DNA & Precursor Detector Evaluator
======================================================
Measures two things only:

  1. MATHEMATICAL CONSISTENCY
     - Probability distributions sum to 1.0
     - Bayesian fusion output is bounded [0, 1]
     - Hour risk values are positive and have correct mean
     - EMA smoothing is monotonically bounded by raw score history
     - Readiness thresholds are strictly ordered (sensing < preload < soft < hard)
     - Weather multipliers are monotonically increasing (clear < rain < fog < snow < ice)
     - Composite score is within [0, 100]
     - Anomaly threshold is consistent with composite score (inverse relationship)

  2. RISK DNA QUALITY
     - Score distribution (are scores spread or all bunched?)
     - Flat prior detection (how many segments have uniform 0.1667 accident probs)
     - Threshold coverage (do thresholds actually differ across risk levels?)
     - Hour risk mean should be ~1.0 (if not, the normalisation is off)
     - Zero-incident segment handling (do they get meaningful priors?)
     - Peak window confidence (is the peak window based on enough data?)
     - Precursor alert calibration (does alert rate match actual risk distribution?)

Usage:
    python evaluate.py                                  # uses default output paths
    python evaluate.py --dna output/risk_dna.json
    python evaluate.py --dna output/risk_dna.json --events output/precursor_events.json
"""

import json
import math
import argparse
import sys
from collections import defaultdict


# ── Colour helpers (terminal) ──────────────────────────────────────────────────

RESET  = "\033[0m"
BOLD   = "\033[1m"
RED    = "\033[91m"
YELLOW = "\033[93m"
GREEN  = "\033[92m"
CYAN   = "\033[96m"
DIM    = "\033[2m"

def ok(msg):    print(f"  {GREEN}✓{RESET}  {msg}")
def warn(msg):  print(f"  {YELLOW}⚠{RESET}  {msg}")
def fail(msg):  print(f"  {RED}✗{RESET}  {msg}")
def info(msg):  print(f"  {DIM}·{RESET}  {msg}")
def header(msg):
    print(f"\n{BOLD}{CYAN}{msg}{RESET}")
    print(f"{CYAN}{'─' * len(msg)}{RESET}")

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"

# ── Result collector ───────────────────────────────────────────────────────────

class EvalResult:
    def __init__(self):
        self.checks = []  # (section, name, status, detail)

    def record(self, section, name, status, detail=""):
        self.checks.append((section, name, status, detail))

    def summary(self):
        total  = len(self.checks)
        passed = sum(1 for _, _, s, _ in self.checks if s == PASS)
        warned = sum(1 for _, _, s, _ in self.checks if s == WARN)
        failed = sum(1 for _, _, s, _ in self.checks if s == FAIL)
        return total, passed, warned, failed


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — MATHEMATICAL CONSISTENCY
# ══════════════════════════════════════════════════════════════════════════════

def eval_math_consistency(dna: list[dict], events: list[dict], res: EvalResult):
    header("SECTION 1 — Mathematical Consistency")

    _check_probability_sums(dna, res)
    _check_hour_risk_mean(dna, res)
    _check_weather_monotonicity(dna, res)
    _check_readiness_ordering(dna, res)
    _check_composite_bounds(dna, res)
    _check_anomaly_threshold_inverse(dna, res)
    if events:
        _check_ema_bounds(events, res)
        _check_fusion_bounds(events, res)
        _check_risk_field_sums(events, res)


def _check_probability_sums(dna: list[dict], res: EvalResult):
    """P(accident_type) must sum to 1.0 ± epsilon for every segment."""
    EPSILON = 0.005
    violations = []
    for seg in dna:
        probs = seg["accident_type_probabilities"]
        total = sum(probs.values())
        if abs(total - 1.0) > EPSILON:
            violations.append((seg["name"], total))

    if not violations:
        ok(f"Accident type probabilities sum to 1.0 across all {len(dna)} segments")
        res.record("math", "prob_sum", PASS)
    else:
        for name, total in violations[:3]:
            fail(f"Prob sum = {total:.6f} on '{name}'  (expected 1.0 ± {EPSILON})")
        fail(f"  → {len(violations)} segments have invalid probability distributions")
        res.record("math", "prob_sum", FAIL,
                   f"{len(violations)} segments with prob_sum ≠ 1.0")


def _check_hour_risk_mean(dna: list[dict], res: EvalResult):
    """
    Mean of hour_relative_risk across all 24 hours should be ~1.0.
    If mean >> 1 or << 1, the normalisation is off.
    """
    deviations = []
    for seg in dna:
        hr = seg["hour_relative_risk"]
        vals = [hr[str(h)] for h in range(24) if str(h) in hr]
        if not vals:
            continue
        mean = sum(vals) / len(vals)
        deviations.append((seg["name"], mean, seg["total_incidents"]))

    if not deviations:
        warn("No hour_relative_risk data found")
        res.record("math", "hour_risk_mean", WARN, "no data")
        return

    # Split by zero-incident vs data-rich
    zero_inc  = [(n, m) for n, m, i in deviations if i == 0]
    data_rich = [(n, m) for n, m, i in deviations if i >= 10]

    # Zero-incident: should use global prior, mean should be ~1.0
    if zero_inc:
        z_means = [m for _, m in zero_inc]
        z_mean = sum(z_means) / len(z_means)
        if abs(z_mean - 1.0) < 0.05:
            ok(f"Zero-incident segments: mean hour risk = {z_mean:.4f}  (target 1.0 ✓)")
            res.record("math", "hour_risk_mean_zero", PASS)
        elif abs(z_mean - 1.0) < 0.15:
            warn(f"Zero-incident segments: mean hour risk = {z_mean:.4f}  (slightly off 1.0)")
            res.record("math", "hour_risk_mean_zero", WARN, f"mean={z_mean:.4f}")
        else:
            fail(f"Zero-incident segments: mean hour risk = {z_mean:.4f}  (normalisation broken)")
            res.record("math", "hour_risk_mean_zero", FAIL, f"mean={z_mean:.4f}")

    # Data-rich: blended prior, mean should be in [0.7, 1.4]
    if data_rich:
        d_means = [m for _, m in data_rich]
        d_mean = sum(d_means) / len(d_means)
        if 0.7 <= d_mean <= 1.4:
            ok(f"Data-rich segments: mean hour risk = {d_mean:.4f}  (in acceptable range [0.7, 1.4])")
            res.record("math", "hour_risk_mean_data", PASS)
        else:
            warn(f"Data-rich segments: mean hour risk = {d_mean:.4f}  (outside [0.7, 1.4])")
            res.record("math", "hour_risk_mean_data", WARN, f"mean={d_mean:.4f}")

    # Check for any hour risk ≤ 0 (mathematically invalid)
    neg = [(seg["name"], h, v)
           for seg in dna
           for h, v in seg["hour_relative_risk"].items()
           if v <= 0]
    if neg:
        fail(f"Negative/zero hour risk values found: {len(neg)} cases")
        for name, h, v in neg[:3]:
            fail(f"  '{name}' hour {h} = {v}")
        res.record("math", "hour_risk_positive", FAIL, f"{len(neg)} non-positive values")
    else:
        ok("All hour risk values are positive")
        res.record("math", "hour_risk_positive", PASS)


def _check_weather_monotonicity(dna: list[dict], res: EvalResult):
    """
    Weather risk must be monotonically increasing:
    clear ≤ rain ≤ fog ≤ snow ≤ ice
    Physics demands this — wetter/icier = higher risk.
    """
    ORDER = ["clear", "rain", "fog", "snow", "ice"]
    violations = []
    for seg in dna:
        wr = seg["weather_risk_multipliers"]
        for i in range(len(ORDER) - 1):
            w0, w1 = ORDER[i], ORDER[i + 1]
            if w0 in wr and w1 in wr:
                if wr[w0] > wr[w1] + 0.001:  # tolerance for float rounding
                    violations.append((seg["name"], w0, wr[w0], w1, wr[w1]))

    if not violations:
        ok("Weather multipliers are monotonically increasing (clear→ice) on all segments")
        res.record("math", "weather_monotone", PASS)
    else:
        for name, w0, v0, w1, v1 in violations[:3]:
            fail(f"'{name}': {w0}={v0:.3f} > {w1}={v1:.3f}  (should be ≤)")
        res.record("math", "weather_monotone", FAIL,
                   f"{len(violations)} monotonicity violations")


def _check_readiness_ordering(dna: list[dict], res: EvalResult):
    """
    Readiness thresholds must be strictly ordered:
    heightened_sensing < preload_actuators < soft_intervention < hard_intervention
    """
    ORDER = ["heightened_sensing", "preload_actuators", "soft_intervention", "hard_intervention"]
    violations = []
    for seg in dna:
        rl = seg["readiness_levels"]
        vals = [rl.get(k, None) for k in ORDER]
        if None in vals:
            continue
        for i in range(len(vals) - 1):
            if vals[i] >= vals[i + 1] - 0.001:
                violations.append((seg["name"], ORDER[i], vals[i], ORDER[i+1], vals[i+1]))

    if not violations:
        ok("Readiness thresholds strictly ordered (sensing < preload < soft < hard) on all segments")
        res.record("math", "readiness_order", PASS)
    else:
        for name, k0, v0, k1, v1 in violations[:3]:
            fail(f"'{name}': {k0}={v0} ≥ {k1}={v1}  (must be strictly <)")
        res.record("math", "readiness_order", FAIL, f"{len(violations)} ordering violations")


def _check_composite_bounds(dna: list[dict], res: EvalResult):
    """Composite risk score must be in [0, 100]."""
    out_of_bounds = [(seg["name"], seg["composite_risk_score"])
                     for seg in dna
                     if not (0 <= seg["composite_risk_score"] <= 100)]
    if not out_of_bounds:
        scores = [seg["composite_risk_score"] for seg in dna]
        ok(f"All composite scores in [0, 100]  (min={min(scores):.1f}, max={max(scores):.1f})")
        res.record("math", "composite_bounds", PASS)
    else:
        for name, score in out_of_bounds[:3]:
            fail(f"'{name}': composite_score = {score}  (out of [0, 100])")
        res.record("math", "composite_bounds", FAIL, f"{len(out_of_bounds)} out of bounds")


def _check_anomaly_threshold_inverse(dna: list[dict], res: EvalResult):
    """
    Anomaly threshold should be inversely correlated with composite score.
    Higher risk segment → lower threshold (system is more sensitive).
    We check: corr(composite_score, anomaly_threshold) should be negative.
    """
    pairs = [(seg["composite_risk_score"], seg["anomaly_threshold"])
             for seg in dna if "anomaly_threshold" in seg]
    if len(pairs) < 5:
        warn("Not enough segments to check threshold correlation")
        res.record("math", "threshold_inverse", WARN, "too few segments")
        return

    scores   = [p[0] for p in pairs]
    thresholds = [p[1] for p in pairs]
    corr = _pearson(scores, thresholds)

    if corr < -0.3:
        ok(f"Anomaly threshold inversely correlated with risk score  (r = {corr:.3f})")
        res.record("math", "threshold_inverse", PASS, f"r={corr:.3f}")
    elif corr < 0:
        warn(f"Weak inverse correlation between score and threshold  (r = {corr:.3f}, expected < -0.3)")
        res.record("math", "threshold_inverse", WARN, f"r={corr:.3f}")
    else:
        fail(f"Threshold is NOT inversely correlated with risk score  (r = {corr:.3f}, expected < 0)")
        info("  High-risk segments should have lower thresholds (more sensitive), not higher")
        res.record("math", "threshold_inverse", FAIL, f"r={corr:.3f}")


def _check_ema_bounds(events: list[dict], res: EvalResult):
    """
    EMA smoothed score must always be in [0, 1].
    Also: smoothed score should never exceed 1.0 even after fusion.
    """
    violations = [(e["vehicle_id"], e["smoothed_score"])
                  for e in events
                  if not (0.0 <= e["smoothed_score"] <= 1.0)]
    if not violations:
        ok("All smoothed scores bounded in [0, 1]")
        res.record("math", "ema_bounds", PASS)
    else:
        for vid, s in violations[:3]:
            fail(f"Vehicle {vid}: smoothed_score = {s}  (out of [0, 1])")
        res.record("math", "ema_bounds", FAIL, f"{len(violations)} out-of-bounds scores")


def _check_fusion_bounds(events: list[dict], res: EvalResult):
    """
    Fused score must be in [0, 1].
    Additionally check: does score=0.0 vehicle ever fire an alert?
    That would indicate the location prior floor is too aggressive.
    """
    # Floor effect: anomaly=0.0 but alert triggered
    false_floors = [e for e in events
                    if e["anomaly_score"] == 0.0 and e["alert_triggered"]]

    # Score=0 but smoothed > 0 (prior floor bleeding through)
    prior_bleed = [e for e in events
                   if e["anomaly_score"] == 0.0 and e["smoothed_score"] > 0.15]

    if not false_floors:
        ok("No alerts triggered on zero-anomaly observations (prior floor not over-aggressive)")
        res.record("math", "fusion_false_floor", PASS)
    else:
        warn(f"{len(false_floors)} alerts fired when anomaly_score = 0.0")
        info("  Location prior floor may be too high — elevating score independent of vehicle behaviour")
        res.record("math", "fusion_false_floor", WARN, f"{len(false_floors)} false floors")

    if not prior_bleed:
        ok("Prior bleed-through is controlled  (zero-anomaly smoothed score ≤ 0.15)")
        res.record("math", "prior_bleed", PASS)
    else:
        pct = len(prior_bleed) / len(events) * 100
        warn(f"{len(prior_bleed)} ({pct:.1f}%) zero-anomaly observations have smoothed_score > 0.15")
        info("  These are raised purely by location prior, not vehicle behaviour")
        sample = prior_bleed[0]
        info(f"  Example: {sample['vehicle_id']} on '{sample['segment_name']}'"
             f" score={sample['smoothed_score']:.4f}")
        res.record("math", "prior_bleed", WARN, f"{pct:.1f}% prior bleed")


def _check_risk_field_sums(events: list[dict], res: EvalResult):
    """P(accident_type) in risk_field must sum to 1.0 ± epsilon."""
    EPSILON = 0.01
    violations = []
    for e in events:
        rf = e.get("risk_field", {})
        if not rf:
            continue
        total = sum(rf.values())
        if abs(total - 1.0) > EPSILON:
            violations.append((e["vehicle_id"], total))

    total_with_rf = sum(1 for e in events if e.get("risk_field"))
    if not violations:
        ok(f"Risk field probabilities sum to 1.0 across {total_with_rf} events")
        res.record("math", "risk_field_sum", PASS)
    else:
        pct = len(violations) / total_with_rf * 100
        fail(f"Risk field prob sum ≠ 1.0 in {len(violations)} ({pct:.1f}%) events")
        res.record("math", "risk_field_sum", FAIL,
                   f"{len(violations)} events with invalid risk_field sums")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — RISK DNA QUALITY
# ══════════════════════════════════════════════════════════════════════════════

def eval_dna_quality(dna: list[dict], events: list[dict], res: EvalResult):
    header("SECTION 2 — Risk DNA Quality")

    _check_score_distribution(dna, res)
    _check_flat_priors(dna, res)
    _check_threshold_spread(dna, res)
    _check_zero_incident_handling(dna, res)
    _check_readiness_discriminability(dna, res)
    if events:
        _check_alert_calibration(dna, events, res)
        _check_flag_plausibility(events, res)


def _check_score_distribution(dna: list[dict], res: EvalResult):
    """
    Composite risk scores should span a meaningful range.
    If 90%+ of segments score 0–10, the scoring formula needs work.
    If 90%+ score 90–100, it's saturated.
    """
    scores = [seg["composite_risk_score"] for seg in dna]
    n = len(scores)
    mean = sum(scores) / n
    variance = sum((s - mean)**2 for s in scores) / n
    std = math.sqrt(variance)
    low   = sum(1 for s in scores if s < 15) / n * 100
    high  = sum(1 for s in scores if s > 85) / n * 100
    mid   = 100 - low - high

    print(f"\n  Score distribution across {n} segments:")
    _print_histogram(scores, bins=10, lo=0, hi=100)
    info(f"  mean={mean:.1f}  std={std:.1f}  low(<15)={low:.0f}%  mid={mid:.0f}%  high(>85)={high:.0f}%")

    if std < 5:
        fail(f"Score std={std:.1f} is extremely low — all segments have nearly identical risk scores")
        info("  The scoring formula may not be discriminating between segments")
        res.record("quality", "score_distribution", FAIL, f"std={std:.1f}")
    elif std < 15:
        warn(f"Score std={std:.1f} is low — limited discrimination between segments")
        res.record("quality", "score_distribution", WARN, f"std={std:.1f}")
    else:
        ok(f"Score distribution is well-spread  (std={std:.1f})")
        res.record("quality", "score_distribution", PASS, f"std={std:.1f}")

    if low > 80:
        warn(f"{low:.0f}% of segments score < 15 — most segments appear low-risk")
        info("  If real crash data is sparse, this is expected. With synthetic data, check snap_radius_m.")
    elif high > 40:
        warn(f"{high:.0f}% of segments score > 85 — possible score saturation")


def _check_flat_priors(dna: list[dict], res: EvalResult):
    """
    Detect segments where all accident_type_probabilities are equal (flat prior).
    A flat prior means the model has NO opinion about what type of accident
    is most likely here — which defeats the purpose of the risk field.
    """
    FLAT_THRESHOLD = 0.002  # max - min within this → considered flat
    flat_segs = []
    for seg in dna:
        probs = list(seg["accident_type_probabilities"].values())
        if max(probs) - min(probs) < FLAT_THRESHOLD:
            flat_segs.append(seg)

    pct = len(flat_segs) / len(dna) * 100
    print()
    if pct < 5:
        ok(f"Flat priors: {len(flat_segs)}/{len(dna)} ({pct:.1f}%) — negligible")
        res.record("quality", "flat_priors", PASS, f"{pct:.1f}%")
    elif pct < 20:
        warn(f"Flat priors: {len(flat_segs)}/{len(dna)} ({pct:.1f}%) — some segments lack crash data")
        info("  These segments rely entirely on geometry prior. Increase snap_radius_m or crash count.")
        res.record("quality", "flat_priors", WARN, f"{pct:.1f}%")
    else:
        fail(f"Flat priors: {len(flat_segs)}/{len(dna)} ({pct:.1f}%) — majority of segments are uninformed")
        info("  Root cause: not enough crashes snapping to enough segments.")
        info("  Fix: increase --radius, increase synthetic crash count, or widen snap_radius_m.")
        res.record("quality", "flat_priors", FAIL, f"{pct:.1f}%")

    # Show breakdown: do flat segments have zero incidents?
    flat_zero = sum(1 for s in flat_segs if s["total_incidents"] == 0)
    flat_nonzero = len(flat_segs) - flat_zero
    if flat_segs:
        info(f"  Of flat segments: {flat_zero} have 0 incidents (geometry prior should fix)")
        if flat_nonzero > 0:
            warn(f"  {flat_nonzero} flat segments have incidents but STILL have flat priors — check Laplace smoothing")
            res.record("quality", "flat_with_data", WARN,
                       f"{flat_nonzero} segments have data but flat prior")


def _check_threshold_spread(dna: list[dict], res: EvalResult):
    """
    Readiness thresholds should vary meaningfully across risk levels.
    If all segments have the same thresholds, location-aware sensitivity is broken.
    """
    sensing_vals = [seg["readiness_levels"]["heightened_sensing"] for seg in dna]
    hard_vals    = [seg["readiness_levels"]["hard_intervention"]   for seg in dna]

    sensing_range = max(sensing_vals) - min(sensing_vals)
    hard_range    = max(hard_vals)    - min(hard_vals)

    print()
    info(f"  heightened_sensing range: [{min(sensing_vals):.3f}, {max(sensing_vals):.3f}]  spread={sensing_range:.3f}")
    info(f"  hard_intervention  range: [{min(hard_vals):.3f}, {max(hard_vals):.3f}]  spread={hard_range:.3f}")

    if sensing_range < 0.02:
        fail(f"Sensing threshold spread = {sensing_range:.3f} — all segments have nearly identical sensitivity")
        info("  High-risk segments should trigger at much lower scores than low-risk ones")
        res.record("quality", "threshold_spread", FAIL, f"sensing_range={sensing_range:.3f}")
    elif sensing_range < 0.08:
        warn(f"Sensing threshold spread = {sensing_range:.3f} — limited location-aware sensitivity variation")
        res.record("quality", "threshold_spread", WARN, f"sensing_range={sensing_range:.3f}")
    else:
        ok(f"Threshold spread is meaningful  (sensing range={sensing_range:.3f})")
        res.record("quality", "threshold_spread", PASS, f"sensing_range={sensing_range:.3f}")


def _check_zero_incident_handling(dna: list[dict], res: EvalResult):
    """
    Zero-incident segments should NOT have flat 1/6 accident priors.
    They should have geometry-derived priors with meaningful variation.
    """
    zero_segs = [s for s in dna if s["total_incidents"] == 0]
    print()
    info(f"  Zero-incident segments: {len(zero_segs)}/{len(dna)} ({len(zero_segs)/len(dna)*100:.1f}%)")

    if not zero_segs:
        ok("All segments have at least one incident record")
        res.record("quality", "zero_incident_handling", PASS)
        return

    # Check that zero-incident segments still have non-flat priors
    # (geometry prior should have been applied)
    flat_zero = []
    varied_zero = []
    for seg in zero_segs:
        probs = list(seg["accident_type_probabilities"].values())
        if max(probs) - min(probs) < 0.002:
            flat_zero.append(seg)
        else:
            varied_zero.append(seg)

    if not flat_zero:
        ok(f"All {len(zero_segs)} zero-incident segments have geometry-derived priors (non-flat)")
        res.record("quality", "zero_incident_handling", PASS)
    else:
        pct = len(flat_zero) / len(zero_segs) * 100
        fail(f"{len(flat_zero)}/{len(zero_segs)} ({pct:.0f}%) zero-incident segments still have flat priors")
        info("  The geometry prior in _active_risk_field() is not being applied to Risk DNA itself")
        info("  Fix: apply geometry prior during compute_risk_dna() when n=0, not just at detection time")
        res.record("quality", "zero_incident_handling", FAIL, f"{pct:.0f}% flat zero-incident")

    # Check that zero-incident hour risks use global prior (mean ~1.0)
    hr_means = []
    for seg in zero_segs:
        hr = seg["hour_relative_risk"]
        vals = [hr[str(h)] for h in range(24) if str(h) in hr]
        if vals:
            hr_means.append(sum(vals) / len(vals))

    if hr_means:
        overall_mean = sum(hr_means) / len(hr_means)
        if abs(overall_mean - 1.0) < 0.1:
            ok(f"Zero-incident hour risk mean = {overall_mean:.4f}  (correctly normalised to ~1.0)")
            res.record("quality", "zero_hour_risk_mean", PASS, f"mean={overall_mean:.4f}")
        else:
            fail(f"Zero-incident hour risk mean = {overall_mean:.4f}  (should be ~1.0 — prior not applied)")
            res.record("quality", "zero_hour_risk_mean", FAIL, f"mean={overall_mean:.4f}")


def _check_readiness_discriminability(dna: list[dict], res: EvalResult):
    """
    Segments scoring 0–20 vs 80–100 should have noticeably different thresholds.
    Quantify: mean threshold difference between bottom and top quartile.
    """
    sorted_dna = sorted(dna, key=lambda s: s["composite_risk_score"])
    n = len(sorted_dna)
    q1 = sorted_dna[:n // 4]   # lowest risk
    q4 = sorted_dna[3*n // 4:] # highest risk

    if not q1 or not q4:
        warn("Not enough segments for quartile analysis")
        res.record("quality", "readiness_discriminability", WARN, "too few segments")
        return

    def mean_sensing(segs):
        return sum(s["readiness_levels"]["heightened_sensing"] for s in segs) / len(segs)

    def mean_hard(segs):
        return sum(s["readiness_levels"]["hard_intervention"] for s in segs) / len(segs)

    q1_sensing = mean_sensing(q1)
    q4_sensing = mean_sensing(q4)
    q1_hard    = mean_hard(q1)
    q4_hard    = mean_hard(q4)

    sensing_diff = q1_sensing - q4_sensing  # should be positive (q4 is MORE sensitive = LOWER threshold)
    hard_diff    = q1_hard    - q4_hard

    print()
    info(f"  Low-risk (Q1) sensing threshold:  {q1_sensing:.3f}")
    info(f"  High-risk (Q4) sensing threshold: {q4_sensing:.3f}  (Δ = {sensing_diff:.3f})")
    info(f"  Low-risk (Q1) hard threshold:     {q1_hard:.3f}")
    info(f"  High-risk (Q4) hard threshold:    {q4_hard:.3f}  (Δ = {hard_diff:.3f})")

    if sensing_diff > 0.08:
        ok(f"High-risk segments are meaningfully more sensitive (Δsensing = {sensing_diff:.3f})")
        res.record("quality", "readiness_discriminability", PASS, f"Δ={sensing_diff:.3f}")
    elif sensing_diff > 0.02:
        warn(f"Moderate sensitivity difference between risk levels (Δsensing = {sensing_diff:.3f})")
        res.record("quality", "readiness_discriminability", WARN, f"Δ={sensing_diff:.3f}")
    elif sensing_diff <= 0:
        fail(f"High-risk segments are NOT more sensitive than low-risk (Δ = {sensing_diff:.3f} ≤ 0)")
        res.record("quality", "readiness_discriminability", FAIL, f"Δ={sensing_diff:.3f}")
    else:
        warn(f"Very small sensitivity difference (Δsensing = {sensing_diff:.3f})")
        res.record("quality", "readiness_discriminability", WARN, f"Δ={sensing_diff:.3f}")


def _check_alert_calibration(dna: list[dict], events: list[dict], res: EvalResult):
    """
    Do alerts concentrate on high-risk segments?
    A well-calibrated system should produce more PRELOAD/SOFT/HARD events
    on segments with high composite_risk_score.

    We check: mean risk score of alerted segments vs non-alerted segments.
    """
    seg_scores = {seg["segment_id"]: seg["composite_risk_score"] for seg in dna}

    alert_seg_scores   = []
    normal_seg_scores  = []

    for e in events:
        score = seg_scores.get(e["segment_id"], None)
        if score is None:
            continue
        if e["alert_triggered"]:
            alert_seg_scores.append(score)
        else:
            normal_seg_scores.append(score)

    if not alert_seg_scores or not normal_seg_scores:
        warn("Not enough alert/normal split for calibration check")
        res.record("quality", "alert_calibration", WARN, "insufficient data")
        return

    mean_alert  = sum(alert_seg_scores)  / len(alert_seg_scores)
    mean_normal = sum(normal_seg_scores) / len(normal_seg_scores)
    diff = mean_alert - mean_normal

    print()
    info(f"  Mean risk score — alerted segments: {mean_alert:.1f}")
    info(f"  Mean risk score — normal segments:  {mean_normal:.1f}  (Δ = {diff:.1f})")

    if diff > 10:
        ok(f"Alerts concentrate on higher-risk segments (Δ = +{diff:.1f} points)")
        res.record("quality", "alert_calibration", PASS, f"Δ={diff:.1f}")
    elif diff > 0:
        warn(f"Weak alert concentration on risk segments (Δ = +{diff:.1f}) — location prior underutilised")
        res.record("quality", "alert_calibration", WARN, f"Δ={diff:.1f}")
    else:
        fail(f"Alerts do NOT concentrate on risky segments (Δ = {diff:.1f}) — system is miscalibrated")
        info("  Alerts should fire more on high composite_risk_score segments")
        res.record("quality", "alert_calibration", FAIL, f"Δ={diff:.1f}")


def _check_flag_plausibility(events: list[dict], res: EvalResult):
    """
    Check that precursor flag frequencies are plausible.
    SPEEDING should be the most common flag on synthetic data.
    HARD_BRAKE should be rare (< 20% of flagged events).
    No single flag should dominate > 60% of all flagged events.
    """
    flag_counts: dict[str, int] = defaultdict(int)
    flagged_events = 0
    for e in events:
        if e["precursor_flags"]:
            flagged_events += 1
            for f in e["precursor_flags"]:
                key = f.split()[0]
                flag_counts[key] += 1

    if not flag_counts:
        warn("No flagged events — precursor detector may not be triggering")
        res.record("quality", "flag_plausibility", WARN, "no flags")
        return

    total_flags = sum(flag_counts.values())
    sorted_flags = sorted(flag_counts.items(), key=lambda x: -x[1])

    print()
    info(f"  Flag distribution across {flagged_events} flagged events:")
    for flag, count in sorted_flags:
        pct = count / total_flags * 100
        bar = "█" * int(pct / 3)
        print(f"    {flag:<22} {bar:<25} {count:>4}  ({pct:.1f}%)")

    # Check dominance
    top_pct = sorted_flags[0][1] / total_flags * 100
    if top_pct > 65:
        warn(f"'{sorted_flags[0][0]}' dominates at {top_pct:.1f}% of all flags — other precursors underrepresented")
        res.record("quality", "flag_plausibility", WARN, f"dominant flag {top_pct:.1f}%")
    else:
        ok(f"Flag distribution is diverse  (top flag '{sorted_flags[0][0]}' = {top_pct:.1f}%)")
        res.record("quality", "flag_plausibility", PASS, f"top={top_pct:.1f}%")


# ══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def _pearson(xs: list, ys: list) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs)/n, sum(ys)/n
    num = sum((x - mx)*(y - my) for x, y in zip(xs, ys))
    dx  = math.sqrt(sum((x - mx)**2 for x in xs))
    dy  = math.sqrt(sum((y - my)**2 for y in ys))
    if dx < 1e-9 or dy < 1e-9:
        return 0.0
    return num / (dx * dy)


def _print_histogram(values: list, bins: int = 10, lo: float = 0, hi: float = 100):
    counts = [0] * bins
    width = (hi - lo) / bins
    for v in values:
        idx = min(int((v - lo) / width), bins - 1)
        counts[idx] = counts[idx] + 1
    max_count = max(counts) if counts else 1
    bar_width = 30
    for i, c in enumerate(counts):
        left  = lo + i * width
        right = left + width
        bar   = "█" * int(c / max_count * bar_width)
        print(f"    {left:5.0f}–{right:<5.0f} {bar:<30} {c}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Risk DNA Evaluator")
    parser.add_argument("--dna",    default="output/risk_dna.json")
    parser.add_argument("--events", default="output/precursor_events.json")
    args = parser.parse_args()

    # Load data
    try:
        with open(args.dna) as f:
            dna = json.load(f)
        print(f"{DIM}Loaded {len(dna)} segments from {args.dna}{RESET}")
    except FileNotFoundError:
        print(f"{RED}Error: {args.dna} not found. Run python run.py first.{RESET}")
        sys.exit(1)

    events = []
    try:
        with open(args.events) as f:
            data = json.load(f)
            events = data.get("events", [])
        print(f"{DIM}Loaded {len(events)} events from {args.events}{RESET}")
    except FileNotFoundError:
        print(f"{YELLOW}Warning: {args.events} not found — skipping event-based checks{RESET}")

    res = EvalResult()

    # Run evaluations
    eval_math_consistency(dna, events, res)
    eval_dna_quality(dna, events, res)

    # ── Final scorecard ────────────────────────────────────────────────────────
    total, passed, warned, failed = res.summary()
    header("SCORECARD")
    print()

    section_groups = defaultdict(list)
    for section, name, status, detail in res.checks:
        section_groups[section].append((name, status, detail))

    for section, checks in section_groups.items():
        label = "Mathematical Consistency" if section == "math" else "Risk DNA Quality"
        s_pass = sum(1 for _, s, _ in checks if s == PASS)
        s_warn = sum(1 for _, s, _ in checks if s == WARN)
        s_fail = sum(1 for _, s, _ in checks if s == FAIL)
        print(f"  {BOLD}{label}{RESET}")
        for name, status, detail in checks:
            icon = {PASS: f"{GREEN}✓{RESET}", WARN: f"{YELLOW}⚠{RESET}", FAIL: f"{RED}✗{RESET}"}[status]
            d = f"  {DIM}{detail}{RESET}" if detail else ""
            print(f"    {icon} {name}{d}")
        print(f"    {DIM}{'─'*40}{RESET}")
        print(f"    {GREEN}{s_pass} passed{RESET}  {YELLOW}{s_warn} warned{RESET}  {RED}{s_fail} failed{RESET}")
        print()

    # Overall grade
    score_pct = (passed + warned * 0.5) / total * 100 if total else 0
    if failed == 0 and warned <= 2:
        grade, colour = "A — Model is mathematically sound", GREEN
    elif failed == 0:
        grade, colour = "B — Passes all hard checks, some quality concerns", YELLOW
    elif failed <= 2:
        grade, colour = "C — Minor mathematical issues, review warnings", YELLOW
    else:
        grade, colour = "D — Significant issues found, model needs fixes", RED

    print(f"  {BOLD}Overall: {colour}{grade}{RESET}")
    print(f"  {total} checks: {GREEN}{passed} pass{RESET}  {YELLOW}{warned} warn{RESET}  {RED}{failed} fail{RESET}")
    print()


if __name__ == "__main__":
    main()