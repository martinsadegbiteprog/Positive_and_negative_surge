#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
positive_negative_surge_model.py
================================
THE POSITIVE AND NEGATIVE SURGE MODEL.  Computes positive and negative surges in a rectangular
open channel.  It runs with the built-in Oyan dataset (the reach downstream of the Oyan River
Dam, Ogun State, Nigeria) or with data that you provide (see "Provided data" below).

The wave that a gate operation produces is decided by two inputs only, the initial
discharge Q_i in the channel and the final discharge Q_f that the operation establishes at
the gate, together with the end of the channel at which the gate is:

    gate at the upstream end (dam)    Q_f > Q_i  positive surge, travels downstream
                                      Q_f < Q_i  negative surge, travels downstream
    gate at the downstream end        Q_f < Q_i  positive surge, travels upstream
                                      Q_f > Q_i  negative surge, travels upstream
    Q_f = Q_i                         no wave

Three quantities are kept apart throughout the program and in the report:

    V   flow velocity: the velocity of the water, relative to the channel bed, positive downstream
    c   celerity: the speed of a wave relative to the water; for an elementary wave c = sqrt(g y)
        (the surge celerity c_s of a positive front is the same kind of quantity)
    S   wave speed: the speed of a wave relative to the channel bed, S = V +/- c
        (positive downstream, so S < 0 for a wave that travels upstream)

Governing equations (frictionless, rectangular, per unit width), fluid mechanics text,
sections "Frictionless positive surge wave in a rectangular channel" and
"Frictionless negative surge wave in a rectangular channel":

POSITIVE SURGE (front of finite height, control volume moving with the front)
  continuity equation        c_s y1 = (c_s + V2 - V1) y2
  momentum equation          (g/2)(y1^2 - y2^2) = y1 c_s (V2 - V1)
  surge celerity equation    c_s = sqrt(g y1) * [ (y2 / 2 y1)(1 + y2 / y1) ]^(1/2)
  elementary-wave limit      c_s -> sqrt(g y1) as y2 -> y1
  flow velocity behind       V2 = V1 +/- c_s (1 - y1/y2)
  wave speed of the front    S  = V1 +/- c_s

NEGATIVE SURGE (gradual flattening, series of elementary waves)
  continuity (elementary wave)   (S - V) dy = y dV
  momentum (elementary wave)     dy = ((S - V) / g) dV
  elementary-wave equation       S = V +/- c,   c = sqrt(g y)
  velocity-depth equation        V = V0 -/+ 2 (c0 - c)               (c0 = sqrt(g y0))
  wave-speed equation            S = V + c = V0 - 2 c0 + 3 c         (downstream wave)
  wave-position equation         x = S t
  depth-profile equation         y = (1 / 9g) [2 c0 - V0 + x/t]^2
  velocity-profile equation      V = V0/3 + 2x/(3t) - (2/3) c0

The upper sign is the wave that travels downstream from a gate that is being closed; the
lower sign is the wave that travels upstream from a gate that is being opened.

Direction convention: V and S are positive downstream; the distance s is measured from the
gate (the disturbance) in the direction in which the wave travels.

Data
----
Build data : Google Earth Engine, 2020-2025 daily catchment precipitation and runoff
             (ERA5-Land, HydroSHEDS basin), produced by gee_extract() and read by load_forcing().
             Base flows of the scenarios are quantiles of this record.  If the record is not
             present, the base flows already derived from it are used (BASE_FLOWS_RECORD).
Validation : published values and analytical solutions only (textbook limit, Lteif & Gerbi
             2021 Favre case, Zheng et al. 2018 relations, Ritter 1892 dam-break solution),
             plus a code-to-code check against an independent finite-volume solution of the
             Saint-Venant equations.

Provided data
-------------
python positive_negative_surge_model.py --template
    writes provided_data_template.csv, a table of gate operations to fill in.
python positive_negative_surge_model.py --data my_operations.csv
    runs every operation in the file (columns: name, gate, Q_i, Q_f, b, and optionally y_i, S0, n,
    t_h, distances_km, reach_km) and writes provided_results.csv and
    provided_parameters_at_distances.csv.  The wave type is decided row by row from Q_i, Q_f, gate.
python positive_negative_surge_model.py --record my_discharge.csv
    a daily discharge record (a date column and a discharge column in m3/s) replaces the Oyan
    record: Q50, Q90 and Q99 of it become the base flows of the Oyan-style scenario run.

Usage
-----
python positive_negative_surge_model.py                    # ONE RUN: validation, all scenarios, distance tables,
                                              # figures and a summary, written to ./results
python positive_negative_surge_model.py --run validate
python positive_negative_surge_model.py --surge --Qi 208 --Qf 52 --b 50 --gate upstream \
                           --distances 10000 15000 17000 19000 20000 --time 2700
python positive_negative_surge_model.py --gee --gee-project MY_PROJECT     # (re)extract; needs earthengine-api

Requires numpy, scipy, pandas, matplotlib.  Earth Engine is needed only for --gee.
"""
from __future__ import annotations

import argparse, json, math, os, sys
import numpy as np
import pandas as pd
from scipy.optimize import brentq

G = 9.81  # m/s^2

# --------------------------------------------------------------------------
# 1. Published site and benchmark parameters (with sources)
# --------------------------------------------------------------------------
SITE = {
    "dam_lat": 7.25833, "dam_lon": 3.25556,            # Oyan River Dam (Wikipedia)
    "catchment_km2": 9000.0,                           # Ayeni & Ojifo (2018)
    "gross_storage_Mm3": 270.0, "dead_storage_Mm3": 16.0,
    "crest_length_m": 1044.0, "dam_height_m": 30.4,
    "spillway_gates": {"n": 4, "width_m": 15.0, "height_m": 7.0},
    "outlet_valves": {"n": 3, "diameter_m": 1.8},
    "reach_length_m": 20_000.0,                        # dam to Abeokuta, "about 20 km" (published)
    # channel widths at five downstream sample sites, 2020 (Ogunlade & Ojo, 2025)
    "width_sites_2020_m": [60.0, 50.0, 35.0, 55.0, 30.0],
    # 2024 operating release and gate capacity reported by the Lagos State Government and OORBDA
    "release_2024_cms": 208.0,                         # two gates open at 12 % capacity each
    "peak_capacity_cms": 2271.0,                       # four radial gates, peak discharge
}

# Zheng et al. (2018, Water 10, 1473): regime thresholds and Belanger relation
ZHENG = {
    "h0_lab": 0.08, "b_lab": 0.30,
    "fr_smooth_to_rough": 1.03, "fr_to_undular": (1.07, 1.10),
    "fr_undular_to_breaking_undular": (1.26, 1.28), "fr_to_breaking": (1.45, 1.50),
}
# Lteif & Gerbi (2021) Favre-wave test: g = 10, h0 = 1 m, F = 1.16 -> v0 = 0.6490 m/s, a_m = 0.215 m
FAVRE_CASE = {"g": 10.0, "h0": 1.0, "F": 1.16, "v0_pub": 0.6490, "am_pub": 0.215}

MANNING_N = 0.035   # natural alluvial channel, clean winding (Chow, 1959) - assumed
BED_SLOPE = 5e-4    # assumed (not measured; see Chapter 3)
REACH = SITE["reach_length_m"]


# --------------------------------------------------------------------------
# 2. Celerity, flow velocity and wave speed
# --------------------------------------------------------------------------
def celerity(y, g=G):
    """Celerity c = sqrt(g y) of an elementary wave: its speed relative to the water (m/s)."""
    return np.sqrt(g * y) if isinstance(y, np.ndarray) else math.sqrt(g * y)


def froude(V, y, g=G):
    """Flow Froude number Fr = V / c: flow velocity divided by celerity."""
    return V / celerity(y, g)


def wave_speed(V, y, direction, g=G):
    """Wave speed S (relative to the bed, positive downstream) of an elementary wave in water of
    flow velocity V and depth y: S = V + c for a wave travelling downstream, S = V - c upstream."""
    c = celerity(y, g)
    return V + c if direction == "downstream" else V - c


# --------------------------------------------------------------------------
# 3a. Core relations: positive surge
# --------------------------------------------------------------------------
def surge_celerity(y1, y2, g=G):
    """Surge celerity c_s: speed of the front relative to the water ahead of it (m/s),
    from the surge celerity equation  c_s = sqrt(g y1) [(y2 / 2 y1)(1 + y2 / y1)]^(1/2)."""
    return math.sqrt(g * y1 * (y2 / (2 * y1)) * (1 + y2 / y1))


def belanger(Fr_s: float) -> float:
    """y2/y1 for a surge Froude number Fr_s = c_s / sqrt(g y1) (Belanger relation, the surge
    celerity equation inverted)."""
    return 0.5 * (math.sqrt(1 + 8 * Fr_s ** 2) - 1)


def positive_velocity_behind(y1, V1, y2, direction="upstream", g=G):
    """Flow velocity V2 behind the front: V2 = V1 +/- c_s (1 - y1/y2)."""
    cs = surge_celerity(y1, y2, g)
    r = 1 - y1 / y2
    return V1 - cs * r if direction == "upstream" else V1 + cs * r


def positive_from_depths(y1, V1, y2, direction="upstream", g=G) -> dict:
    cs = surge_celerity(y1, y2, g)
    V2 = positive_velocity_behind(y1, V1, y2, direction, g)
    S = (V1 - cs) if direction == "upstream" else (V1 + cs)     # wave speed of the front, downstream +
    return _pack_positive(y1, V1, y2, V2, cs, S, direction, g)


def positive_from_discharge(y1, V1, Q2, b, direction=None, g=G) -> dict:
    """Positive surge: solve for y2, V2, c_s and S given the final discharge Q2 in a channel of
    width b.  direction 'downstream': Q2 > Q1 (release increase); 'upstream': Q2 < Q1 (closure)."""
    Q1 = V1 * y1 * b
    if direction is None:
        direction = "downstream" if Q2 > Q1 else "upstream"
    sign = +1 if direction == "downstream" else -1

    def f(y2):
        return V1 + sign * surge_celerity(y1, y2, g) * (1 - y1 / y2) - Q2 / (b * y2)

    hi = y1 * 2.0
    while f(hi) * f(y1 * (1 + 1e-12)) > 0 and hi < y1 * 1e4:
        hi *= 2
    y2 = brentq(f, y1 * (1 + 1e-12), hi, xtol=1e-14, rtol=1e-14)
    r = positive_from_depths(y1, V1, y2, direction, g)
    r.update(b=b, Q_i=Q1, Q_f=Q2)
    return r


def _pack_positive(y1, V1, y2, V2, cs, S, direction, g):
    c1, c2 = celerity(y1, g), celerity(y2, g)
    dE = (y2 - y1) ** 3 / (4 * y1 * y2)                  # head loss across the jump (m)
    return dict(kind="positive", direction=direction,
                y_i=y1, V_i=V1, c_i=c1, Fr_i=V1 / c1,
                y_f=y2, V_f=V2, c_f=c2, Fr_f=V2 / c2,
                c_s=cs, Fr_s=cs / c1, S_lead=S, S_trail=S,
                ratio=y2 / y1, height=y2 - y1, dE=dE,
                power_per_width=1000 * g * cs * y1 * dE)   # W per metre width


def classify(Fr_s: float) -> str:
    z = ZHENG
    if Fr_s < 1.0: return "no surge (Fr_s<1)"
    if Fr_s < z["fr_smooth_to_rough"]: return "smooth front (Stage 1)"
    if Fr_s < np.mean(z["fr_to_undular"]): return "rough front (Stage 2a)"
    if Fr_s < np.mean(z["fr_undular_to_breaking_undular"]): return "non-breaking undular (Stage 2b)"
    if Fr_s < np.mean(z["fr_to_breaking"]): return "breaking undular (Stage 3)"
    return "breaking surge (Stage 4)"


def manning_depth(Q, b, S0, n, g=G):
    """Normal depth in a rectangular channel (SI Manning)."""
    f = lambda y: (1 / n) * (b * y) * (b * y / (b + 2 * y)) ** (2 / 3) * math.sqrt(S0) - Q
    return brentq(f, 1e-4, 60.0)


# --------------------------------------------------------------------------
# 3b. Core relations: negative surge
# --------------------------------------------------------------------------
def neg_velocity_from_depth(y0, V0, y, direction="downstream", g=G):
    """Flow velocity at the point of the wave where the depth is y (velocity-depth equation).
    downstream: V = V0 - 2 (c0 - c)   (plus sign, S = V + c)
    upstream  : V = V0 + 2 (c0 - c)   (minus sign, S = V - c),   c0 = sqrt(g y0), c = sqrt(g y)."""
    d = 2.0 * (celerity(y0, g) - celerity(y, g))
    return V0 - d if direction == "downstream" else V0 + d


def neg_critical_depth(y0, V0, g=G):
    """Depth at the gate when the upstream-travelling wave has V = c there (choking)."""
    return ((V0 / math.sqrt(g) + 2.0 * math.sqrt(y0)) / 3.0) ** 2


def neg_max_discharge(y0, V0, b, g=G):
    """Largest discharge that the upstream-travelling negative surge can deliver through the
    gate (critical flow at the gate)."""
    yc = neg_critical_depth(y0, V0, g)
    return b * yc * math.sqrt(g * yc)


def neg_surge_from_discharge(y0, V0, Q2, b, direction=None, g=G) -> dict:
    """Negative surge: depth y2 and flow velocity V2 established at the gate when the discharge
    changes from Q0 = V0 y0 b to Q2 (Q2 < Q0 gives the downstream-travelling wave of a gate
    that is being closed; Q2 > Q0 gives the upstream-travelling wave of a gate that is being
    opened).  Solves  V(y) = Q2 / (b y)  with V(y) from the velocity-depth equation."""
    Q0 = V0 * y0 * b
    if direction is None:
        direction = "downstream" if Q2 < Q0 else "upstream"
    q2 = Q2 / b
    if direction == "downstream":
        if Q2 > Q0 * (1 + 1e-12):
            raise ValueError("downstream negative surge needs Q_f <= Q_i")
        f = lambda y: neg_velocity_from_depth(y0, V0, y, "downstream", g) - q2 / y
        # f(y0) = (Q0 - Q2)/(b y0) >= 0, f(0+) < 0 for Fr < 2: unique root in (0, y0]
        lo = 1e-9
        if f(lo) >= 0:
            raise ValueError("wave would dry the channel: flow Froude number >= 2")
        y2 = y0 if abs(f(y0)) < 1e-15 else brentq(f, lo, y0, xtol=1e-14, rtol=1e-14)
    else:
        if Q2 < Q0 * (1 - 1e-12):
            raise ValueError("upstream negative surge needs Q_f >= Q_i")
        qmax = neg_max_discharge(y0, V0, b, g=g)
        if Q2 > qmax * (1 + 1e-12):
            raise ValueError(f"Q_f exceeds the choking discharge {qmax:.1f} m3/s")
        f = lambda y: neg_velocity_from_depth(y0, V0, y, "upstream", g) - q2 / y
        yc = neg_critical_depth(y0, V0, g)
        y2 = brentq(f, yc * (1 - 1e-12), y0, xtol=1e-14, rtol=1e-14) if f(yc) * f(y0) < 0 \
            else (yc if abs(f(yc)) < 1e-9 else y0)
    V2 = q2 / y2
    return _pack_negative(y0, V0, y2, V2, b, direction, g)


def _pack_negative(y0, V0, y2, V2, b, direction, g):
    c0, c2 = celerity(y0, g), celerity(y2, g)
    return dict(kind="negative", direction=direction,
                y_i=y0, V_i=V0, c_i=c0, Fr_i=V0 / c0,
                y_f=y2, V_f=V2, c_f=c2, Fr_f=V2 / c2,
                S_lead=wave_speed(V0, y0, direction, g),      # toe
                S_trail=wave_speed(V2, y2, direction, g),     # tail
                drop=y0 - y2, ratio=y2 / y0, b=b, Q_i=V0 * y0 * b, Q_f=V2 * y2 * b)


# --------------------------------------------------------------------------
# 3c. One entry point: the wave is decided by the initial and the final discharge
# --------------------------------------------------------------------------
def classify_operation(Q_i, Q_f, gate="upstream"):
    """Wave produced by a gate operation, decided by the initial discharge Q_i, the final
    discharge Q_f and the end of the channel at which the gate is ('upstream' = dam end,
    'downstream' = downstream end).  Returns (kind, direction of travel)."""
    if gate not in ("upstream", "downstream"):
        raise ValueError("gate must be 'upstream' or 'downstream'")
    if Q_f < 0 or Q_i < 0:
        raise ValueError("discharges cannot be negative")
    if Q_f == Q_i:
        return "none", None
    direction = "downstream" if gate == "upstream" else "upstream"
    raises_water_level = (Q_f > Q_i) if gate == "upstream" else (Q_f < Q_i)
    return ("positive" if raises_water_level else "negative"), direction


def ambient_state(Q, b, S0=BED_SLOPE, n=MANNING_N, g=G):
    """Initial uniform flow of discharge Q in a rectangular channel (Manning): depth y, flow
    velocity V and celerity c."""
    y = manning_depth(Q, b, S0, n)
    return y, Q / (b * y), celerity(y, g)


def compute_surge(Q_i, Q_f, b, gate="upstream", y_i=None, S0=BED_SLOPE, n=MANNING_N, g=G) -> dict:
    """The surge model.  Inputs: initial discharge Q_i, final discharge Q_f, channel width b and
    the end of the channel at which the gate is.  The initial depth is the normal depth from
    Manning's equation unless y_i is given (y_i is needed when Q_i = 0).  Q_i and Q_f decide
    whether the wave is a positive or a negative surge, and the gate decides the direction."""
    kind, direction = classify_operation(Q_i, Q_f, gate)
    if y_i is None:
        if Q_i <= 0:
            raise ValueError("an initial depth y_i is needed when Q_i = 0")
        y_i = manning_depth(Q_i, b, S0, n)
    V_i = Q_i / (b * y_i)
    if kind == "none":
        c_i = celerity(y_i, g)
        return dict(kind="none", direction=None, gate=gate, b=b, Q_i=Q_i, Q_f=Q_f,
                    y_i=y_i, V_i=V_i, c_i=c_i, Fr_i=V_i / c_i)
    if kind == "positive":
        r = positive_from_discharge(y_i, V_i, Q_f, b, direction, g)
        r["regime"] = classify(r["Fr_s"])
    else:
        r = neg_surge_from_discharge(y_i, V_i, Q_f, b, direction, g)
    r.update(gate=gate, b=b, Q_i=Q_i, Q_f=Q_f)
    if kind == "negative" and direction == "upstream":
        r["Q_max"] = neg_max_discharge(y_i, V_i, b, g)
    return r


# --------------------------------------------------------------------------
# 3d. Parameters at different distances and times
# --------------------------------------------------------------------------
def _state_arrays(res, xi, g=G):
    """Depth y, flow velocity V and zone of the flow at xi = s / t (s: distance from the gate in
    the direction of travel, t: time since the operation).  zone: 0 ahead of the wave
    (undisturbed), 1 within the negative wave, 2 behind the wave (final state)."""
    xi = np.asarray(xi, dtype=float)
    lead, trail = abs(res["S_lead"]), abs(res["S_trail"])
    y0, V0, y2, V2 = res["y_i"], res["V_i"], res["y_f"], res["V_f"]
    c0 = res["c_i"]
    y = np.full(xi.shape, y2); V = np.full(xi.shape, V2); zone = np.full(xi.shape, 2, dtype=int)
    if res["kind"] == "negative":
        if res["direction"] == "downstream":
            c = (2.0 * c0 - V0 + xi) / 3.0                          # depth-profile equation
            Vw = V0 / 3.0 + 2.0 * xi / 3.0 - 2.0 / 3.0 * c0         # velocity-profile equation
        else:
            c = (2.0 * c0 + V0 + xi) / 3.0
            Vw = V0 / 3.0 - 2.0 * xi / 3.0 + 2.0 / 3.0 * c0
        yw = c ** 2 / g
        inside = (xi < lead) & (xi > trail)
        y[inside] = yw[inside]; V[inside] = Vw[inside]; zone[inside] = 1
        ahead = xi >= lead
    else:
        ahead = xi > lead
    y[ahead] = y0; V[ahead] = V0; zone[ahead] = 0
    return y, V, zone


ZONES = {0: "ahead of the wave", 1: "within the wave", 2: "behind the wave"}


def surge_parameters(res, distances, t, g=G) -> pd.DataFrame:
    """Parameters of the flow at several distances s from the gate (m, measured in the direction
    of travel) at time t (s) after the operation: depth y, flow velocity V, celerity c,
    Froude number Fr = V / c, unit discharge q, discharge Q, and the speed S_w, relative to the
    bed and in the direction of travel, of an elementary wave at that state (c + V for a
    downstream wave, c - V for an upstream wave).  Works for a positive and a negative surge."""
    s = np.atleast_1d(np.asarray(distances, dtype=float))
    y, V, zone = _state_arrays(res, s / t, g)
    c = celerity(y, g)
    sgn = 1.0 if res["direction"] == "downstream" else -1.0
    return pd.DataFrame(dict(s_m=s, zone=[ZONES[int(z)] for z in zone], y=y, V=V, c=c,
                             Fr=V / c, S_w=c + sgn * V, q=V * y, Q=V * y * res["b"],
                             dy=y - res["y_i"]))


def arrival_times(res, distances):
    """Times (s) at which the leading edge (front or toe) and the trailing edge (tail) of the wave
    reach sections at the given distances from the gate.  For a positive surge both are the
    arrival of the front; a tail that never leaves the gate (choked wave) gives inf."""
    s = np.atleast_1d(np.asarray(distances, dtype=float))
    t_lead = s / abs(res["S_lead"])
    t_trail = s / abs(res["S_trail"]) if abs(res["S_trail"]) > 1e-9 else np.full(s.shape, np.inf)
    return t_lead, t_trail


def section_history(res, s, times, g=G):
    """Depth and flow velocity at the section at distance s from the gate for the given times (s)."""
    t = np.atleast_1d(np.asarray(times, dtype=float))
    y = np.full(t.shape, res["y_i"]); V = np.full(t.shape, res["V_i"])
    pos = t > 0
    yy, VV, _ = _state_arrays(res, s / t[pos], g)
    y[pos] = yy; V[pos] = VV
    return y, V


def wave_extent(res, t):
    """Distances of the leading edge and of the trailing edge of the wave from the gate at time t,
    and the length of the wave (zero for a positive surge)."""
    a, b_ = abs(res["S_lead"]) * t, abs(res["S_trail"]) * t
    return a, b_, a - b_


def surge_report(res, distances=None, t=None) -> str:
    """Plain-text report of a computed surge (used by the command line)."""
    if res["kind"] == "none":
        return "Q_f = Q_i: no wave."
    L = []
    word = {"positive": "front", "negative": "toe"}[res["kind"]]
    L.append(f"{res['kind'].upper()} SURGE travelling {res['direction']} (gate at the {res['gate']} end, "
             f"Q_i = {res['Q_i']:.3f}, Q_f = {res['Q_f']:.3f} m3/s, b = {res['b']:g} m)")
    L.append(f"  initial state : y = {res['y_i']:.4f} m, V = {res['V_i']:.4f} m/s (flow velocity), "
             f"c = {res['c_i']:.4f} m/s (celerity), Fr = {res['Fr_i']:.4f}")
    L.append(f"  final state   : y = {res['y_f']:.4f} m, V = {res['V_f']:.4f} m/s (flow velocity), "
             f"c = {res['c_f']:.4f} m/s (celerity), Fr = {res['Fr_f']:.4f}")
    if res["kind"] == "positive":
        L.append(f"  front         : surge celerity c_s = {res['c_s']:.4f} m/s, wave speed S = {res['S_lead']:.4f} m/s, "
                 f"Fr_s = {res['Fr_s']:.4f} ({res['regime']}), height {res['height']:.4f} m")
    else:
        L.append(f"  toe           : wave speed S = {res['S_lead']:.4f} m/s (celerity {res['c_i']:.4f} m/s); "
                 f"tail: S = {res['S_trail']:.4f} m/s (celerity {res['c_f']:.4f} m/s); fall {res['drop']:.4f} m")
        if "Q_max" in res:
            L.append(f"  choking discharge Q_max = {res['Q_max']:.3f} m3/s")
    if distances is not None:
        d = np.atleast_1d(distances)
        tl, tt = arrival_times(res, d)
        L.append("  arrival of the " + word + " and of the tail (h): " +
                 "; ".join(f"{x/1000:g} km: {a/3600:.3f} / {bb/3600:.3f}" for x, a, bb in zip(d, tl, tt)))
        if t is not None:
            df = surge_parameters(res, d, t)
            L.append(f"  parameters {t/3600:.3f} h after the operation:")
            L.append(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return "\n".join(L)


# --------------------------------------------------------------------------
# 4. Independent numerical solution of the Saint-Venant equations (code-to-code check)
# --------------------------------------------------------------------------
def _hll(hL, qL, hR, qR, g):
    """HLL flux (Einfeldt wave-speed estimates with Roe averages), vectorised.  Here uL, uR are
    flow velocities and cL, cR celerities of the two states."""
    uL = qL / hL; uR = qR / hR
    cL = np.sqrt(g * hL); cR = np.sqrt(g * hR)
    sL_, sR_ = np.sqrt(hL), np.sqrt(hR)
    uh = (sL_ * uL + sR_ * uR) / (sL_ + sR_)
    ch = np.sqrt(g * 0.5 * (hL + hR))
    SL = np.minimum(uL - cL, uh - ch); SR = np.maximum(uR + cR, uh + ch)   # wave-speed estimates
    FLh, FLq = qL, qL * uL + 0.5 * g * hL * hL
    FRh, FRq = qR, qR * uR + 0.5 * g * hR * hR
    d = SR - SL
    Fh = (SR * FLh - SL * FRh + SL * SR * (hR - hL)) / d
    Fq = (SR * FLq - SL * FRq + SL * SR * (qR - qL)) / d
    Fh = np.where(SL >= 0, FLh, np.where(SR <= 0, FRh, Fh))
    Fq = np.where(SL >= 0, FLq, np.where(SR <= 0, FRq, Fq))
    return Fh, Fq


def saint_venant_1d(y0, V0, q_gate, L, T, nx=2000, g=G, cfl=0.45, gate_side="left"):
    """Frictionless 1-D shallow-water equations (unit width), MUSCL-Hancock scheme with HLL flux.
    Uniform flow (y0, V0) fills the channel [0, L]; for t > 0 the unit discharge q_gate is imposed
    at x = 0 (gate_side='left': the gate is the upstream end) or at x = L (gate_side='right': the
    gate is the downstream end).  The other end is a transmissive boundary.  Returns x, depth h and
    flow velocity u at time T."""
    dx = L / nx
    x = (np.arange(nx) + 0.5) * dx
    h = np.full(nx, y0); q = np.full(nx, y0 * V0)
    t = 0.0

    def minmod(a, b):
        return np.where(a * b > 0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    while t < T - 1e-12:
        dt = min(cfl * dx / np.max(np.abs(q / h) + np.sqrt(g * h)), T - t)
        if gate_side == "left":
            hg = np.concatenate(([h[0]], h, [h[-1]])); qg = np.concatenate(([q_gate], q, [q[-1]]))
        else:
            hg = np.concatenate(([h[0]], h, [h[-1]])); qg = np.concatenate(([q[0]], q, [q_gate]))
        dh = minmod(hg[1:-1] - hg[:-2], hg[2:] - hg[1:-1]); dq = minmod(qg[1:-1] - qg[:-2], qg[2:] - qg[1:-1])
        hl, hr = np.maximum(h - 0.5 * dh, 1e-6), np.maximum(h + 0.5 * dh, 1e-6)
        ql, qr = q - 0.5 * dq, q + 0.5 * dq
        fl_h, fl_q = ql, ql * ql / hl + 0.5 * g * hl * hl
        fr_h, fr_q = qr, qr * qr / hr + 0.5 * g * hr * hr
        c1 = 0.5 * dt / dx
        hl2, hr2 = hl - c1 * (fr_h - fl_h), hr - c1 * (fr_h - fl_h)
        ql2, qr2 = ql - c1 * (fr_q - fl_q), qr - c1 * (fr_q - fl_q)
        hl2, hr2 = np.maximum(hl2, 1e-6), np.maximum(hr2, 1e-6)
        Fh = np.empty(nx + 1); Fq = np.empty(nx + 1)
        Fh[1:-1], Fq[1:-1] = _hll(hr2[:-1], qr2[:-1], hl2[1:], ql2[1:], g)
        # boundaries: imposed discharge at the gate, transmissive at the other end
        if gate_side == "left":
            Fh[0] = q_gate; Fq[0] = q_gate ** 2 / h[0] + 0.5 * g * h[0] ** 2
            fh_, fq_ = _hll(hr2[-1:], qr2[-1:], hr2[-1:], qr2[-1:], g); Fh[-1], Fq[-1] = fh_[0], fq_[0]
        else:
            fh_, fq_ = _hll(hl2[:1], ql2[:1], hl2[:1], ql2[:1], g); Fh[0], Fq[0] = fh_[0], fq_[0]
            Fh[-1] = q_gate; Fq[-1] = q_gate ** 2 / h[-1] + 0.5 * g * h[-1] ** 2
        h = np.maximum(h - dt / dx * (Fh[1:] - Fh[:-1]), 1e-6)
        q = q - dt / dx * (Fq[1:] - Fq[:-1])
        t += dt
    return x, h, q / h


def _sv_case(res, T, L=REACH, nx=2000):
    """Saint-Venant solution for the gate operation described by a computed surge `res`.  Returns
    the distance from the gate d, depth h and flow velocity u (all sorted by distance)."""
    side = "left" if res["gate"] == "upstream" else "right"
    x, h, u = saint_venant_1d(res["y_i"], res["V_i"], res["Q_f"] / res["b"], L, T, nx=nx, gate_side=side)
    d = x if side == "left" else L - x
    o = np.argsort(d)
    return d[o], h[o], u[o]


# --------------------------------------------------------------------------
# 5. Validation suite (published datasets + analytical limits + numerical check)
# --------------------------------------------------------------------------
def run_validation(outdir=None, with_numerical=True) -> pd.DataFrame:
    rows = []

    def add(test, quantity, model, reference, source, tol):
        err = abs(model - reference) / abs(reference) if reference else abs(model - reference)
        rows.append(dict(test=test, quantity=quantity, model=model, reference=reference,
                         rel_error=err, tolerance=tol, passed=bool(err <= tol), source=source))

    def add_res(test, quantity, residual, source, tol=1e-9):
        rows.append(dict(test=test, quantity=quantity, model=abs(float(residual)), reference=0.0,
                         rel_error=abs(float(residual)), tolerance=tol, passed=bool(abs(float(residual)) <= tol),
                         source=source))

    def add_label(test, quantity, got, expect, source):
        rows.append(dict(test=test, quantity=quantity, model=got, reference=expect,
                         rel_error=0.0 if got == expect else 1.0, tolerance=0.0, passed=got == expect,
                         source=source))

    # ---------------- positive surge ----------------
    for eps in (1e-1, 1e-2, 1e-4, 1e-6):
        add("V1 limit y2->y1", f"c_s/c_1, y2/y1=1+{eps:g}", surge_celerity(1.0, 1 + eps) / math.sqrt(G),
            1.0, "elementary-wave equation", 2 * eps if eps > 1e-3 else 1e-3)
    for direction in ("upstream", "downstream"):
        r = positive_from_depths(1.2, 0.8, 2.1, direction)
        Sabs = r["S_lead"]
        u1, u2 = r["V_i"] - Sabs, r["V_f"] - Sabs          # velocities of the water relative to the front
        cont = u1 * r["y_i"] - u2 * r["y_f"]
        mom = (r["y_i"] * u1 ** 2 + 0.5 * G * r["y_i"] ** 2) - (r["y_f"] * u2 ** 2 + 0.5 * G * r["y_f"] ** 2)
        add_res(f"V2 residual ({direction})", "continuity residual (m2/s)", cont, "continuity equation")
        add_res(f"V2 residual ({direction})", "momentum residual (m3/s2)", mom, "momentum equation")
    for Fr_s in (1.05, 1.2, 1.5, 2.0):
        yr = belanger(Fr_s); cs = surge_celerity(1.0, yr)
        add("V3 Belanger round trip", f"Fr_s={Fr_s}", cs / math.sqrt(G), Fr_s,
            "surge celerity equation vs Belanger relation (Zheng et al. 2018)", 1e-9)
    c = FAVRE_CASE; g = c["g"]; F = c["F"]
    v0_model = math.sqrt(g * c["h0"]) * (F - (1 + math.sqrt(1 + 8 * F ** 2)) / (4 * F))
    add("V4 Favre case F=1.16", "impact velocity v0 (m/s)", v0_model, c["v0_pub"], "Lteif & Gerbi (2021)", 5e-4)
    r = positive_from_discharge(c["h0"], v0_model, 0.0, 1.0, direction="upstream", g=g)
    add("V4 Favre case F=1.16", "jump height a_m (m)", r["height"], c["am_pub"], "Lteif & Gerbi (2021)", 5e-3)
    add("V4 Favre case F=1.16", "surge Froude number", r["Fr_s"], c["F"], "Lteif & Gerbi (2021)", 1e-6)
    for fr, expect in [(1.02, "smooth front (Stage 1)"), (1.08, "rough front (Stage 2a)"),
                       (1.20, "non-breaking undular (Stage 2b)"), (1.35, "breaking undular (Stage 3)"),
                       (1.60, "breaking surge (Stage 4)")]:
        add_label("V5 regime (Zheng 2018)", f"Fr_s={fr:.3f}", classify(fr), expect, "Zheng et al. (2018) Table 2")
    h0 = ZHENG["h0_lab"]
    for Fr_s in (1.10, 1.20, 1.30, 1.50):
        yr = belanger(Fr_s)
        add("V6 lab flume h0=0.08 m", f"conjugate depth for Fr_s={Fr_s} (m)", yr * h0, yr * h0,
            "Belanger relation (Zheng et al. 2018)", 1e-12)

    # ---------------- negative surge ----------------
    # N1: elementary-wave limit: as the depth drop -> 0 the tail wave speed -> the toe wave speed
    y0, V0 = 2.0, 0.5
    for eps in (1e-1, 1e-2, 1e-4, 1e-6):
        y2 = y0 * (1 - eps)
        V2 = neg_velocity_from_depth(y0, V0, y2, "downstream")
        add("N1 limit y2->y0", f"S_tail/S_toe, y2/y0=1-{eps:g}",
            wave_speed(V2, y2, "downstream") / wave_speed(V0, y0, "downstream"), 1.0,
            "elementary-wave equation", 2 * eps if eps > 1e-3 else 1e-3)
    # N2: the elimination of y between the wave-speed and wave-position equations: the profile
    # must satisfy the velocity-depth equation and S t = s at every point (both directions)
    y0, V0, b0 = 3.2, 0.9, 50.0
    for direction in ("downstream", "upstream"):
        gate = "upstream" if direction == "downstream" else "downstream"
        Qi = V0 * y0 * b0
        r = compute_surge(Qi, Qi * (0.4 if direction == "downstream" else 1.6), b0, gate, y_i=y0)
        t = 900.0
        cf, ct = abs(r["S_lead"]), abs(r["S_trail"])
        s = np.linspace(ct * t * 1.0001, cf * t * 0.9999, 41)
        y, V, _ = _state_arrays(r, s / t)
        c_loc = np.sqrt(G * y)
        d = 2 * (math.sqrt(G * y0) - c_loc)
        res_v = np.max(np.abs(V - (V0 - d if direction == "downstream" else V0 + d)))
        res_c = np.max(np.abs(((V + c_loc) if direction == "downstream" else (c_loc - V)) * t - s))
        add_res(f"N2 residual ({direction})", "velocity-depth equation residual (m/s)", res_v,
                "velocity-depth and velocity-profile equations")
        add_res(f"N2 residual ({direction})", "wave-position equation residual (m)", res_c,
                "wave-speed and wave-position equations")
    # N3: conservation of mass over the whole wave: integral of (y - y0) ds = (q2 - q0) t (downstream)
    #     and the mirror image for the upstream wave
    for direction in ("downstream", "upstream"):
        gate = "upstream" if direction == "downstream" else "downstream"
        Qi = V0 * y0 * b0
        r = compute_surge(Qi, Qi * (0.4 if direction == "downstream" else 1.6), b0, gate, y_i=y0)
        t = 1200.0
        s = np.linspace(0.0, abs(r["S_lead"]) * t * 1.2, 400001)
        y, V, _ = _state_arrays(r, s / t)
        vol = np.trapezoid(y - y0, s)
        q0 = V0 * y0; q2 = r["V_f"] * r["y_f"]
        expected = (q2 - q0) * t if direction == "downstream" else (q0 - q2) * t
        add(f"N3 mass balance ({direction})", "volume change of the wave per unit width (m2)", vol, expected,
            "conservation of mass (integral of the continuity equation)", 1e-6)
    # N4: Ritter dam-break solution (V0 = 0, upstream-travelling negative surge), published form
    y0 = 1.0
    qmax = neg_max_discharge(y0, 0.0, 1.0)
    add("N4 Ritter dam break", "maximum unit discharge q/(sqrt(g) y0^1.5)", qmax / (math.sqrt(G) * y0 ** 1.5),
        8.0 / 27.0, "Ritter (1892); Stoker (1957)", 1e-9)
    r = compute_surge(0.0, qmax, 1.0, "downstream", y_i=y0)        # still water, gate opened: Q_i = 0
    add("N4 Ritter dam break", "depth at the gate y2/y0", r["y_f"] / y0, 4.0 / 9.0, "Ritter (1892); Stoker (1957)", 1e-6)
    add("N4 Ritter dam break", "flow velocity at the gate V2/sqrt(g y0)", r["V_f"] / math.sqrt(G * y0), 2.0 / 3.0,
        "Ritter (1892); Stoker (1957)", 1e-6)
    t = 100.0
    for frac in (0.25, 0.5, 0.75):
        s = frac * math.sqrt(G * y0) * t           # distance upstream of the gate
        y, V, _ = _state_arrays(r, np.array([s / t]))
        y_pub = (2 * math.sqrt(G * y0) + s / t) ** 2 / (9 * G)       # Ritter profile, s = -x
        v_pub = 2.0 / 3.0 * (math.sqrt(G * y0) - s / t)              # Ritter flow velocity, s = -x
        add("N4 Ritter dam break", f"depth y/y0 at s/(t sqrt(g y0))={frac}", float(y[0]) / y0, y_pub / y0,
            "Ritter (1892); Stoker (1957)", 1e-9)
        add("N4 Ritter dam break", f"flow velocity V/sqrt(g y0) at s/(t sqrt(g y0))={frac}",
            float(V[0]) / math.sqrt(G * y0), v_pub / math.sqrt(G * y0), "Ritter (1892); Stoker (1957)", 1e-9)
    # N5: closed gate (Q_f = 0), downstream wave: closed-form depth sqrt(g y2) = sqrt(g y0) - V0/2
    for y0, V0 in ((2.0, 0.5), (3.23, 0.64), (5.5, 0.9)):
        r = compute_surge(V0 * y0 * 50.0, 0.0, 50.0, "upstream", y_i=y0)
        y2_closed = (math.sqrt(y0) - V0 / (2 * math.sqrt(G))) ** 2
        add("N5 closed gate", f"y2 (m), y0={y0}, V0={V0}", r["y_f"], y2_closed,
            "velocity-depth equation with V = 0", 1e-9)

    # ---------------- one model for both waves ----------------
    # U1: the wave is decided by the initial and the final discharge (and the end of the gate)
    Qi = SITE["release_2024_cms"]; bU = 50.0
    yU, VU, cU = ambient_state(Qi, bU)
    Qmax = neg_max_discharge(yU, VU, bU)
    cases = [("upstream", 3.0, "positive, downstream"), ("upstream", 0.5, "negative, downstream"),
             ("upstream", 0.0, "negative, downstream"), ("downstream", 0.5, "positive, upstream"),
             ("downstream", 0.0, "positive, upstream"), ("downstream", 1.25, "negative, upstream"),
             ("downstream", Qmax / Qi, "negative, upstream"), ("upstream", 1.0, "none, none")]
    for gate, ratio, expect in cases:
        kind, direction = classify_operation(Qi, ratio * Qi, gate)
        r = compute_surge(Qi, ratio * Qi, bU, gate)
        got = f"{r['kind']}, {r['direction'] if r['direction'] else 'none'}"
        add_label("U1 wave type from Q_i, Q_f", f"Q_f/Q_i = {ratio:.3g}, gate at the {gate} end", got, expect,
                  "rule of Table 3.1")
    try:
        compute_surge(Qi, 1.05 * Qmax, bU, "downstream"); rejected = False
    except ValueError:
        rejected = True
    add_label("U1 wave type from Q_i, Q_f", "Q_f above the choking discharge is rejected",
              "rejected" if rejected else "accepted", "rejected", "limit of Table 3.1")
    # U2: flow velocity, celerity and wave speed are three different quantities; S = V +/- c
    for gate, ratio in (("upstream", 3.0), ("downstream", 0.5)):
        r = compute_surge(Qi, ratio * Qi, bU, gate)
        add_res("U2 S = V +/- c", f"|S - V| - c_s, positive surge, {r['direction']} (m/s)",
                abs(r["S_lead"] - r["V_i"]) - r["c_s"], "definition of celerity and wave speed")
    for gate, ratio in (("upstream", 0.5), ("downstream", 1.25)):
        r = compute_surge(Qi, ratio * Qi, bU, gate)
        add_res("U2 S = V +/- c", f"|S_toe - V_i| - c_i, negative surge, {r['direction']} (m/s)",
                abs(r["S_lead"] - r["V_i"]) - math.sqrt(G * r["y_i"]), "definition of celerity and wave speed")
        add_res("U2 S = V +/- c", f"|S_tail - V_f| - c_f, negative surge, {r['direction']} (m/s)",
                abs(r["S_trail"] - r["V_f"]) - math.sqrt(G * r["y_f"]), "definition of celerity and wave speed")
    # U3: parameters at different distances
    t = 1800.0
    for gate, ratio in (("upstream", 0.4), ("downstream", 1.6)):
        r = compute_surge(Qi, ratio * Qi, bU, gate)
        for edge, S_edge, y_e, V_e in (("toe", r["S_lead"], r["y_i"], r["V_i"]),
                                       ("tail", r["S_trail"], r["y_f"], r["V_f"])):
            df = surge_parameters(r, [abs(S_edge) * t * (1 - 1e-9) if edge == "toe" else abs(S_edge) * t * (1 + 1e-9)], t)
            add(f"U3 distances ({r['direction']})", f"depth at the {edge} (m)", float(df.y[0]), y_e,
                "continuity of the profile at the edge", 1e-6)
            add(f"U3 distances ({r['direction']})", f"flow velocity at the {edge} (m/s)", float(df.V[0]), V_e,
                "continuity of the profile at the edge", 1e-6)
        dd = np.linspace(abs(r["S_trail"]) * t * 1.001, abs(r["S_lead"]) * t * 0.999, 30)
        df = surge_parameters(r, dd, t)
        mono = bool(np.all(np.diff(df.y) > 0))
        add_label(f"U3 distances ({r['direction']})", "depth rises from tail to toe", "monotonic" if mono else "not monotonic",
                  "monotonic", "negative surge is a rarefaction")
    rp = compute_surge(Qi, 3 * Qi, bU, "upstream")
    xf = abs(rp["S_lead"]) * t
    dfp = surge_parameters(rp, [0.5 * xf, 1.5 * xf], t)
    add("U3 distances (positive)", "depth behind the front (m)", float(dfp.y[0]), rp["y_f"], "step at the front", 1e-12)
    add("U3 distances (positive)", "depth ahead of the front (m)", float(dfp.y[1]), rp["y_i"], "step at the front", 1e-12)

    # N6: independent numerical solution of the Saint-Venant equations (code-to-code check)
    if with_numerical:
        b = 50.0; L = REACH; T = 600.0; nx = 2000
        Q0 = SITE["release_2024_cms"]
        rn1 = compute_surge(Q0, 0.4 * Q0, b, "upstream"); y0, V0 = rn1["y_i"], rn1["V_i"]
        src = "finite-volume solution of the Saint-Venant equations"
        # negative surge, release cut to 40 %  (downstream-travelling)
        x, h, u = _sv_case(rn1, T)
        add("N6 numerical (Saint-Venant)", "negative, release cut to 40 %: depth at the gate y2 (m)",
            float(h[3]), rn1["y_f"], src, 0.02)
        xm = float(x[np.argmin(np.abs(h - 0.5 * (y0 + 0.5 * (y0 + rn1["y_f"]))))])  # near the toe
        ym = surge_parameters(rn1, [xm], T).y[0]
        add("N6 numerical (Saint-Venant)", f"negative, release cut to 40 %: depth at x = {xm:.0f} m (m)",
            float(np.interp(xm, x, h)), float(ym), src, 0.02)
        # negative surge, gate opened (flow x 1.6), upstream-travelling, gate at x = L
        rn2 = compute_surge(Q0, 1.6 * Q0, b, "downstream")
        x2, h2, u2 = _sv_case(rn2, T)
        add("N6 numerical (Saint-Venant)", "negative, gate opened x1.6: depth at the gate y2 (m)",
            float(h2[3]), rn2["y_f"], src, 0.02)
        s_mid = 0.5 * (abs(rn2["S_lead"]) + abs(rn2["S_trail"])) * T
        ym = surge_parameters(rn2, [s_mid], T).y[0]
        add("N6 numerical (Saint-Venant)", f"negative, gate opened x1.6: depth at s = {s_mid:.0f} m (m)",
            float(np.interp(s_mid, x2, h2)), float(ym), src, 0.02)
        # positive surge, release x3 (downstream-travelling)
        rp1 = compute_surge(Q0, 3.0 * Q0, b, "upstream")
        x3, h3, u3 = _sv_case(rp1, T)
        add("N6 numerical (Saint-Venant)", "positive, release x3: depth behind the front y2 (m)",
            float(h3[3]), rp1["y_f"], src, 0.02)
        front = float(x3[np.argmin(np.abs(h3 - 0.5 * (rp1["y_i"] + rp1["y_f"])))])
        add("N6 numerical (Saint-Venant)", "positive, release x3: front position at 600 s (m)",
            front, rp1["S_lead"] * T, src, 0.02)
        # positive surge, closure to 25 % at the downstream end (upstream-travelling)
        rp2 = compute_surge(Q0, 0.25 * Q0, b, "downstream")
        x4, h4, u4 = _sv_case(rp2, T)
        add("N6 numerical (Saint-Venant)", "positive, closure to 25 %: depth behind the front y2 (m)",
            float(h4[3]), rp2["y_f"], src, 0.02)
        front = float(x4[np.argmin(np.abs(h4 - 0.5 * (rp2["y_i"] + rp2["y_f"])))])
        add("N6 numerical (Saint-Venant)", "positive, closure to 25 %: front distance from the gate at 600 s (m)",
            front, abs(rp2["S_lead"]) * T, src, 0.02)
        # N7: negative surge at different distances: depth, flow velocity and celerity against the
        # numerical solution at one quarter, one half and three quarters of the length of the wave
        for label, r, (xs, hs, us) in (("release cut to 40 %", rn1, (x, h, u)), ("gate opened x1.6", rn2, (x2, h2, u2))):
            a, b_, _ = wave_extent(r, T)
            for f in (0.25, 0.5, 0.75):
                s = b_ + f * (a - b_)
                p = surge_parameters(r, [s], T).iloc[0]
                hn, un = float(np.interp(s, xs, hs)), float(np.interp(s, xs, us))
                add("N7 numerical at distances", f"{label}: depth at s = {s:.0f} m (m)", float(p.y), hn, src, 0.02)
                add("N7 numerical at distances", f"{label}: flow velocity at s = {s:.0f} m (m/s)", float(p.V), un, src, 0.02)
    df = pd.DataFrame(rows)
    if outdir:
        os.makedirs(outdir, exist_ok=True); df.to_csv(os.path.join(outdir, "validation_results.csv"), index=False)
    return df


# --------------------------------------------------------------------------
# 6. Oyan application
# --------------------------------------------------------------------------
# Base flows derived from the 2020-2025 Earth Engine record (dam-site discharge by drainage-area
# ratio).  Used when the record itself is not present.
BASE_FLOWS_RECORD = {"q50": 17.3, "q90": 98.9, "q99": 479.4}
BASE_FLOWS: dict = {}
BASIN_INFO: dict = {}
BASE_LABELS = {"q50": "Q50", "q90": "Q90", "q99": "Q99", "op2024": "2024 release"}


def load_forcing(csv_path, summary_path=None, dam_area_km2=None) -> pd.DataFrame:
    """Read the Earth Engine daily record (2020-2025): catchment-mean ERA5-Land runoff over the
    HydroSHEDS basin that contains the dam.  Discharge at the dam: Q_dam = runoff_depth x A_dam /
    86400, with A_dam the published catchment area."""
    df = pd.read_csv(csv_path, parse_dates=["date"])
    A = dam_area_km2 or SITE["catchment_km2"]
    info = json.load(open(summary_path)) if summary_path and os.path.exists(summary_path) else {}
    BASIN_INFO.update(info); BASIN_INFO["dam_area_km2"] = A
    df["Q_basin_cms"] = df["Q_cms"]
    df["Q_dam_cms"] = df["runoff_mm"] / 1000.0 * A * 1e6 / 86400.0
    return df


def configure_base_flows(df: pd.DataFrame | None = None) -> dict:
    """Scenario base flows: Q50, Q90, Q99 of the 2020-2025 dam-site discharge, plus the published
    2024 release."""
    if df is not None:
        q = df["Q_dam_cms"].quantile([.5, .9, .99]).values
        vals = {"q50": float(q[0]), "q90": float(q[1]), "q99": float(q[2])}
    else:
        vals = dict(BASE_FLOWS_RECORD)
    BASE_FLOWS.clear()
    BASE_FLOWS.update(vals); BASE_FLOWS["op2024"] = SITE["release_2024_cms"]
    return BASE_FLOWS


def _times(r):
    """Travel times (h) of the leading and the trailing edge of the wave over the reach."""
    tl = REACH / abs(r["S_lead"]) / 3600.0
    tt = REACH / abs(r["S_trail"]) / 3600.0 if abs(r["S_trail"]) > 1e-9 else float("inf")
    return tl, tt


def scenario_table(gate, factors, bases, widths=None, with_max=False) -> pd.DataFrame:
    """Gate operations at one end of the channel: for each width and base flow Q_i the final
    discharge is Q_f = factor x Q_i (and the choking discharge if with_max).  The same call
    gives positive or negative surges, as decided by Q_i, Q_f and the gate."""
    widths = widths or [50.0]
    rows = []
    for b in widths:
        for bk in bases:
            Q_i = BASE_FLOWS[bk]
            y_i, V_i, c_i = ambient_state(Q_i, b)
            qmax = neg_max_discharge(y_i, V_i, b) if with_max else None
            for f in list(factors) + (["max"] if with_max else []):
                Q_f = qmax if f == "max" else Q_i * f
                r = compute_surge(Q_i, Q_f, b, gate)
                r.update(width=b, base=bk, factor=Q_f / Q_i, choked=(f == "max"))
                r["t_lead_h"], r["t_trail_h"] = _times(r)
                if r["kind"] == "negative":
                    r["length_at_reach_m"] = REACH * (1 - abs(r["S_trail"]) / abs(r["S_lead"]))
                rows.append(r)
    return pd.DataFrame(rows)


def release_increase(widths=None, ratios=(2, 5, 12), bases=("q50", "q90", "q99", "op2024")):
    """Case 1: release increased at the dam (gate at the upstream end, Q_f > Q_i): positive surge."""
    return scenario_table("upstream", ratios, bases, widths)


def release_reduction(widths=None, fracs=(0.75, 0.5, 0.25, 0.0), bases=("q50", "q90", "q99", "op2024")):
    """Case 2: release reduced at the dam (gate at the upstream end, Q_f < Q_i): negative surge."""
    return scenario_table("upstream", fracs, bases, widths)


def downstream_reduction(widths=None, fracs=(0.5, 0.0), bases=("q90", "op2024", "q99")):
    """Case 3: flow reduced at the downstream end (Q_f < Q_i): positive surge travelling upstream."""
    return scenario_table("downstream", fracs, bases, widths)


def downstream_opening(widths=None, ratios=(1.25, 1.5, 1.7), bases=("q90", "op2024", "q99")):
    """Case 4: gate opened at the downstream end (Q_f > Q_i, up to Q_max): negative surge
    travelling upstream."""
    return scenario_table("downstream", ratios, bases, widths, with_max=True)


def ambient_table(widths=None, bases=("q50", "q90", "q99", "op2024")) -> pd.DataFrame:
    """Initial state of each base flow: depth, flow velocity, celerity and Froude number."""
    widths = widths or [50.0]
    rows = []
    for b in widths:
        for bk in bases:
            y, V, c = ambient_state(BASE_FLOWS[bk], b)
            rows.append(dict(width=b, base=bk, Q_i=BASE_FLOWS[bk], y_i=y, V_i=V, c_i=c, Fr_i=V / c,
                             S_down=V + c, S_up=c - V))
    return pd.DataFrame(rows)


def width_cases(b_list=None, Q_key="op2024", frac=0.5) -> pd.DataFrame:
    """The same operation (positive release x3 and negative cut to 50 %) in each published width."""
    b_list = b_list or sorted(set(SITE["width_sites_2020_m"]))
    rows = []
    Q1 = BASE_FLOWS[Q_key]
    for b in b_list:
        p = compute_surge(Q1, 3 * Q1, b, "upstream")
        n = compute_surge(Q1, frac * Q1, b, "upstream")
        tl, tt = _times(n)
        rows.append(dict(width=b, y_i=p["y_i"], V_i=p["V_i"], c_i=p["c_i"],
                         pos_y_f=p["y_f"], pos_height=p["height"], pos_V_f=p["V_f"], pos_c_s=p["c_s"],
                         pos_S=p["S_lead"], pos_t_h=_times(p)[0],
                         neg_y_f=n["y_f"], neg_drop=n["drop"], neg_V_f=n["V_f"], neg_c_f=n["c_f"],
                         neg_S_toe=n["S_lead"], neg_S_tail=n["S_trail"], neg_t_toe_h=tl, neg_t_tail_h=tt))
    return pd.DataFrame(rows)


# Negative surges of the 2024 release in the 50 m channel for which the parameters are computed
# at different distances (time t after the operation chosen so that the wave lies in the reach)
DISTANCE_CASES = {
    "case2": dict(factor=0.25, gate="upstream", t=2700.0,
                  distances=[0, 10000, 15000, 16000, 17000, 18000, 19000, 20000]),
    "case4": dict(factor=1.5, gate="downstream", t=3600.0,
                  distances=[0, 5000, 10000, 11000, 12000, 13000, 14000, 15000, 20000]),
}
SECTIONS = [2500, 5000, 10000, 15000, 20000]


def negative_distance_tables(b=50.0, base="op2024"):
    """Parameters of the two negative surges (cases 2 and 4) at different distances from the gate."""
    out = {}
    for key, c in DISTANCE_CASES.items():
        Q_i = BASE_FLOWS[base]
        r = compute_surge(Q_i, c["factor"] * Q_i, b, c["gate"])
        df = surge_parameters(r, c["distances"], c["t"])
        df.insert(0, "case", key); df["t_s"] = c["t"]
        out[key] = (r, df)
    return out


def arrival_table(b=50.0, base="op2024", sections=None) -> pd.DataFrame:
    """Arrival of the toe and the tail of the two negative surges at sections at different distances."""
    sections = sections or SECTIONS
    rows = []
    for key, c in DISTANCE_CASES.items():
        Q_i = BASE_FLOWS[base]
        r = compute_surge(Q_i, c["factor"] * Q_i, b, c["gate"])
        tl, tt = arrival_times(r, sections)
        for s, a, bb in zip(sections, tl, tt):
            rows.append(dict(case=key, s_m=s, t_toe_h=a / 3600, t_tail_h=bb / 3600, duration_min=(bb - a) / 60))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 7. Figures
# --------------------------------------------------------------------------
def make_figures(outdir="results"):
    """Draw the figures of the report from the model (Matplotlib)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                         "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})
    os.makedirs(outdir, exist_ok=True)
    if not BASE_FLOWS:
        configure_base_flows(None)
    b = 50.0
    Q0 = BASE_FLOWS["op2024"]; y0, V0, c0 = ambient_state(Q0, b)
    blue, red, grey, green = "#1f5fa8", "#b2312b", "#555555", "#2e7d32"
    save = lambda fig, name: (fig.savefig(os.path.join(outdir, name)), plt.close(fig))

    # F0: positive surge and the control volume that moves with the front (Figure 3.1)
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.9); ax.axis("off"); ax.grid(False)
    ax.add_patch(Rectangle((0, 0), 10, 0.35, color="#8b7355"))
    ax.add_patch(Polygon([(0, .35), (0, 1.75), (4.2, 1.75), (4.6, 3.0), (10, 3.0), (10, .35)], color="#a8cdea"))
    ax.add_patch(Polygon([(4.2, .35), (4.2, 1.75), (4.6, 3.0), (10, 3.0), (10, .35)], color="#7fb0da"))
    ax.plot([0, 4.2, 4.6, 10], [1.75, 1.75, 3.0, 3.0], color="blue", lw=2.5)
    ax.add_patch(Rectangle((3.4, .35), 2.0, 3.35, fill=False, ls="--", lw=1.3, ec="k"))
    ax.text(3.4, 3.85, "1", ha="center", fontsize=11); ax.text(5.4, 3.85, "2", ha="center", fontsize=11)
    arr = lambda p, q, **k: ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, lw=1.6, **k))
    arr((5.2, 4.5), (3.0, 4.5), color="k")
    ax.text(4.1, 4.68, "wave speed $|S|$ of the front, relative to the bed", ha="center", fontsize=8.5)
    arr((0.4, 0.95), (1.9, 0.95), color="k")
    ax.text(0.4, 1.12, "flow velocity $V_1$", fontsize=8.5); ax.text(0.4, 1.5, "depth $y_1$", fontsize=8.5)
    arr((7.2, 1.2), (8.7, 1.2), color="w")
    ax.text(6.4, 2.2, "depth $y_2$", fontsize=8.5, color="w"); ax.text(6.4, 1.8, "flow velocity $V_2$", fontsize=8.5, color="w")
    ax.text(4.1, 5.45, "surge celerity $c_s = V_1 + |S|$ (speed of the front relative to the water ahead)", ha="center", fontsize=8.5)
    save(fig, "fig_positive_schematic.png")

    # F1: schematic of the two negative surges (model profiles)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for a_ in ax: a_.title.set_fontsize(8.5)
    r = compute_surge(Q0, 0.25 * Q0, b, "upstream")
    t = 1800.0
    s = np.linspace(0, 1.25 * abs(r["S_lead"]) * t, 800)
    y = surge_parameters(r, s, t).y.values
    ax[0].fill_between(s / 1000, 0, y, color="#9cc3e6"); ax[0].plot(s / 1000, y, color=blue, lw=1.5)
    ax[0].axhline(y0, color=grey, lw=0.8, ls=":")
    ax[0].axvline(0, color="k", lw=4)
    ax[0].set(xlabel="distance downstream of the gate (km)", ylabel="depth (m)", ylim=(0, y0 * 1.25),
              title="(a) gate closing: wave moves downstream")
    ax[0].annotate("toe, wave speed $V_0+c_0$", xy=(abs(r["S_lead"]) * t / 1000, y0),
                   xytext=(abs(r["S_lead"]) * t / 1000 * 0.45, y0 * 1.12), arrowprops=dict(arrowstyle="->"), fontsize=8)
    ax[0].annotate("tail, wave speed $V_2+c_2$", xy=(abs(r["S_trail"]) * t / 1000, r["y_f"]),
                   xytext=(abs(r["S_trail"]) * t / 1000 * 0.3, r["y_f"] * 0.55), arrowprops=dict(arrowstyle="->"), fontsize=8)
    r2 = compute_surge(Q0, 1.6 * Q0, b, "downstream")
    s = np.linspace(0, 1.25 * abs(r2["S_lead"]) * t, 800)
    y = surge_parameters(r2, s, t).y.values
    ax[1].fill_between(-s / 1000, 0, y, color="#9cc3e6"); ax[1].plot(-s / 1000, y, color=blue, lw=1.5)
    ax[1].axhline(y0, color=grey, lw=0.8, ls=":")
    ax[1].axvline(0, color="k", lw=4)
    ax[1].set(xlabel="distance upstream of the gate (km)", ylim=(0, y0 * 1.25),
              title="(b) gate opening: wave moves upstream")
    ax[1].annotate("toe, wave speed $c_0-V_0$", xy=(-abs(r2["S_lead"]) * t / 1000, y0),
                   xytext=(-abs(r2["S_lead"]) * t / 1000 * 0.9, y0 * 1.12), arrowprops=dict(arrowstyle="->"), fontsize=8)
    ax[1].annotate("tail, wave speed $c_2-V_2$", xy=(-abs(r2["S_trail"]) * t / 1000, r2["y_f"]),
                   xytext=(-abs(r2["S_trail"]) * t / 1000 * 2.1, r2["y_f"] * 0.45), arrowprops=dict(arrowstyle="->"), fontsize=8)
    fig.tight_layout(); save(fig, "fig_negative_schematic.png")

    # F2: elementary-wave limit, positive and negative
    eps = np.logspace(-6, -0.7, 60)
    wpos = np.array([surge_celerity(1.0, 1 + e) / math.sqrt(G) for e in eps])
    yn, Vn = 2.0, 0.5
    sneg = np.array([wave_speed(neg_velocity_from_depth(yn, Vn, yn * (1 - e), "downstream"), yn * (1 - e), "downstream")
                     / wave_speed(Vn, yn, "downstream") for e in eps])
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    ax[0].loglog(eps, wpos - 1, color=blue, label="model"); ax[0].loglog(eps, 0.75 * eps, "k--", label="first order, $0.75\\,\\delta$")
    ax[0].set(xlabel="relative surge height $(y_2-y_1)/y_1$", ylabel="$c_s/c_1-1$", title="(a) positive surge"); ax[0].legend()
    ax[1].loglog(eps, 1 - sneg, color=red, label="model")
    k = (1 - sneg)[0] / eps[0]
    ax[1].loglog(eps, k * eps, "k--", label=f"first order, ${k:.3f}\\,\\delta$")
    ax[1].set(xlabel="relative depth drop $(y_0-y_2)/y_0$", ylabel="$1-S_{tail}/S_{toe}$", title="(b) negative surge"); ax[1].legend()
    fig.tight_layout(); save(fig, "fig_elementary_limit.png")

    # F3: Ritter dam-break solution: model against the published solution
    yR = 1.0
    rr = compute_surge(0.0, neg_max_discharge(yR, 0.0, 1.0), 1.0, "downstream", y_i=yR)
    tt = 100.0; ss = np.linspace(0, 1.2 * math.sqrt(G * yR) * tt, 400)
    dfR = surge_parameters(rr, ss, tt)
    xi = ss / (tt * math.sqrt(G * yR))
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    xp = np.linspace(0, 1.0, 11)
    ax[0].plot(xi, dfR.y / yR, color=blue, label="model")
    ax[0].plot(xp, (2 + xp) ** 2 / 9, "o", mfc="none", color=red, label="Ritter (1892)")
    ax[0].set(xlabel="$s/(t\\sqrt{gy_0})$", ylabel="$y/y_0$", title="(a) depth"); ax[0].legend()
    ax[1].plot(xi, dfR.V / math.sqrt(G * yR), color=blue, label="model")
    ax[1].plot(xp, 2 / 3 * (1 - xp), "o", mfc="none", color=red, label="Ritter (1892)")
    ax[1].set(xlabel="$s/(t\\sqrt{gy_0})$", ylabel="$V/\\sqrt{gy_0}$", title="(b) flow velocity"); ax[1].legend()
    fig.tight_layout(); save(fig, "fig_ritter.png")

    # F4: code-to-code check against the Saint-Venant solution (depth, four cases)
    T = 600.0
    cases = [("(a) negative: release cut to 40 %", "upstream", 0.4), ("(b) negative: gate opened, flow $\\times$1.6", "downstream", 1.6),
             ("(c) positive: release $\\times$3", "upstream", 3.0), ("(d) positive: closure to 25 %", "downstream", 0.25)]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0))
    for ax, (ttl, gate, fr) in zip(axs.ravel(), cases):
        r = compute_surge(Q0, fr * Q0, b, gate)
        d, h, u = _sv_case(r, T)
        sm = np.linspace(0, 1.15 * abs(r["S_lead"]) * T, 800)
        ym = surge_parameters(r, sm, T).y.values
        ax.plot(d[::25] / 1000, h[::25], "o", ms=3, mfc="none", color=red, label="Saint-Venant (finite volume)")
        ax.plot(sm / 1000, ym, color=blue, lw=1.3, label="surge model")
        ax.set(title=ttl, xlabel="distance from the gate (km)", ylabel="depth (m)"); ax.set_xlim(0, 8)
        if ax is axs[0, 0]: ax.legend(fontsize=7)
    fig.tight_layout(); save(fig, "fig_numerical_check.png")

    # F5: Oyan operations - depth profiles
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
    rp = compute_surge(Q0, 3.0 * Q0, b, "upstream")
    for t_min, col in ((10, "#9ecae1"), (20, "#4292c6"), (30, "#08519c")):
        t = t_min * 60.0; s = np.linspace(0, 20000, 800)
        ax[0].plot(s / 1000, surge_parameters(rp, s, t).y.values, color=col, label=f"{t_min} min")
    ax[0].set(xlabel="distance downstream of the dam (km)", ylabel="depth (m)",
              title="(a) release 208 to 624 m$^3$/s (positive surge)"); ax[0].legend()
    rn = compute_surge(Q0, 0.25 * Q0, b, "upstream")
    for t_min, col in ((10, "#fcbba1"), (30, "#fb6a4a"), (50, "#a50f15")):
        t = t_min * 60.0; s = np.linspace(0, 20000, 2000)
        ax[1].plot(s / 1000, surge_parameters(rn, s, t).y.values, color=col, label=f"{t_min} min")
    ax[1].set(xlabel="distance downstream of the dam (km)", ylabel="depth (m)",
              title="(b) release 208 to 52 m$^3$/s (negative surge)"); ax[1].legend()
    fig.tight_layout(); save(fig, "fig_oyan_profiles.png")

    # F6: Oyan operations - depth hydrographs at 20 km from the gate
    th = np.linspace(0, 3.0, 1500); ts = th * 3600.0; Lr = REACH
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for ratio, col, lab in ((3, blue, "release $\\times$3 (positive)"), (5, green, "release $\\times$5 (positive)")):
        r_ = compute_surge(Q0, ratio * Q0, b, "upstream")
        ax[0].plot(th, section_history(r_, Lr, ts)[0] - y0, color=col, label=lab)
    for fr, col in ((0.5, "#fb6a4a"), (0.0, "#a50f15")):
        r_ = compute_surge(Q0, fr * Q0, b, "upstream")
        ax[0].plot(th, section_history(r_, Lr, ts)[0] - y0, color=col, label=f"release cut to {int(fr * 100)} % (negative)")
    ax[0].set(xlabel="time after the gate operation (h)", ylabel="depth change at 20 km (m)",
              title="(a) downstream-travelling waves"); ax[0].legend(fontsize=7)
    r_ = compute_surge(Q0, 0.25 * Q0, b, "downstream")
    ax[1].plot(th, section_history(r_, Lr, ts)[0] - y0, color=blue, label="closure to 25 % (positive)")
    for ratio, col in ((1.25, "#fb6a4a"), (1.7, "#a50f15")):
        r_ = compute_surge(Q0, ratio * Q0, b, "downstream")
        ax[1].plot(th, section_history(r_, Lr, ts)[0] - y0, color=col, label=f"flow raised $\\times${ratio} (negative)")
    ax[1].set(xlabel="time after the gate operation (h)", ylabel="depth change at 20 km (m)",
              title="(b) upstream-travelling waves"); ax[1].legend(fontsize=7)
    fig.tight_layout(); save(fig, "fig_oyan_hydrographs.png")

    # F7: negative surge at different distances: depth, flow velocity and celerity against the
    # numerical solution (celerity of the numerical solution is sqrt(g h))
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0))
    titles = {"case2": "release cut from 208 to 52 m$^3$/s,\n{t:.2f} h after the operation",
              "case4": "gate opened, flow raised from 208 to 312 m$^3$/s,\n{t:.2f} h after the operation"}
    xlims = {"case2": (10, 20), "case4": (4, 20)}
    for j, (key, c) in enumerate(DISTANCE_CASES.items()):
        r = compute_surge(Q0, c["factor"] * Q0, b, c["gate"])
        d, h, u = _sv_case(r, c["t"])
        sm = np.linspace(0, REACH, 4000)
        p = surge_parameters(r, sm, c["t"])
        a1, a2 = axs[0, j], axs[1, j]
        a1.plot(d[::20] / 1000, h[::20], "o", ms=3, mfc="none", color=red, label="Saint-Venant")
        a1.plot(sm / 1000, p.y, color=blue, lw=1.4, label="surge model")
        a1.set(title=("(a) " if j == 0 else "(b) ") + titles[key].format(t=c["t"] / 3600), ylabel="depth $y$ (m)")
        a1.title.set_fontsize(7.5); a1.legend(fontsize=7)
        a2.plot(sm / 1000, p.c, color=blue, lw=1.4, label="celerity $c=\\sqrt{gy}$ (model)")
        a2.plot(d[::20] / 1000, np.sqrt(G * h[::20]), "s", ms=3, mfc="none", color=blue, label="celerity (Saint-Venant)")
        a2.plot(sm / 1000, p.V, color=green, lw=1.4, label="flow velocity $V$ (model)")
        a2.plot(d[::20] / 1000, u[::20] * (1.0), "o", ms=3, mfc="none", color=green, label="flow velocity (Saint-Venant)")
        a2.set(ylabel="m/s", xlabel="distance from the gate (km)", ylim=(0, 6.5))
        a2.legend(fontsize=6.5, loc="center right")
        for a_ in (a1, a2): a_.set_xlim(*xlims[key])
    fig.tight_layout(); save(fig, "fig_negative_distances.png")

    # F8: Favre-wave problem (Lteif & Gerbi, 2021): jump height and impact flow velocity against F
    cF = FAVRE_CASE; gF = cF["g"]; h0 = cF["h0"]
    Fs = np.linspace(1.02, 1.36, 40)
    v0 = np.array([math.sqrt(gF * h0) * (F - (1 + math.sqrt(1 + 8 * F ** 2)) / (4 * F)) for F in Fs])
    am = np.array([positive_from_discharge(h0, v, 0.0, 1.0, direction="upstream", g=gF)["height"] / h0 for v in v0])
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ax[0].plot(Fs, am, "k", label="model"); ax[0].plot([cF["F"]], [cF["am_pub"] / h0], "s", color="r", ms=7, label="published (0.215 $h_0$)")
    ax[0].set(xlabel="$F$", ylabel="$a_m / h_0$"); ax[0].legend()
    ax[1].plot(Fs, v0, "k", label="model"); ax[1].plot([cF["F"]], [cF["v0_pub"]], "s", color="r", ms=7, label="published (0.6490 m/s)")
    ax[1].set(xlabel="$F$", ylabel="impact flow velocity $v_0$ (m/s), $g$ = 10, $h_0$ = 1 m"); ax[1].legend()
    fig.tight_layout(); save(fig, "fig_favre.png")

    # F9: Belanger relation with the regimes of Zheng et al. (2018)
    z = ZHENG
    edges = [1.0, z["fr_smooth_to_rough"], float(np.mean(z["fr_to_undular"])),
             float(np.mean(z["fr_undular_to_breaking_undular"])), float(np.mean(z["fr_to_breaking"])), 2.2]
    cols = ["#e8f0fb", "#dcebdc", "#f7f1cf", "#f8dcc8", "#f2cccc"]; labs = ["1", "2a", "2b", "3", "4"]
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    for i in range(5):
        ax.axvspan(edges[i], edges[i + 1], color=cols[i], lw=0)
        ax.text((edges[i] + min(edges[i + 1], 2.2)) / 2, 2.38, labs[i], ha="center", fontsize=7)
    Fx = np.linspace(1.0, 2.2, 200)
    ax.plot(Fx, [belanger(f) for f in Fx], "k", lw=2)
    ax.plot([cF["F"]], [belanger(cF["F"])], "o", color="r", label="Favre-wave test case $F$ = 1.16")
    ax.set(xlim=(1.0, 2.2), ylim=(1.0, 2.5), xlabel="Surge Froude number, $Fr_s = c_s/c_1$", ylabel="$y_2$ / $y_1$")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); save(fig, "fig_belanger.png")


# --------------------------------------------------------------------------
# 8. Earth Engine extraction (build dataset, 2020-2025)
# --------------------------------------------------------------------------
def gee_extract(project: str, outdir: str = "results", start="2020-01-01", end="2026-01-01"):
    """Derive the basin containing the dam from HydroSHEDS, then daily ERA5-Land precipitation and runoff
    (2020-2025).  Writes gee_oyan_daily_2020_2025.csv and gee_basin_summary.json.  Requires
    `pip install earthengine-api` and `earthengine authenticate`."""
    import ee
    ee.Initialize(project=project)
    dam = ee.Geometry.Point([SITE["dam_lon"], SITE["dam_lat"]])
    basin = ee.FeatureCollection("WWF/HydroSHEDS/v1/Basins/hybas_6").filterBounds(dam).first()
    geom = basin.geometry(); area_km2 = geom.area(1).divide(1e6).getInfo()
    era = (ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").filterDate(start, end)
           .select(["total_precipitation_sum", "surface_runoff_sum", "sub_surface_runoff_sum"]))

    def stat(img):
        d = img.reduceRegion(ee.Reducer.mean(), geom, 9000, maxPixels=1e9)
        return ee.Feature(None, d.set("date", img.date().format("YYYY-MM-dd")))

    fc = era.map(stat).getInfo()["features"]
    df = pd.DataFrame([f["properties"] for f in fc])
    df["precip_mm"] = df["total_precipitation_sum"] * 1000.0
    df["runoff_mm"] = (df["surface_runoff_sum"] + df["sub_surface_runoff_sum"]) * 1000.0
    df["Q_cms"] = df["runoff_mm"] / 1000.0 * area_km2 * 1e6 / 86400.0
    os.makedirs(outdir, exist_ok=True)
    df.to_csv(os.path.join(outdir, "gee_oyan_daily_2020_2025.csv"), index=False)
    summ = {"basin_area_km2": area_km2, "mean_annual_precip_mm": float(df["precip_mm"].sum() / 6),
            "Q50": float(df["Q_cms"].quantile(.5)), "Q90": float(df["Q_cms"].quantile(.9)),
            "Q99": float(df["Q_cms"].quantile(.99))}
    json.dump(summ, open(os.path.join(outdir, "gee_basin_summary.json"), "w"), indent=2)
    return df, summ


# --------------------------------------------------------------------------
TEMPLATE = """name,gate,Q_i,Q_f,b,y_i,S0,n,t_h,distances_km,reach_km
Release raised x3 at the dam,upstream,208,624,50,,0.0005,0.035,0.5,5 10 15 20,20
Release cut to 25 % at the dam,upstream,208,52,50,,0.0005,0.035,0.75,10 15 16 17 18 19 20,20
Flow cut at the downstream end,downstream,208,52,50,,0.0005,0.035,0.5,5 10 15 20,20
Gate opened at the downstream end,downstream,208,312,50,,0.0005,0.035,1.0,5 10 12 14 16 20,20
"""
_ALIASES = {"gate": ["gate", "gate_end", "gate_at"], "Q_i": ["q_i", "qi", "initial_discharge", "q_initial"],
            "Q_f": ["q_f", "qf", "final_discharge", "q_final"], "b": ["b", "width", "width_m"],
            "name": ["name", "case", "id", "operation"], "y_i": ["y_i", "yi", "initial_depth"],
            "S0": ["s0", "slope", "bed_slope"], "n": ["n", "manning", "manning_n"], "t_h": ["t_h", "time_h", "t"],
            "distances_km": ["distances_km", "distances", "d_km"], "reach_km": ["reach_km", "reach", "l_km"]}


def _columns(df):
    low = {c.strip().lower(): c for c in df.columns}
    out = {}
    for key, names in _ALIASES.items():
        for n_ in names:
            if n_ in low: out[key] = low[n_]; break
    missing = [k for k in ("gate", "Q_i", "Q_f", "b") if k not in out]
    if missing:
        raise ValueError("the data file needs the columns gate, Q_i, Q_f and b (missing: " + ", ".join(missing) + ")")
    return out


def run_provided(path, outdir):
    """Run the model on gate operations that the user provides in a CSV file.  The wave type of each
    row is decided by its Q_i, Q_f and gate.  Rows that cannot be computed are reported, not skipped silently."""
    os.makedirs(outdir, exist_ok=True)
    df = pd.read_csv(path); col = _columns(df)
    get = lambda r, k, default=None: (r[col[k]] if k in col and pd.notna(r[col[k]]) else default)
    res_rows, dist_rows = [], []
    print("=" * 78); print("THE POSITIVE AND NEGATIVE SURGE MODEL: provided data:", path); print("=" * 78)
    for i, r in df.iterrows():
        name = str(get(r, "name", f"row {i + 1}"))
        try:
            gate = str(r[col["gate"]]).strip().lower()
            res = compute_surge(float(r[col["Q_i"]]), float(r[col["Q_f"]]), float(r[col["b"]]), gate,
                                y_i=(float(get(r, "y_i")) if get(r, "y_i") is not None else None),
                                S0=float(get(r, "S0", BED_SLOPE)), n=float(get(r, "n", MANNING_N)))
        except Exception as e:
            print(f"  {name}: NOT COMPUTED ({e})")
            res_rows.append(dict(name=name, error=str(e))); continue
        reach = float(get(r, "reach_km", REACH / 1000.0)) * 1000.0
        row = dict(name=name, **{k: v for k, v in res.items() if not isinstance(v, str) or k in ("kind", "direction", "gate", "regime")})
        if res["kind"] != "none":
            tl, tt = arrival_times(res, [reach])
            row.update(reach_km=reach / 1000.0, t_lead_h=tl[0] / 3600.0, t_trail_h=tt[0] / 3600.0)
        res_rows.append(row)
        print(f"  {name}: " + (surge_report(res).split(chr(10))[0] if res["kind"] != "none" else "no wave (Q_f = Q_i)"))
        if res["kind"] != "none":
            for line in surge_report(res).split("\n")[1:]: print("   ", line.strip())
        if res["kind"] != "none" and get(r, "t_h") is not None:
            t = float(get(r, "t_h")) * 3600.0
            raw = get(r, "distances_km")
            if raw is not None:
                d = [float(x) * 1000.0 for x in str(raw).replace(";", " ").replace(",", " ").split()]
            else:
                d = list(np.linspace(0.0, min(reach, 1.15 * abs(res["S_lead"]) * t), 11))
            p = surge_parameters(res, d, t); p.insert(0, "name", name); p["t_h"] = t / 3600.0
            dist_rows.append(p)
            print(f"    parameters {t / 3600:.3f} h after the operation:")
            print(p[["s_m", "zone", "y", "V", "c", "Fr", "S_w", "Q"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    pd.DataFrame(res_rows).to_csv(os.path.join(outdir, "provided_results.csv"), index=False)
    if dist_rows: pd.concat(dist_rows).to_csv(os.path.join(outdir, "provided_parameters_at_distances.csv"), index=False)
    bad = sum(1 for r in res_rows if "error" in r)
    print(f"\n{len(res_rows) - bad} of {len(res_rows)} operations computed. Outputs are in: {os.path.abspath(outdir)}")
    return bad == 0


def load_record(path):
    """A user's daily discharge record (m3/s): a date column and a discharge column."""
    df = pd.read_csv(path)
    qc = [c for c in df.columns if c.strip().lower() in ("q", "q_cms", "q_dam_cms", "discharge", "discharge_cms", "flow")]
    qc = qc[0] if qc else [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)][-1]
    return pd.DataFrame({"Q_dam_cms": pd.to_numeric(df[qc], errors="coerce").dropna()})


def run_all(outdir, verbose=False, record=None):
    """One run of the whole model: validation, the four cases, the parameters at different
    distances, the arrival times, the figures and a printed summary."""
    os.makedirs(outdir, exist_ok=True)
    print("=" * 78); print("THE POSITIVE AND NEGATIVE SURGE MODEL: one run" + (" with the provided discharge record" if record else " with the built-in Oyan dataset")); print("=" * 78)
    # 1. verification and validation
    v = run_validation(outdir)
    grp = v.assign(group=v.test.str.split().str[0]).groupby("group", sort=False).passed.agg(["sum", "count"])
    print("\n[1] Verification and validation:", int(v.passed.sum()), "of", len(v), "checks passed")
    print("    " + "  ".join(f"{g}:{int(r['sum'])}/{int(r['count'])}" for g, r in grp.iterrows()))
    if verbose: print(v.to_string(index=False))
    # 2. base flows (Earth Engine record if present, stored values otherwise)
    csv = os.path.join(outdir, "gee_oyan_daily_2020_2025.csv"); fdf = None
    if os.path.exists(csv):
        fdf = load_forcing(csv, os.path.join(outdir, "gee_basin_summary.json"))
        fdf.to_csv(os.path.join(outdir, "forcing_with_dam_discharge.csv"), index=False)
    if record: fdf = load_record(record)
    flows = configure_base_flows(fdf)
    print("\n[2] Base flows (m3/s):", {k: round(x, 1) for k, x in flows.items()},
          "(from the provided record)" if record else "(from the Earth Engine record)" if fdf is not None else "(built-in Oyan dataset: stored values derived from the 2020-2025 record)")
    # 3. the wave is decided by Q_i and Q_f: one call for any operation
    print("\n[3] Wave decided by the initial and the final discharge (2024 release, b = 50 m):")
    Qi = flows["op2024"]
    for gate, qf in (("upstream", 3 * Qi), ("upstream", 0.25 * Qi), ("downstream", 0.25 * Qi), ("downstream", 1.5 * Qi)):
        r = compute_surge(Qi, qf, 50.0, gate)
        print(f"    gate at the {gate:10s} Q_i = {Qi:.0f} -> Q_f = {qf:6.1f}: {r['kind']:8s} surge, travels {r['direction']:10s}"
              f" y_f = {r['y_f']:.2f} m, V_f = {r['V_f']:.2f} m/s, c_f = {r['c_f']:.2f} m/s")
    # 4. cases, widths, distances
    tabs = {"oyan_positive_release.csv": release_increase(), "oyan_positive_closure.csv": downstream_reduction(),
            "oyan_negative_release_cut.csv": release_reduction(), "oyan_negative_gate_opening.csv": downstream_opening(),
            "oyan_width_cases.csv": width_cases(), "oyan_ambient_state.csv": ambient_table(),
            "oyan_arrival_times.csv": arrival_table()}
    dist = negative_distance_tables()
    tabs["oyan_negative_distances.csv"] = pd.concat([d for _, d in dist.values()])
    for name, df in tabs.items(): df.to_csv(os.path.join(outdir, name), index=False)
    print("\n[4] Scenario tables written:", ", ".join(tabs))
    for key, (r, df) in dist.items():
        print(f"\n    Negative surge at different distances ({key}: Q_i {r['Q_i']:.0f} -> Q_f {r['Q_f']:.0f} m3/s, "
              f"{df.t_s.iloc[0] / 3600:.2f} h after the operation, distance from the gate)")
        print(df[["s_m", "zone", "y", "V", "c", "Fr", "S_w", "Q"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    # 5. figures
    try:
        make_figures(outdir); print("\n[5] Figures written to", outdir)
    except ImportError as e:
        print("\n[5] Figures skipped (matplotlib not installed):", e)
    print("\nALL CHECKS PASSED" if v.passed.all() else "\nSOME CHECKS FAILED")
    print("Outputs are in:", os.path.abspath(outdir))
    return bool(v.passed.all())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", choices=["validate", "scenarios", "figures", "all"], default="all")
    HOME = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--outdir", default=os.path.join(HOME, "results"))
    ap.add_argument("--verbose", action="store_true", help="print every validation check")
    ap.add_argument("--data", default=None, help="CSV of your own gate operations (see --template)")
    ap.add_argument("--record", default=None, help="CSV of your own daily discharge record (m3/s)")
    ap.add_argument("--template", action="store_true", help="write provided_data_template.csv")
    ap.add_argument("--gee", action="store_true"); ap.add_argument("--gee-project", default=None)
    ap.add_argument("--surge", action="store_true", help="compute one surge from --Qi, --Qf, --b and --gate")
    ap.add_argument("--Qi", type=float, help="initial discharge (m3/s)")
    ap.add_argument("--Qf", type=float, help="final discharge (m3/s)")
    ap.add_argument("--b", type=float, default=50.0, help="channel width (m)")
    ap.add_argument("--gate", choices=["upstream", "downstream"], default="upstream",
                    help="end of the channel at which the discharge changes")
    ap.add_argument("--yi", type=float, default=None, help="initial depth (m); default: Manning normal depth")
    ap.add_argument("--S0", type=float, default=BED_SLOPE); ap.add_argument("--n", type=float, default=MANNING_N)
    ap.add_argument("--distances", type=float, nargs="*", default=None, help="distances from the gate (m)")
    ap.add_argument("--time", type=float, default=None, help="time after the operation (s)")
    a = ap.parse_args(argv)
    if a.surge:
        r = compute_surge(a.Qi, a.Qf, a.b, a.gate, y_i=a.yi, S0=a.S0, n=a.n)
        print(surge_report(r, a.distances, a.time)); return 0
    os.makedirs(a.outdir, exist_ok=True)
    if a.template:
        p = os.path.join(a.outdir, "provided_data_template.csv"); open(p, "w").write(TEMPLATE); print("Template written:", p); return 0
    if a.data:
        return 0 if run_provided(a.data, a.outdir) else 1
    if a.gee:
        df, s_ = gee_extract(a.gee_project, a.outdir); print(json.dumps(s_, indent=2))
    if a.run == "all":
        return 0 if run_all(a.outdir, a.verbose, a.record) else 1
    if a.run == "validate":
        v = run_validation(a.outdir); print(v.to_string(index=False)); print("ALL PASSED:", bool(v.passed.all()))
        return 0 if v.passed.all() else 1
    csv = os.path.join(a.outdir, "gee_oyan_daily_2020_2025.csv"); fdf = None
    if os.path.exists(csv):
        fdf = load_forcing(csv, os.path.join(a.outdir, "gee_basin_summary.json"))
    configure_base_flows(fdf)
    if a.run == "scenarios":
        for name, df in (("oyan_positive_release.csv", release_increase()), ("oyan_positive_closure.csv", downstream_reduction()),
                         ("oyan_negative_release_cut.csv", release_reduction()), ("oyan_negative_gate_opening.csv", downstream_opening()),
                         ("oyan_width_cases.csv", width_cases()), ("oyan_ambient_state.csv", ambient_table()),
                         ("oyan_arrival_times.csv", arrival_table())):
            df.to_csv(os.path.join(a.outdir, name), index=False)
        pd.concat([d for _, d in negative_distance_tables().values()]).to_csv(os.path.join(a.outdir, "oyan_negative_distances.csv"), index=False)
    if a.run == "figures":
        make_figures(a.outdir)
    return 0


if __name__ == "__main__":
    code = main()
    if getattr(sys, "frozen", False) and len(sys.argv) == 1:      # double-clicked executable: keep the window open
        input("\nPress Enter to close this window...")
    raise SystemExit(code)
