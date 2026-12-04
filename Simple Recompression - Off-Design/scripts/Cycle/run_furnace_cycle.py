"""Cycle performance over one furnace cycle: the measured EAF off-gas profile (gas temperature and flow) with the idle logic.

Gas profile (default since 5 Dec 2026): Dal Magro (2017), Fig. 3.40, the 40-min reference cycle, read from the pixels of the original figure as 0.5 min window
means (profile_extracted_0p5min.csv, same folder as this script; 81 points; mean about 692 C and 1.36e5 Nm3/h, flow ratio mean 1.01). The flow in 1e5 Nm3/h
is converted with the design basis (1.34e5 Nm3/h = 48.389 kg/s, so the flow ratio is F / 1.34). The cycle is not exactly periodic (it starts at 336 C and ends at
407 C). The earlier profile digitised by eye (means 681 C and 1.42e5 Nm3/h, with errors in the flow dips) is SUPERSEDED and only available with --by-eye.
Model: QUASI-STEADY, i.e. at every time step the steady off-design cycle is solved for the gas of that moment (no heater thermal inertia yet:
the heater responds in 80-430 s, which is long against the gas fluctuations, so the results are the quasi-steady upper bound of the gas-following
ability). Normal operation = the strategy 'T7 held (gas bypass)' of the sweeps, wet bulb 20 C, fan and water at design, T1 uncontrolled.
Idle = turbine isolated, recompressor stopped, p2 14 MPa, main compressor speed and fan factor frozen at the calibration (see run_envelope_idle.py).
Only the controlled scenario is run (T7 held + idle logic; no 'fixed', no always-normal / always-idle / shutdown comparisons). At each step the normal
point is solved; the idle point is solved ONLY where it may be needed (normal point not viable, or generator load below the return threshold); elsewhere
normal operation is kept and idle is not evaluated. The state logic is then applied in time (it can be re-applied alone with --logic-only):
  N normal (A: no warning, B: a warning limit reached) -> I idle when the normal point is not viable: not converged, net after auxiliaries < 0,
  compressor flag, or generator load < MIN_LOAD (25 %: typical OEM minimum of steam turbines; no sCO2 value published; generator load = turbine minus
  recompressor power over its design value);  I -> N when the normal point is viable with generator load >= EXIT_LOAD (30 %) and the unit has
  been idle for at least MIN_IDLE (1 min);  C (no state: neither point holds, counted as shut down, power 0).
Energy = integral of net power after auxiliaries under the logic (in idle without a solved idle point: the calibrated constant idle draw).
Output: tables/furnace_cycle_timeseries.csv, furnace_cycle_summary.csv, furnace_cycle_shares.csv, furnace_cycle_margins.csv (compressor flow-coefficient margins,
turbine efficiency, gas bypass, heat accounting and cycle-average efficiency in normal operation), furnace_cycle_limits.csv (time at each warning limit),
furnace_cycle_sensitivity.csv (entry 20/25/30 %, return 30/35 %, dwell 0.5/1/2 min, re-applied without new solves), figures/furnace_cycle.png (12 panels; file names get the tag, default _px).
Also recorded: heater, LTR and HTR minimum temperature differences (pinch); the gas-side heat balance (gas heat above 25 C, heat to the CO2, heat left in the
stack, estimate of the heat not taken because of the gas bypass, cooler heat rejection, electric energy, closure check) and the idle main compressor flow
coefficient (margin in idle). --tag adds a suffix to all output files (for example --dt 1.0 --tag _dt1 for the time-step check, so that the main files are kept). --profile file.csv replaces the gas profile (columns t_min, gas_T_C, gas_flow_1e5Nm3h).
Run from the repository folder:
  python "Simple Recompression - Off-Design/scripts/Cycle/run_furnace_cycle.py" --workers 4
  optional: --dt 0.5   --min-load 0.25 --exit-load 0.30 --min-idle 1.0   --tag _dt1   --logic-only (re-apply the logic to the stored time series)"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import design_point as dp
import run_gas_T_limits as lim
import run_sweeps as rs
from run_envelope_idle import HARD_FLAGS, REF_GAS, T7_MAX, calibrate_idle, idle_point_frozen
from run_sweeps import BLUE, BYP, GREY, ORANGE, K

GREEN = "#3d9a5f"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.unicode_minus": False})
CSV_TS, CSV_SUM, PNG = dp.TABLES / "furnace_cycle_timeseries.csv", dp.TABLES / "furnace_cycle_summary.csv", dp.FIGURES / "furnace_cycle.png"
F_DESIGN = 1.34                      # 1e5 Nm3/h, design gas flow (48.389 kg/s)
T_CP_PEAK = 32.9                     # C, cp peak at 7.7 MPa (T1 margin reference)
T_REF_K = 298.15                     # K, reference temperature of the gas heat balance (heat available above 25 C)
TAG = ""                             # suffix of the output files (--tag)
PROFILE_LABEL = "digitised by eye"   # description of the gas profile in the figure (set in main)
DEFAULT_PROFILE = "profile_extracted_0p5min.csv"   # default gas profile (pixel extraction), looked for next to this script


def side(name):
    return CSV_SUM.with_name(f"furnace_cycle_{name}{TAG}.csv")

# Dal Magro (2017) Fig. 3.40, reference cycle: (time min, gas temperature C) and (time min, gas flow 1e5 Nm3/h), digitised by eye
EAF_REF_T = [
    (0, 350), (1, 320), (2, 285), (3, 255), (3.5, 250), (4.3, 305), (5.4, 417), (6.2, 487), (7, 640), (7.7, 770), (8.5, 720), (9.3, 775), (10, 740),
    (11, 720), (11.5, 760), (12, 800), (12.5, 900), (13, 950), (13.8, 860), (14.6, 955), (15.8, 820), (16.5, 880), (17.5, 860), (18.5, 760),
    (19.3, 710), (20, 800), (21, 870), (22, 900), (23, 930), (23.5, 900), (24, 920), (24.8, 880), (25.5, 800), (26.5, 720), (27, 705), (27.6, 780),
    (28.5, 880), (29, 890), (29.7, 880), (30.5, 810), (31.5, 740), (32.5, 700), (33.5, 650), (34.5, 600), (35.5, 570), (36.5, 520), (37.5, 480),
    (39, 430), (40, 400)]
EAF_REF_F = [
    (0, 0.9), (0.5, 1.5), (1, 2.5), (1.5, 2.8), (2, 2.6), (3, 2.3), (3.5, 2), (4, 1.7), (4.5, 1.5), (5, 1.35), (5.5, 1.3), (6, 1.25), (7, 0.9),
    (7.5, 0.6), (8, 1.2), (9, 1.4), (10, 1.5), (11, 1.3), (12, 1.4), (13, 1.6), (14, 1.7), (15, 1.4), (16, 1.5), (17, 1.8), (18, 1.4), (19, 1.2),
    (20, 1.5), (21, 1.5), (22, 1.4), (23, 1.5), (24, 1.5), (25, 1.4), (26, 1.5), (27, 1.4), (28, 1.6), (29, 1.6), (30, 1.4), (31, 1.4), (32, 1.3),
    (33, 1), (33.5, 0.6), (34, 1), (35, 1.3), (36, 1.15), (37, 1.1), (38, 1), (39, 1.05), (40, 1.1)]


def profile(dt, path=None):
    """Gas profile on the time grid. path: optional csv with the columns t_min, gas_T_C, gas_flow_1e5Nm3h (for example the profile extracted from the pixels of
    the figure, as 0.5 min window means); default: the profile digitised by eye (EAF_REF_T, EAF_REF_F)."""
    if path:
        tab = pd.read_csv(path)
        tc, Tc, Fc = (tab[c].to_numpy(dtype=float) for c in ("t_min", "gas_T_C", "gas_flow_1e5Nm3h"))
        t = np.arange(float(tc[0]), float(tc[-1]) + 1e-9, dt)
        return t, np.interp(t, tc, Tc), np.interp(t, tc, Fc) / F_DESIGN
    t = np.arange(0.0, EAF_REF_T[-1][0] + 1e-9, dt)
    return t, np.interp(t, *zip(*EAF_REF_T)), np.interp(t, *zip(*EAF_REF_F)) / F_DESIGN


def run_block(job):
    """A contiguous block of time steps: normal point and idle point at each. Returns the raw rows."""
    idx, t_arr, T_arr, f_arr, cal = job
    cyc, strategies = rs._setup()
    ctrl, guess, mem, rows = strategies[BYP], cyc.u0, {}, []
    gas = cyc.heater.gas
    for t, T, f in zip(t_arr, T_arr, f_arr):
        t0 = time.time()
        kw = dict(T_gas=T + K, m_gas=f * cyc.m_gas_des)
        s = None
        for g in (guess, cyc.u0):
            try:
                s = cyc.solve(guess=g, **kw, **ctrl)
            except Exception:
                s = None
                continue
            if s["converged"]:
                break
        ok = s is not None and s["converged"]
        r = {"t (min)": t, "gas T (C)": T, "gas flow ratio": f, "n converged": bool(ok)}
        try:                                                            # gas heat available above 25 C (independent of the solve)
            r["gas Q avail (MW)"] = kw["m_gas"] * (float(gas.h(T + K)) - float(gas.h(T_REF_K))) / 1e6
        except Exception:
            pass
        if ok:
            guess = s["u"][:7]
            warn = []
            try:
                warn = [m_ for m_ in lim.violated(lim.record(T, s)) if not m_.startswith("generator load")]
            except Exception:
                pass
            r.update({"n net (MW)": s["W_net_after_aux"] / 1e6, "n gen (MW)": (s["W_t"] - s["W_rc"]) / 1e6, "n gen load": (s["W_t"] - s["W_rc"]) / cal["gen_des"],
                      "n W_t (MW)": s["W_t"] / 1e6, "n W_MC (MW)": s["W_mc"] / 1e6, "n W_RC (MW)": s["W_rc"] / 1e6, "n aux (kW)": s["W_aux"] / 1e3,
                      "n T7 (C)": s["T7"] - K, "n T1 (C)": s["T1"] - K, "n stack (C)": s["T_stack"] - K, "n gas bypass": s["bypass"], "n m (kg/s)": s["m"],
                      "n Q heater (MW)": s["Q_heater"] / 1e6, "n hard flag": any(s["flags"].get(k) for k in HARD_FLAGS), "n warnings": "; ".join(warn)})
            try:                                                        # machine margins: flow coefficients relative to the design point, turbine efficiency
                r["n MC phi*/des"] = s["mcp"]["phi_star"] / cal["mc_phi_des"]
                r["n RC phi*/des"] = (min(a_["phi_star"] for a_ in s["rcp"]["stage"]) / cal["rc_phi_des"]) if s["x"] > 1e-6 else np.nan
                r["n turbine eta"] = float(s["tb"]["eta"])
            except Exception:
                pass
            try:                                                        # gas-side heat balance of the normal point
                mg_, hh = kw["m_gas"], (lambda x: float(gas.h(x)))
                r["n Q stack (MW)"] = mg_ * (hh(s["T_stack"]) - hh(T_REF_K)) / 1e6
                r["n Q bypass not taken (MW)"] = s["bypass"] * mg_ * (hh(T + K) - hh(s["hr"]["T_gas_out"])) / 1e6   # estimate: the bypassed gas cooled like the heater gas
                r["n Q cooler (MW)"] = s["cool"]["Q"] / 1e6
            except Exception:
                pass
            try:                                                        # minimum temperature differences (pinch) of the heater and the recuperators
                r["n heater min dT (K)"] = float(s["hr"]["min_dT"])
                r["n LTR min dT (K)"] = float(s["ltr"]["min_dT"])
                r["n HTR min dT (K)"] = float(s["htr"]["min_dT"])
            except Exception:
                pass
        kwi = dict(kw, T_wb=cyc.T_wb_des, cool_mode="fan", hold_T7=T7_MAX + K)
        # the idle point is solved only where it may be needed: normal point not viable (not converged, net < 0, hard flag) or generator load below the
        # return threshold (so the entry/return logic and the dwell time can use it); everywhere else normal operation is simply kept
        need_idle = (not ok) or r["n net (MW)"] < 0.0 or r["n hard flag"] or r["n gen load"] < cal["exit_load"]
        si = None
        if need_idle:
            try:
                si = idle_point_frozen(cyc, kwi, cal, mem)
            except Exception:
                si = None
        oki = si is not None and si["converged"]
        flags = [k for k, v in si["flags"].items() if v and k in HARD_FLAGS] if oki else []
        r["i solved"] = bool(need_idle)
        r["i ok"] = bool(oki and not flags)
        if oki:
            try:                                                        # idle margin: main compressor flow coefficient relative to design
                r["i MC phi*/des"] = si["mcp"]["phi_star"] / cal["mc_phi_des"]
            except Exception:
                pass
            r.update({"i net (MW)": si["W_net_after_aux"] / 1e6, "i W_MC (MW)": si["W_mc"] / 1e6, "i aux (kW)": si["W_aux"] / 1e3, "i T7 (C)": si["T7"] - K,
                      "i T1 (C)": si["T1"] - K, "i stack (C)": si["T_stack"] - K, "i Q heater (MW)": si["Q_heater"] / 1e6, "i gas bypass": si["bypass"],
                      "i m (kg/s)": si["m"], "i flags": ",".join(flags)})
        rows.append(r)
        print(f"  t {t:5.1f} min  gas {T:5.0f} C x{f:4.2f} | normal: " + (f"net {r['n net (MW)']:5.2f} MW, gen {r['n gen load'] * 100:5.1f} %" if ok else "not converged")
              + " | idle: " + (f"{r['i net (MW)']:5.2f} MW" + (" " + ",".join(flags) if flags else "") if oki else ("not needed" if not need_idle else "not converged"))
              + f" | {time.time() - t0:3.0f} s", flush=True)
    return rows


def apply_logic(df, min_load, exit_load, min_idle, idle_w=-0.413):
    """State in time (N / I / C), net power under the logic. Where the idle point was not solved (normal operation kept), idle is assumed available, and
    if the state is idle there (dwell time) its net power is the calibrated constant idle_w (MW)."""
    df = df.copy()
    for c in ("i net (MW)", "i T7 (C)", "i T1 (C)", "i stack (C)"):
        if c not in df:
            df[c] = np.nan
    if "i solved" not in df:
        df["i solved"] = True
    states, t_enter, state = [], 0.0, None
    for _, r in df.iterrows():
        conv = bool(r["n converged"])
        base = conv and r["n net (MW)"] >= 0.0 and not bool(r["n hard flag"])
        ok_entry = base and r["n gen load"] >= min_load
        ok_exit = base and r["n gen load"] >= exit_load
        idle_ok = bool(r["i ok"]) or not bool(r["i solved"])
        t = r["t (min)"]
        if state is None:
            state = "N" if ok_entry else ("I" if idle_ok else "C")
            t_enter = t
        elif state == "N":
            if not ok_entry:
                state, t_enter = ("I" if idle_ok else "C"), t
        elif state == "I":
            if ok_exit and t - t_enter >= min_idle - 1e-9:
                state, t_enter = "N", t
            elif not idle_ok:
                state, t_enter = "C", t
        else:                                                           # C: no state holds
            if ok_exit and t - t_enter >= min_idle - 1e-9:
                state, t_enter = "N", t
            elif idle_ok:
                state, t_enter = "I", t
        states.append(state)
    d = df.copy()
    d["state"] = states
    warn = d["n warnings"].fillna("").astype(str) if "n warnings" in d else ""
    d["label"] = [("B" if w else "A") if s == "N" else s for s, w in zip(d["state"], warn)]
    d["net logic (MW)"] = [r["n net (MW)"] if r["state"] == "N" else ((r["i net (MW)"] if pd.notna(r["i net (MW)"]) else idle_w) if r["state"] == "I" else 0.0)
                           for _, r in d.iterrows()]
    return d


def summary(d, cal, dt, min_load, exit_load, min_idle):
    tm = d["t (min)"].to_numpy()
    dur = (tm[-1] - tm[0]) / 60.0                                       # h, first to last time point (trapezoidal integration)
    rows = []
    for name, p in (("controlled (T7 held + idle logic)", d["net logic (MW)"]),):
        pv = np.asarray(p, dtype=float)
        e = float(np.sum((pv[1:] + pv[:-1]) * np.diff(tm)) / 2.0 / 60.0)
        rows.append({"strategy": name, "energy (MWh)": e, "mean power (MW)": e / dur, "min power (MW)": float(pv.min())})
    s = pd.DataFrame(rows)
    share = {k: 100.0 * (d["label"] == k).mean() for k in ("A", "B", "I", "C")}
    entries = int(((d["state"] == "I") & (d["state"].shift(1) == "N")).sum())
    extra = {"cycle duration (min)": float(tm[-1] - tm[0]), "time share A (%)": share["A"], "time share B (%)": share["B"], "time share I (%)": share["I"], "time share C (%)": share["C"],
             "idle entries": entries, "min generator load, always normal (%)": 100.0 * d["n gen load"].min(),
             "time below min load, always normal (%)": 100.0 * float((d["n gen load"] < min_load).mean()),
             "design net power (MW)": 7.276, "min load": min_load, "exit load": exit_load, "min idle (min)": min_idle}
    return s, extra


def col(d, name):
    """Column of the table, or NaN if an older table does not have it."""
    return d[name] if name in d else pd.Series(np.nan, index=d.index)


def machine_margins(d, dt):
    """Machine margins, heat accounting and time at the limits, over the steps where normal operation is in force (state N). Returns (scalars, limits table)."""
    N = d[d["state"] == "N"]
    n, ntot = len(N), len(d)
    out = {"steps in normal operation": n, "steps in total": ntot}
    if n:
        for tag, c in (("main compressor", "n MC phi*/des"), ("recompressor", "n RC phi*/des")):
            v = col(N, c)
            out[f"{tag} phi*/design, minimum"] = float(v.min())
            out[f"{tag} phi*/design below 0.83 (surge + 10 % margin), % of normal operation"] = 100.0 * float((v < 0.83).mean())
            out[f"{tag} phi*/design below 0.76 (surge), % of normal operation"] = 100.0 * float((v < 0.76).mean())
        out["turbine efficiency, minimum"] = float(col(N, "n turbine eta").min())
        out["turbine efficiency, time-weighted mean"] = float(col(N, "n turbine eta").mean())
        out["gas bypass share, maximum"] = float(col(N, "n gas bypass").max())
        out["gas bypass open (> 0.1 %), % of normal operation"] = 100.0 * float((col(N, "n gas bypass") > 1e-3).mean())
        h = col(N, "n heater min dT (K)")
        if h.notna().any():
            out["heater minimum dT (K), lowest"] = float(h.min())
            out["heater minimum dT: time of the lowest value (min)"] = float(N.loc[h.idxmin(), "t (min)"])
            for lim_k in (10.0, 5.0, 3.0):
                out[f"heater minimum dT below {lim_k:g} K, % of normal operation"] = 100.0 * float((h < lim_k).mean())
            out["LTR minimum dT (K), lowest"] = float(col(N, "n LTR min dT (K)").min())
            out["HTR minimum dT (K), lowest"] = float(col(N, "n HTR min dT (K)").min())
        if "gas Q avail (MW)" in d and "n Q stack (MW)" in d:                        # the heat balance needs the columns of the new run
            qa, qh = float(col(N, "gas Q avail (MW)").sum()), float(col(N, "n Q heater (MW)").sum())
            qs, qb, qc = float(col(N, "n Q stack (MW)").sum()), float(col(N, "n Q bypass not taken (MW)").sum()), float(col(N, "n Q cooler (MW)").sum())
            gross = float((col(N, "n W_t (MW)") - col(N, "n W_MC (MW)") - col(N, "n W_RC (MW)")).sum())
            f_ = dt / 60.0
            out["HEAT BALANCE (MWh, rectangle sums; heat above 25 C)"] = ""
            out["gas heat available, whole cycle (MWh)"] = float(col(d, "gas Q avail (MW)").sum()) * f_
            out["gas heat available, steps in idle (MWh)"] = float(col(d[d["state"] != "N"], "gas Q avail (MW)").sum()) * f_
            out["gas heat available, steps in normal operation (MWh)"] = qa * f_
            out["  of which taken by the CO2 (MWh)"] = qh * f_
            out["  of which left in the stack gas (MWh)"] = qs * f_
            out["  closure gas heat - CO2 - stack (MWh, should be about 0)"] = (qa - qh - qs) * f_
            out["  estimate of heat not taken because of the gas bypass (MWh)"] = qb * f_
            out["heat rejected at the cooler (MWh)"] = qc * f_
            out["turbine minus compressor work (MWh)"] = gross * f_
            out["  closure CO2 heat - cooler - work (MWh, should be about 0)"] = (qh - qc - gross) * f_
            out["share of the gas heat taken by the CO2 in normal operation (%)"] = 100.0 * qh / qa if qa > 0 else float("nan")
            out["share of the gas heat turned into net electric energy in normal operation (%)"] = 100.0 * float(col(N, "n net (MW)").sum()) / qa if qa > 0 else float("nan")
        out["T7, maximum (C)"] = float(col(N, "n T7 (C)").max())
        out["T1, minimum (C)"] = float(col(N, "n T1 (C)").min())
        out["T1, maximum (C)"] = float(col(N, "n T1 (C)").max())
        out["generator load in normal operation, minimum (%)"] = 100.0 * float(col(N, "n gen load").min())
        q, e = float(col(N, "n Q heater (MW)").sum()), float(col(N, "n net (MW)").sum())
        out["heat taken by the CO2 in normal operation (MWh)"] = q * dt / 60.0
        out["net electric energy in normal operation (MWh, rectangle sum)"] = e * dt / 60.0
        out["cycle-average efficiency in normal operation (net after aux / heat to CO2, %)"] = 100.0 * e / q if q > 0 else float("nan")
    I = d[(d["state"] == "I") & col(d, "i MC phi*/des").notna()]
    out["IDLE: steps with a solved idle point"] = len(I)
    if len(I):
        v = I["i MC phi*/des"]
        out["idle main compressor phi*/design, minimum"] = float(v.min())
        out["idle main compressor phi*/design, maximum"] = float(v.max())
        out["idle main compressor phi*/design below 0.83 (surge + 10 % margin), % of solved idle steps"] = 100.0 * float((v < 0.83).mean())
        out["idle main compressor phi*/design below 0.76 (surge), % of solved idle steps"] = 100.0 * float((v < 0.76).mean())
    out["idle share of the cycle (%)"] = 100.0 * float((d["state"] == "I").mean())
    cnt = {}
    for w in N["n warnings"].fillna("").astype(str) if "n warnings" in N else []:
        for k in [x.strip() for x in w.split(";") if x.strip()]:
            cnt[k] = cnt.get(k, 0) + 1
    lim = pd.DataFrame([{"warning in the normal point": k, "share of the whole cycle (%)": 100.0 * v / ntot, "share of normal operation (%)": 100.0 * v / max(n, 1)}
                        for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])])
    return out, lim


def sensitivity(d, idle_w, entries=(0.20, 0.25, 0.30), returns=(0.30, 0.35), dwells=(0.5, 1.0, 2.0)):
    """Re-apply the state logic with other thresholds (no new solves). Where the idle point was not solved, idle is assumed available at the constant draw."""
    rows = []
    for ml in entries:
        for xl in returns:
            if xl < ml:
                continue
            for mi in dwells:
                x = apply_logic(d, ml, xl, mi, idle_w)
                tm, pv = x["t (min)"].to_numpy(), x["net logic (MW)"].to_numpy(dtype=float)
                rows.append({"entry load (%)": 100 * ml, "return load (%)": 100 * xl, "min idle (min)": mi,
                             "energy (MWh)": float(np.sum((pv[1:] + pv[:-1]) * np.diff(tm)) / 2.0 / 60.0),
                             "idle entries": int(((x["state"] == "I") & (x["state"].shift(1) == "N")).sum()),
                             "time in idle (%)": 100.0 * float((x["state"] == "I").mean()), "time in state C (%)": 100.0 * float((x["state"] == "C").mean())})
    return pd.DataFrame(rows)


def figure(d, dt, min_load, exit_load):
    t = d["t (min)"].to_numpy()
    fig, ax = plt.subplots(4, 3, figsize=(19, 17.8))

    def shade(a):
        lab = d["state"].to_numpy()
        i = 0
        while i < len(t):
            if lab[i] in ("I", "C"):
                j = i
                while j + 1 < len(t) and lab[j + 1] == lab[i]:
                    j += 1
                a.axvspan(t[i] - dt / 2, t[j] + dt / 2, color=GREEN if lab[i] == "I" else GREY, alpha=0.18, lw=0)
                i = j + 1
            else:
                i += 1

    def deco(a, title, ylab):
        shade(a)
        a.set_title(title, fontsize=10.5)
        a.set_xlabel("Time in the furnace cycle (min)")
        a.set_ylabel(ylab)
        a.set_xlim(t[0], t[-1])
        a.grid(alpha=0.3)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    a = ax[0, 0]
    a.plot(t, d["gas T (C)"], color=ORANGE, lw=1.8, label="gas temperature (left)")
    a2 = a.twinx()
    a2.plot(t, d["gas flow ratio"], color=BLUE, lw=1.5, label="gas flow / design (right)")
    a2.set_ylabel("Gas flow / design")
    a2.spines["top"].set_visible(False)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8)
    deco(a, f"Gas profile (Dal Magro 2017, {PROFILE_LABEL}); green = idle", "Gas temperature (°C)")
    a = ax[0, 1]
    a.plot(t, d["n net (MW)"], color=GREY, lw=1.2, ls=":", label="normal operation (if it were run)")
    a.plot(t, d["net logic (MW)"], color=BLUE, lw=2.0, label="controlled (idle logic)")
    a.axhline(0.0, color=GREY, lw=0.8)
    a.legend(frameon=False, fontsize=8)
    deco(a, "Net power after auxiliaries", "MW")
    a = ax[0, 2]
    a.plot(t, d["n gen load"] * 100, color=BLUE, lw=1.8)
    a.axhline(min_load * 100, color="#cc3333", lw=1.0, ls="--")
    a.axhline(exit_load * 100, color=ORANGE, lw=1.0, ls="--")
    a.text(t[len(t) // 2], min_load * 100 - 1.5, f"entry {min_load * 100:g} %", va="top", ha="center", fontsize=8, color="#cc3333")
    a.text(t[len(t) // 2], exit_load * 100 + 1.5, f"return {exit_load * 100:g} %", va="bottom", ha="center", fontsize=8, color=ORANGE)
    deco(a, "Generator load of the normal point (turbine minus recompressor power)", "% of design")
    a = ax[1, 0]
    a.plot(t, np.where(d["state"] == "I", d["i T7 (C)"], d["n T7 (C)"]), color=ORANGE, lw=1.8, label="heater outlet T7")
    a.plot(t, np.where(d["state"] == "I", d["i stack (C)"], d["n stack (C)"]), color=GREY, lw=1.5, label="stack temperature")
    a.axhline(550.0, color=ORANGE, lw=0.8, ls=":")
    a.legend(frameon=False, fontsize=8)
    deco(a, "Heater outlet and stack temperature (state in force)", "°C")
    a = ax[1, 1]
    a.plot(t, np.where(d["state"] == "I", d["i T1 (C)"], d["n T1 (C)"]), color=BLUE, lw=1.8)
    a.axhline(T_CP_PEAK, color="#cc3333", lw=1.0, ls="--")
    a.text(t[len(t) // 2], T_CP_PEAK, "cp peak at 7.7 MPa", va="bottom", ha="center", fontsize=8, color="#cc3333")
    deco(a, "Compressor inlet temperature T1 (state in force)", "°C")
    a = ax[1, 2]
    for name, p, c, ls in (("controlled (idle logic)", d["net logic (MW)"], BLUE, "-"),):
        pv = np.asarray(p, dtype=float)
        a.plot(t, np.concatenate([[0.0], np.cumsum((pv[1:] + pv[:-1]) / 2.0 * np.diff(t) / 60.0)]), color=c, ls=ls, lw=1.8, label=name)
    a.axhline(0.0, color=GREY, lw=0.8)
    a.legend(frameon=False, fontsize=8)
    deco(a, "Cumulative electric energy over the cycle", "MWh")
    op = (d["state"] == "N").to_numpy()                                 # machine and bypass values are shown only where normal operation is in force
    a = ax[2, 0]
    a.plot(t, np.where(op, col(d, "n MC phi*/des"), np.nan), color=BLUE, lw=1.8, label="main compressor")
    a.plot(t, np.where(op, col(d, "n RC phi*/des"), np.nan), color=ORANGE, lw=1.8, label="recompressor")
    a.plot(t, np.where(d["state"] == "I", col(d, "i MC phi*/des"), np.nan), color=GREEN, lw=1.8, ls="--", label="main compressor in idle")
    a.axhline(0.83, color="#cc3333", lw=1.0, ls="--")
    a.axhline(0.76, color="#cc3333", lw=1.0, ls=":")
    a.text(t[len(t) // 2], 0.83, "surge + 10 % margin", va="bottom", ha="center", fontsize=8, color="#cc3333")
    a.text(t[len(t) // 2], 0.76, "surge", va="top", ha="center", fontsize=8, color="#cc3333")
    a.legend(frameon=False, fontsize=8, loc="upper center")
    deco(a, "Compressor flow coefficient φ*/design (normal operation and idle)", "φ*/design")
    a = ax[2, 1]
    a.plot(t, np.where(op, col(d, "n turbine eta"), np.nan), color=BLUE, lw=1.8)
    a.axhline(0.80, color="#cc3333", lw=1.0, ls="--")
    a.text(t[len(t) // 2], 0.80, "warning limit 0.80", va="bottom", ha="center", fontsize=8, color="#cc3333")
    deco(a, "Turbine isentropic efficiency (normal operation)", "-")
    a = ax[2, 2]
    a.plot(t, np.where(op, col(d, "n gas bypass") * 100, np.nan), color=ORANGE, lw=1.8)
    deco(a, "Share of the gas bypassing the heater (normal operation)", "% of gas flow")
    a = ax[3, 0]
    a.plot(t, np.where(op, col(d, "n heater min dT (K)"), np.nan), color=ORANGE, lw=1.8)
    a.axhline(10.0, color="#cc3333", lw=1.0, ls="--")
    a.axhline(5.0, color="#cc3333", lw=1.0, ls=":")
    a.text(t[len(t) // 2], 10.0, "warning limit 10 K", va="bottom", ha="center", fontsize=8, color="#cc3333")
    a.text(t[len(t) // 2], 5.0, "5 K", va="bottom", ha="center", fontsize=8, color="#cc3333")
    deco(a, "Heater minimum temperature difference, pinch (normal operation)", "K")
    a = ax[3, 1]
    a.plot(t, np.where(op, col(d, "n LTR min dT (K)"), np.nan), color=BLUE, lw=1.8, label="LTR")
    a.plot(t, np.where(op, col(d, "n HTR min dT (K)"), np.nan), color=ORANGE, lw=1.8, label="HTR")
    a.axhline(3.0, color="#cc3333", lw=1.0, ls="--")
    a.legend(frameon=False, fontsize=8, loc="upper center")
    deco(a, "Recuperator minimum temperature difference (normal operation)", "K")
    a = ax[3, 2]
    mg_, _ = machine_margins(d, dt)
    items = [("Gas heat above 25 °C, whole cycle", mg_.get("gas heat available, whole cycle (MWh)")),
             ("Gas heat, normal operation", mg_.get("gas heat available, steps in normal operation (MWh)")),
             ("Taken by the CO₂", mg_.get("  of which taken by the CO2 (MWh)")),
             ("Left in the stack gas", mg_.get("  of which left in the stack gas (MWh)")),
             ("Not taken because of the bypass (estimate)", mg_.get("  estimate of heat not taken because of the gas bypass (MWh)")),
             ("Rejected at the cooler", mg_.get("heat rejected at the cooler (MWh)")),
             ("Net electric energy, normal operation", mg_.get("net electric energy in normal operation (MWh, rectangle sum)"))]
    items = [(k, v) for k, v in items if v is not None and np.isfinite(v)]
    if items:
        yy = np.arange(len(items))[::-1]
        a.barh(yy, [v for _, v in items], color=BLUE, height=0.6)
        for y_, (k, v) in zip(yy, items):
            a.text(v, y_, f" {v:.2f}", va="center", fontsize=8)
        a.set_yticks(yy)
        a.set_yticklabels([k for k, _ in items], fontsize=8)
        a.set_xlabel("MWh over the cycle")
        a.set_title("Heat balance (gas side)", fontsize=10.5)
        a.grid(alpha=0.3, axis="x")
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    else:
        a.set_axis_off()
    fig.suptitle("Cycle performance over the measured EAF furnace cycle with the idle logic (quasi-steady; wet bulb 20 °C; green = idle)", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(PNG, dpi=190)
    plt.close(fig)


def report(d, cal, dt, a):
    s, extra = summary(d, cal, dt, a.min_load, a.exit_load, a.min_idle)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("\nState in time (every 2 min): t, gas T, flow ratio, generator load of the normal point, state, net power under the logic")
    for _, r in d.iloc[:: max(1, int(round(2.0 / dt)))].iterrows():
        print(f"  {r['t (min)']:5.1f}  {r['gas T (C)']:5.0f} C  x{r['gas flow ratio']:4.2f}  gen {r['n gen load'] * 100:6.1f} %  {r['label']}  {r['net logic (MW)']:6.2f} MW")
    print("\nEnergy over the cycle:")
    print(s.round(3).to_string(index=False))
    print("\n" + "; ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in extra.items()))
    s.round(4).to_csv(CSV_SUM, index=False, encoding="utf-8-sig")
    pd.DataFrame([extra]).round(4).to_csv(side("shares"), index=False, encoding="utf-8-sig")
    d.round(5).to_csv(CSV_TS, index=False, encoding="utf-8-sig")
    mg, lim_t = machine_margins(d, dt)
    print("\nMachine margins, heat accounting and bypass (normal operation):")
    for k, v in mg.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    if "n heater min dT (K)" in d:
        hl = d[(d["state"] == "N") & (d["n heater min dT (K)"] < 10.0)]
        print(f"\nHeater pinch below 10 K: {len(hl)} steps (lowest {hl['n heater min dT (K)'].min():.2f} K); every 4th step: t, gas T, flow, bypass share, pinch")
        for _, r in hl.iloc[::4].iterrows():
            print(f"  {r['t (min)']:5.1f} min  {r['gas T (C)']:5.0f} C  x{r['gas flow ratio']:4.2f}  bypass {r['n gas bypass'] * 100:5.1f} %  pinch {r['n heater min dT (K)']:5.2f} K")
    print("\nTime at each warning limit (normal point in force):")
    print(lim_t.round(1).to_string(index=False) if len(lim_t) else "  none")
    sens = sensitivity(d, cal["W"])
    print("\nThreshold sensitivity (the state logic re-applied, no new solves):")
    print(sens.round(3).to_string(index=False))
    pd.DataFrame([mg]).round(4).to_csv(side("margins"), index=False, encoding="utf-8-sig")
    lim_t.round(3).to_csv(side("limits"), index=False, encoding="utf-8-sig")
    sens.round(4).to_csv(side("sensitivity"), index=False, encoding="utf-8-sig")
    figure(d, dt, a.min_load, a.exit_load)
    print(f"\nwrote {CSV_TS}\nwrote {CSV_SUM}\nwrote {side('shares')}\nwrote {side('margins')}\n"
          f"wrote {side('limits')}\nwrote {side('sensitivity')}\nwrote {PNG}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dt", type=float, default=0.5, help="time step (min)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-load", type=float, default=0.25)
    ap.add_argument("--exit-load", type=float, default=0.30)
    ap.add_argument("--min-idle", type=float, default=1.0, help="minimum time in idle before returning to normal (min)")
    ap.add_argument("--profile", default=DEFAULT_PROFILE, help=f"csv with t_min, gas_T_C, gas_flow_1e5Nm3h (default {DEFAULT_PROFILE}, pixel-extracted profile)")
    ap.add_argument("--by-eye", action="store_true", help="use the superseded profile digitised by eye instead (tag default _byeye)")
    ap.add_argument("--tag", default=None, help="suffix for all output files, e.g. _dt1 (default: _px for the default profile, _byeye for --by-eye, none for another --profile)")
    ap.add_argument("--logic-only", action="store_true", help="re-apply the state logic to the stored time series")
    a = ap.parse_args()
    for st_ in (sys.stdout, sys.stderr):                                # the Windows console code page cannot print the delta of the warning texts
        try:
            st_.reconfigure(errors="replace")
        except Exception:
            pass
    global TAG, CSV_TS, CSV_SUM, PNG, PROFILE_LABEL
    if a.by_eye:
        a.profile = ""
    elif a.profile and not Path(a.profile).exists() and (HERE / a.profile).exists():
        a.profile = str(HERE / a.profile)              # default profile sits next to the script
    if a.tag is None:
        a.tag = "_byeye" if a.by_eye else ("_px" if Path(a.profile).name == DEFAULT_PROFILE else "")
    TAG = a.tag
    if a.profile:
        PROFILE_LABEL = f"from the figure pixels, {Path(a.profile).name}"
    CSV_TS, CSV_SUM, PNG = (dp.TABLES / f"furnace_cycle_timeseries{TAG}.csv", dp.TABLES / f"furnace_cycle_summary{TAG}.csv", dp.FIGURES / f"furnace_cycle{TAG}.png")
    t0 = time.time()
    if a.logic_only:
        raw = pd.read_csv(CSV_TS)
        dt = float(raw["t (min)"].diff().dropna().median())
        d = apply_logic(raw, a.min_load, a.exit_load, a.min_idle)
        report(d, {"W": -0.413}, dt, a)
        return
    # (the full run below passes the idle calibration constant to the logic)
    res, hs, x0 = dp.load_design()
    cyc0 = rs.OffDesignCycle(dp, res, hs, x0)
    cal = calibrate_idle(cyc0)
    s0 = rs.OffDesignCycle(dp, res, hs, x0).solve()
    cal["gen_des"] = s0["W_t"] - s0["W_rc"]
    cal["mc_phi_des"] = s0["mcp"]["phi_star"]
    cal["rc_phi_des"] = min(a_["phi_star"] for a_ in s0["rcp"]["stage"])
    cal["exit_load"] = max(a.exit_load, 0.35)                           # idle is also solved up to 35 % load so that the threshold sensitivity (return up to 35 %) has its idle points
    print(f"idle settings calibrated at gas {REF_GAS[0]:g} C, flow {REF_GAS[1]:g}: N_mc {cal['N']:.3f}, fan factor {cal['rc']:.3f}, net {cal['W']:+.2f} MW; "
          f"generator reference {cal['gen_des'] / 1e6:.2f} MW  [{time.time() - t0:.0f} s]", flush=True)
    t, T, f = profile(a.dt, a.profile or None)
    print(f"profile source: {a.profile or 'digitised by eye (EAF_REF_T, EAF_REF_F)'}")
    print(f"profile: {len(t)} steps of {a.dt} min; mean gas {T.mean():.0f} C, mean flow ratio {f.mean():.2f}, max flow ratio {f.max():.2f}", flush=True)
    blocks = np.array_split(np.arange(len(t)), min(a.workers, len(t)))
    jobs = [(k, t[b], T[b], f[b], cal) for k, b in enumerate(blocks)]
    rows = []
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        for r in ex.map(run_block, jobs):
            rows += r
    raw = pd.DataFrame(rows).sort_values("t (min)").reset_index(drop=True)
    raw.round(5).to_csv(CSV_TS, index=False, encoding="utf-8-sig")
    d = apply_logic(raw, a.min_load, a.exit_load, a.min_idle, idle_w=cal["W"])
    report(d, cal, a.dt, a)
    print(f"\nTotal time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
