"""Curves of the steady design against each parameter, at the mean gas, no cost:
left axis net electrical power (MW), right axis net electrical efficiency (energy, on the
heat to the cycle) and system exergy efficiency (net power / gas exergy), both in %.

Each parameter is swept over its low-to-high range in equal steps with the others held at the
design values (heat exchangers re-designed at every point). By default y and T_b are
re-optimised for maximum net power at every point (constraints: HTR and LTR minimum
temperature difference >= 10 K, T8 <= 550 C); open markers are points that still violate a
constraint. --fixed keeps y and T_b at the design values (much faster).

By default only the five parameters with the largest effect on the objectives are swept and
all five are shown in one figure (3 x 2 panels): gas inlet temperature, turbine inlet
temperature T7, pressure ratio, heater minimum temperature difference and design
wet-bulb temperature (flat below about 23 C because T1 sits at its 32 C floor).
--all sweeps every parameter and writes one figure per group. The gas flow is left out of the
default five because it only scales the power (the efficiencies do not change).

Run: python scripts/run_sensitivity_curves.py [--points 9] [--fixed] [--all]
Results in steady_opt/Results/: sensitivity_curves.csv and sensitivity_curves_top5.png
(or sensitivity_curves_<group>.png with --all)"""
import copy
import inspect
import json
import os
import sys
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

os.chdir(Path(__file__).resolve().parents[1])          # repo root, whatever the start folder

from sco2.cooling_splitflow import COOLING
from sco2.cycle_adv import splitflow_adv
from sco2.heat_source_adv import EAF
from sco2.parasitics_splitflow import PARASITIC
from sco2.plant_splitflow import evaluate_plant

K = 273.15
DT_REC_MIN, T8_MAX = 10.0, 550.0
REOPT = "--fixed" not in sys.argv
NPTS = int(sys.argv[sys.argv.index("--points") + 1]) if "--points" in sys.argv else 9
ALL = "--all" in sys.argv
OUT = Path("steady_opt") / "Results"
OUT.mkdir(parents=True, exist_ok=True)

with open("data/results/splitflow_optimum_ref.json") as f:
    opt = json.load(f)
Y0 = opt["y"]
TB0 = (opt["T_b"] - K) if opt["T_b"] > 500 else opt["T_b"]            # C
D0 = {k: v.default for k, v in inspect.signature(splitflow_adv).parameters.items()}
DP_KEYS = [k for k in D0 if k.startswith("dp_")]
PMAX = opt["pr"] * D0["p1"]                                          # Pa, maximum cycle pressure
WT = COOLING["wet_tower"]

# ---- parameter table: name, group, unit, low, base, high, setter(value, ctx) --------------
PARAMS = []


def add(name, group, unit, low, base, high, fn):
    PARAMS.append(dict(name=name, group=group, unit=unit, low=low, base=base, high=high, fn=fn))


def kwarg(key, scale=1.0):
    return lambda v, c: c["kw"].__setitem__(key, v * scale)


def dct(d, key, off=0.0):
    return lambda v, c: d.__setitem__(key, v + off)


def set_dp(v, c):
    for k in DP_KEYS:
        c["kw"][k] = D0[k] * v


def set_p1(v, c):                       # p1 in MPa, the maximum pressure stays at the cap
    c["kw"]["p1"] = v * 1e6
    c["p1"] = v * 1e6


def set_pr(v, c):                       # pressure ratio at the design p1 (maximum pressure = pr x p1)
    c["pmax"] = v * c["p1"]


add("Main compressor isentropic efficiency", "Cycle", "-", 0.80, D0["eta_mc"], 0.88, kwarg("eta_mc"))
add("Turbine isentropic efficiency", "Cycle", "-", 0.86, D0["eta_t"], 0.93, kwarg("eta_t"))
add("HTR effectiveness", "Cycle", "-", 0.86, D0["eps_htr"], 0.96, kwarg("eps_htr"))
add("LTR effectiveness", "Cycle", "-", 0.86, D0["eps_ltr"], 0.96, kwarg("eps_ltr"))
add("Pressure drops, scale on all six", "Cycle", "x", 0.5, 1.0, 2.0, set_dp)
add("Compressor inlet pressure p1 (maximum pressure fixed)", "Cycle", "MPa", 7.4, D0["p1"] / 1e6, 9.0, set_p1)
PR_LO, PR_HI = 20e6 / D0["p1"], 30e6 / D0["p1"]          # maximum pressure 20 to 30 MPa
add("Pressure ratio (p1 fixed; maximum pressure 20 to 30 MPa)", "Cycle", "-", PR_LO, opt["pr"], PR_HI, set_pr)
add("Turbine inlet temperature T7", "Cycle", "C", 450.0, D0["T7"] - K, 600.0,
    lambda v, c: c["kw"].__setitem__("T7", v + K))
add("Gas inlet temperature", "Heat source", "C", 600.0, EAF["T_in"] - K, 800.0,
    lambda v, c: c["kw"].__setitem__("T_in", v + K))
add("Gas mass flow", "Heat source", "kg/s", 35.0, EAF["m_gas"], 60.0, kwarg("m_gas"))
add("Heater minimum temperature difference", "Heat source", "K", 10.0, EAF["dT_pinch_heater"], 40.0,
    dct(EAF, "dT_pinch_heater"))
add("Minimum stack temperature", "Heat source", "C", 120.0, EAF["T_stack_min"] - K, 180.0,
    dct(EAF, "T_stack_min", K))
add("Design wet-bulb temperature", "Cooling", "C", 12.0, WT["T_wb_C"], 26.0, dct(WT, "T_wb_C"))
add("Tower approach", "Cooling", "K", 3.0, WT["tower_approach"], 7.0, dct(WT, "tower_approach"))
add("Cooler approach (CO2 outlet - water inlet)", "Cooling", "K", 3.0, WT["approach"], 8.0,
    dct(WT, "approach"))
add("Cooling water temperature rise", "Cooling", "K", 6.0, WT["coolant_dT"], 12.0,
    dct(WT, "coolant_dT"))
add("Tower fan and pump, fraction of cooler duty", "Cooling", "-", 0.005, WT["fan_pump_fraction"], 0.02,
    dct(WT, "fan_pump_fraction"))
add("Gearbox efficiency", "Parasitics", "-", 0.97, PARASITIC["eta_gearbox"], 0.99,
    dct(PARASITIC, "eta_gearbox"))
add("Generator efficiency", "Parasitics", "-", 0.96, PARASITIC["eta_generator"], 0.985,
    dct(PARASITIC, "eta_generator"))
add("Compressor motor efficiency", "Parasitics", "-", 0.94, PARASITIC["eta_motor"], 0.97,
    dct(PARASITIC, "eta_motor"))
add("Gas-side pressure drop (off-gas fan)", "Parasitics", "Pa", 1500.0, PARASITIC["gas_dp_total"], 6000.0,
    dct(PARASITIC, "gas_dp_total"))
add("Off-gas fan efficiency", "Parasitics", "-", 0.60, PARASITIC["eta_fan_gas"], 0.80,
    dct(PARASITIC, "eta_fan_gas"))

# ---- state handling: change inputs, always restore ----------------------------------------------
SNAP = {"EAF": copy.deepcopy(dict(EAF)), "PAR": dict(PARASITIC), "WET": dict(WT)}


def reset():
    EAF.update(copy.deepcopy(SNAP["EAF"]))
    PARASITIC.update(SNAP["PAR"])
    WT.update(SNAP["WET"])


def make_ctx(param=None, value=None):
    """Context for one case; applies a parameter value (module dictionaries are changed here)."""
    c = {"kw": {}, "p1": D0["p1"], "pmax": PMAX}
    reset()
    if param is not None:
        param["fn"](value, c)
    return c


def run(c, y, Tb):
    """One plant evaluation: metrics and constraint violation. The plant model reports the
    recuperator pinch only when its pinch check is on; if that check rejects the design,
    the design is evaluated without it and counted as violating the constraint."""
    pr = c["pmax"] / c["p1"]
    rejected = False
    try:
        P = evaluate_plant(float(y), float(Tb) + K, pr, **c["kw"])
    except Exception:
        P = evaluate_plant(float(y), float(Tb) + K, pr, check_pinch=False, **c["kw"])
        rejected = True
    hs, st = P["hs"], P["res"]["states"]
    pin = P["res"].get("pinch") or {}
    dt_h = pin["HTR"]["min_dT"] if "HTR" in pin else float("nan")
    dt_l = pin["LTR"]["min_dT"] if "LTR" in pin else float("nan")
    m = {"net_MW": P["net_el"] / 1e6, "eta_en": P["eta_el"] * 100, "eta_ex": P["net_el"] / hs["ex_in"] * 100,
         "T1": st[1]["T"] - K, "stack": hs["T_out"] - K, "dT_htr": dt_h, "dT_ltr": dt_l, "T8": st[8]["T"] - K}
    m["viol"] = (max(0.0, DT_REC_MIN - dt_h) + max(0.0, DT_REC_MIN - dt_l)
                 + max(0.0, m["T8"] - T8_MAX)) if not rejected else 5.0 + max(0.0, m["T8"] - T8_MAX)
    if np.isnan(m["viol"]):
        m["viol"] = 5.0
    return m


def reoptimise(c, y0, tb0):
    """Maximum net power over y and T_b with the constraints as a penalty."""
    cache = {}

    def f(z):
        y, tb = float(np.clip(z[0], 0.05, 0.60)), float(np.clip(z[1], 200.0, 550.0))
        key = (round(y, 6), round(tb, 4))
        if key not in cache:
            try:
                m = run(c, y, tb)
                cache[key] = (-m["net_MW"] + 5.0 * m["viol"], m)
            except Exception:
                cache[key] = (1e3, None)
        return cache[key][0]

    best = (1e3, None)
    minimize(f, [y0, tb0], method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-5, "maxfev": 80})
    for v in cache.values():
        if v[1] is not None and v[0] < best[0]:
            best = v
    return best[1]


ERRORS = []


def case(param=None, value=None):
    """(fixed-design metrics, re-optimised metrics) for one parameter value; None if it fails."""
    c = make_ctx(param, value)
    try:
        fixed = run(c, Y0, TB0)
    except Exception:
        if not ERRORS:                                   # show the first error in full
            print("\nFirst evaluation error:\n" + traceback.format_exc(), flush=True)
        ERRORS.append(1)
        fixed = None
    reopt = None
    if REOPT:
        try:
            reopt = reoptimise(c, Y0, TB0)
        except Exception:
            reopt = None
    return fixed, reopt



base = case()[1 if REOPT else 0]
reset()
if base is None:
    raise SystemExit("The base design could not be evaluated; check the plant model inputs.")
print(f"Base design: {base['net_MW']:.3f} MW, energy efficiency {base['eta_en']:.2f} %, "
      f"exergy efficiency {base['eta_ex']:.2f} %", flush=True)


def sweep_point(p, v, start):
    """Metrics at one parameter value. Returns (metrics or None, (y, T_b) start for the next point)."""
    c = make_ctx(p, v)
    try:
        if REOPT:
            m = reoptimise(c, *start)
        else:
            m = run(c, Y0, TB0)
    except Exception:
        m = None
    return m


TOP5 = ["Gas inlet temperature", "Turbine inlet temperature T7", "Pressure ratio (p1 fixed; maximum pressure 20 to 30 MPa)",
        "Heater minimum temperature difference", "Design wet-bulb temperature"]
RUN = PARAMS if ALL else [p for p in PARAMS if p["name"] in TOP5]
rows = []
for i, p in enumerate(RUN, 1):
    vals = np.linspace(p["low"], p["high"], NPTS)
    for v in vals:
        m = sweep_point(p, v, (Y0, TB0))
        rows.append({"Group": p["group"], "Parameter": p["name"], "Unit": p["unit"], "Value": v,
                     "Net power (MW)": m["net_MW"] if m else np.nan,
                     "Energy efficiency (%)": m["eta_en"] if m else np.nan,
                     "Exergy efficiency (%)": m["eta_ex"] if m else np.nan,
                     "T1 (C)": m["T1"] if m else np.nan,
                     "Constraint violated": bool(m and m["viol"] > 1e-6)})
    reset()
    print(f"  {i:2d}/{len(RUN)} {p['name']}", flush=True)
df = pd.DataFrame(rows)
df.round(5).to_csv(OUT / "sensitivity_curves.csv", index=False, encoding="utf-8-sig")

# ---- figures: one per group, one panel per parameter ------------------------------------------------
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"


def padded(lo, hi, min_span):
    """Axis limits with a minimum span, so that flat curves do not look like large changes."""
    mid, span = 0.5 * (lo + hi), max(hi - lo, min_span)
    return mid - 0.6 * span, mid + 0.6 * span


GROUPS = {g: [p for p in RUN if p["group"] == g] for g in dict.fromkeys(p["group"] for p in RUN)} if ALL \
    else {"top5": RUN}
for group, plist in GROUPS.items():
    ncol = 2
    nrow = int(np.ceil(len(plist) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11.5, 3.4 * nrow), squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    for ax, p in zip(axes.ravel(), plist):
        ax.set_visible(True)
        d = df[df["Parameter"] == p["name"]]
        x = d["Value"].to_numpy()
        ax2 = ax.twinx()
        l1, = ax.plot(x, d["Net power (MW)"], color=BLUE, lw=2, marker="o", ms=5, label="Net power (left axis)")
        l2, = ax2.plot(x, d["Energy efficiency (%)"], color=ORANGE, lw=2, marker="s", ms=5,
                       label="Energy efficiency (right axis)")
        l3, = ax2.plot(x, d["Exergy efficiency (%)"], color=AQUA, lw=2, marker="^", ms=5,
                       label="Exergy efficiency (right axis)")
        bad = d["Constraint violated"].to_numpy()
        if bad.any():                                    # open markers where a limit is still violated
            for a, col, key in ((ax, BLUE, "Net power (MW)"), (ax2, ORANGE, "Energy efficiency (%)"),
                                (ax2, AQUA, "Exergy efficiency (%)")):
                a.plot(x[bad], d[key].to_numpy()[bad], ls="none", marker="o", ms=5.5, mfc="white",
                       mec=col, mew=1.5, zorder=5)
        ax.axvline(p["base"], color="#888888", lw=1, ls="--", zorder=1)
        ax.set_xlabel(f"{p['name']} ({p['unit']})" if p["unit"] != "-" else p["name"], fontsize=9)
        ax.set_ylabel("Net power (MW)", fontsize=9)
        ax2.set_ylabel("Efficiency (%)", fontsize=9)
        pw = d["Net power (MW)"].to_numpy()
        ef = np.concatenate([d["Energy efficiency (%)"].to_numpy(), d["Exergy efficiency (%)"].to_numpy()])
        if np.isfinite(pw).any():
            ax.set_ylim(*padded(np.nanmin(pw), np.nanmax(pw), 0.06 * base["net_MW"]))
        if np.isfinite(ef).any():
            ax2.set_ylim(*padded(np.nanmin(ef), np.nanmax(ef), 3.0))
        ax.grid(True, color="#dddddd", lw=0.6)
        for a in (ax, ax2):
            a.spines["top"].set_visible(False)
            a.tick_params(labelsize=8)
    fig.legend(handles=[l1, l2, l3], loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.text(0.5, 0.005, "Dashed line: design value. Open markers: a recuperator or T8 limit is still violated.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(OUT / f"sensitivity_curves_{group.lower().replace(' ', '_')}.png", dpi=170)
    plt.close(fig)
print(f"\nSaved in {OUT}: sensitivity_curves.csv and "
      + ("sensitivity_curves_<group>.png" if ALL else "sensitivity_curves_top5.png"))
