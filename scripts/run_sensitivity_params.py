"""One-at-a-time sensitivity of the steady design to cycle, heat-source, cooling and
parasitic parameters. Only the PHYSICAL results are examined (no cost):
  net electrical power, net electrical efficiency (energy, on the heat to the cycle),
  system exergy efficiency (net electrical power / gas exergy).

Each parameter is moved to its low and its high value, the other parameters stay at
the design values, and the plant is re-evaluated at the mean gas (design-point
sensitivity, the heat exchangers are re-designed for each case). Two versions:
  fixed  : y and T_b stay at the current design values
  re-opt : y and T_b are re-optimised for maximum net power (constraints: HTR and LTR
           minimum temperature difference >= 10 K, T8 <= 550 C)

Run: python scripts/run_sensitivity_params.py [--no-reopt]
Results: steady_opt/Results/sensitivity_params.csv and sensitivity_params.png"""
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
REOPT = "--no-reopt" not in sys.argv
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
    minimize(f, [y0, tb0], method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-5, "maxfev": 100})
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


base_fixed, base_reopt = case()
reset()
if base_fixed is None:
    raise SystemExit("The base design could not be evaluated; check the plant model inputs.")
print(f"Base design: {base_fixed['net_MW']:.3f} MW, energy efficiency {base_fixed['eta_en']:.2f} %, "
      f"exergy efficiency {base_fixed['eta_ex']:.2f} %, T1 {base_fixed['T1']:.1f} C"
      + (f"\nBase, y and T_b re-optimised: {base_reopt['net_MW']:.3f} MW" if base_reopt else ""), flush=True)

METRICS = [("net_MW", "Net power"), ("eta_en", "Energy efficiency"), ("eta_ex", "Exergy efficiency")]
rows = []
for i, p in enumerate(PARAMS, 1):
    res = {}
    for end in ("low", "high"):
        res[end] = case(p, p[end])
    reset()
    row = {"Group": p["group"], "Parameter": p["name"], "Unit": p["unit"],
           "Low": p["low"], "Base": p["base"], "High": p["high"]}
    for end in ("low", "high"):
        fx, ro = res[end]
        for tag, m, b in (("fixed", fx, base_fixed), ("re-opt", ro, base_reopt)):
            for key, label in METRICS:
                row[f"{label}, {end}, {tag} (%)"] = (m[key] / b[key] - 1) * 100 if m and b else np.nan
            row[f"Net power, {end}, {tag} (MW)"] = m["net_MW"] if m else np.nan
        row[f"Constraint violated, {end}, fixed"] = bool(fx and fx["viol"] > 1e-6)
        row[f"T1 at {end} (C)"] = fx["T1"] if fx else np.nan
    rows.append(row)
    print(f"  {i:2d}/{len(PARAMS)} {p['name']}", flush=True)
df = pd.DataFrame(rows)
tag_main = "re-opt" if REOPT else "fixed"
df["Net power swing (%)"] = (df[f"Net power, high, {tag_main} (MW)"] - df[f"Net power, low, {tag_main} (MW)"]).abs() \
    / (base_reopt if REOPT else base_fixed)["net_MW"] * 100
df = df.sort_values("Net power swing (%)", ascending=False).reset_index(drop=True)
df.round(4).to_csv(OUT / "sensitivity_params.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 250)
tab = pd.DataFrame({"Parameter": df["Parameter"], "Low": df["Low"].round(3), "High": df["High"].round(3),
                    "Unit": df["Unit"]})
for key, label in METRICS:
    tab[f"{label} low (%)"] = df[f"{label}, low, {tag_main} (%)"].round(1)
    tab[f"{label} high (%)"] = df[f"{label}, high, {tag_main} (%)"].round(1)
print(f"\nSENSITIVITY ({'y and T_b re-optimised' if REOPT else 'y and T_b fixed'}); "
      f"changes relative to the base design, in %\n")
print(tab.to_string(index=False))
if REOPT:
    fixed_flag = df[(df["Constraint violated, low, fixed"]) | (df["Constraint violated, high, fixed"])]
    print(f"\n{len(fixed_flag)} parameters violate a recuperator or T8 limit at an end value when y and T_b "
          "are not re-optimised (see the CSV).")

# ---- tornado figure: three panels, parameters sorted by net-power swing ------------------------------
BLUE, ORANGE = "#2a78d6", "#eb6834"
n = len(df)
fig, axes = plt.subplots(1, 3, figsize=(15, 0.36 * n + 2.2), sharey=True)
ypos = np.arange(n)[::-1]
for ax, (key, label) in zip(axes, METRICS):
    lo = df[f"{label}, low, {tag_main} (%)"].to_numpy()
    hi = df[f"{label}, high, {tag_main} (%)"].to_numpy()
    ax.barh(ypos + 0.19, lo, height=0.34, color=BLUE, label="parameter at its low value")
    ax.barh(ypos - 0.19, hi, height=0.34, color=ORANGE, label="parameter at its high value")
    ax.axvline(0, color="#444444", lw=0.8)
    ax.set_title(f"{label} (change, %)")
    ax.grid(True, axis="x", color="#dddddd", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_yticks(ypos)
axes[0].set_yticklabels([f"{r.Parameter}  [{r.Low:g} to {r.High:g} {r.Unit}]" for r in df.itertuples()], fontsize=8)
axes[0].legend(loc="lower right", fontsize=8, frameon=False)
fig.suptitle("Sensitivity of the steady design at the mean gas"
             + (" (y and T_b re-optimised for each case)" if REOPT else " (y and T_b fixed)"), fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "sensitivity_params.png", dpi=170)
print(f"\nSaved in {OUT}: sensitivity_params.csv, sensitivity_params.png")
