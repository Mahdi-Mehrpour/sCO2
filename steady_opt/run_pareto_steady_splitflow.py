"""Two-objective design optimisation at the steady mean gas (685 C, 48.4 kg/s).

Objective 1 (maximise): system exergy efficiency = net electrical power / gas exergy
Objective 2 (minimise): total cost rate (USD per hour of operation), cost model v2

Decision variables (see the printed table and decision_variables.csv), default set:
  y, T_b, HTR and LTR effectiveness (they set the recuperator UA), heater minimum
  temperature difference, compressor inlet pressure p1 (the pressure ratio then
  follows from the 25 MPa maximum pressure). T7 is FIXED at 550 C unless --free-T7
  is given. --basic keeps only y and T_b. --vars a,b,c picks any of
  y,T_b,eps_htr,eps_ltr,dT_pinch,p1.
Constraints: HTR and LTR minimum temperature difference >= 10 K, HTR hot inlet
(state 8) <= 550 C; the stack temperature is held >= 150 C by the gas coupling.

Ideal point: best efficiency and lowest cost of the front (not attainable).
Optimal point: the front point nearest to the ideal point after min-max
normalising both objectives over the front.

Run: python steady_opt/run_pareto_steady_splitflow.py [--pop 100] [--gens 100] [--basic] [--free-T7]
Results go to steady_opt/Results/, file names start with extended_ (--basic: T7fixed_; --free-T7 adds T7free_):
  pareto_steady.csv, pareto_steady_archive.csv, decision_variables.csv,
  optimal_point.csv, pareto_steady.png"""
import inspect
import json
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.chdir(Path(__file__).resolve().parents[1])          # repo root, whatever the start folder

from sco2.cost_splitflow import cost_plant
from sco2.cycle_adv import splitflow_adv
from sco2.heat_source_adv import EAF
from sco2.nsga2 import nsga2
from sco2.offdesign_splitflow import design_hardware
from sco2.plant_splitflow import evaluate_plant, get_gas

K = 273.15
DT_REC_MIN = 10.0                  # K, HTR and LTR
T8_MAX = 550.0                     # C, HTR hot inlet (316 stainless steel, LIMITS list)
T7_FIXED = 550.0                   # C
FREE_T7 = "--free-T7" in sys.argv


def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


ALL_VARS = {  # key: (name, symbol, unit, lower, upper)
    "y": ("Branch fraction", "y", "-", 0.05, 0.60),
    "T_b": ("Branch heater outlet temperature", "T_b", "C", 200.0, 550.0),
    "eps_htr": ("HTR effectiveness (sets the HTR UA)", "eps_HTR", "-", 0.85, 0.97),
    "eps_ltr": ("LTR effectiveness (sets the LTR UA)", "eps_LTR", "-", 0.85, 0.97),
    "dT_pinch": ("Heater minimum temperature difference (gas - CO2)", "dT_pinch", "K", 10.0, 40.0),
    "p1": ("Compressor inlet pressure", "p1", "MPa", 7.4, 9.0),
    "T7": ("Turbine inlet temperature", "T7", "C", 450.0, 650.0)}
if "--vars" in sys.argv:
    KEYS = sys.argv[sys.argv.index("--vars") + 1].split(",")
elif "--basic" in sys.argv:
    KEYS = ["y", "T_b"]
else:
    KEYS = ["y", "T_b", "eps_htr", "eps_ltr", "dT_pinch", "p1"]
if FREE_T7 and "T7" not in KEYS:
    KEYS.append("T7")

# keep only the variables that the plant model accepts as keyword arguments
_sig = inspect.signature(evaluate_plant).parameters
_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in _sig.values())
_inner = inspect.signature(splitflow_adv).parameters


def _accepted(k):
    return k in _sig or (_kw and k in _inner)


_need = {"eps_htr": "eps_htr", "eps_ltr": "eps_ltr", "p1": "p1"}
for k in list(KEYS):
    if k in _need and not _accepted(_need[k]):
        print(f"NOTE: the plant model does not accept '{_need[k]}'; variable {k} is left out.")
        KEYS.remove(k)
VARS = [ALL_VARS[k] for k in KEYS]
LB = np.array([v[3] for v in VARS])
UB = np.array([v[4] for v in VARS])
FREE_T7 = "T7" in KEYS
TAG = "extended" if KEYS[:6] == ["y", "T_b", "eps_htr", "eps_ltr", "dT_pinch", "p1"] \
    else ("T7fixed" if KEYS == ["y", "T_b"] else "_".join(KEYS))
PRE = TAG + ("_T7free" if "T7" in KEYS and TAG == "extended" else "") + "_"
OUT = Path("steady_opt") / "Results"
OUT.mkdir(parents=True, exist_ok=True)
POP, GENS = arg("--pop", 100), arg("--gens", 100)

with open("data/results/splitflow_optimum_ref.json") as f:
    opt = json.load(f)
PR0 = opt["pr"]
gas = get_gas()
D0 = {k: v.default for k, v in _inner.items()}
TB_CUR = (opt["T_b"] - K) if opt["T_b"] > 500 else opt["T_b"]
P1_0 = D0["p1"] / 1e6                                       # MPa
PMAX = PR0 * D0["p1"]                                       # Pa, maximum cycle pressure (cap)
CURRENT = {"y": opt["y"], "T_b": TB_CUR, "T7": T7_FIXED, "eps_htr": D0.get("eps_htr", float("nan")),
           "eps_ltr": D0.get("eps_ltr", float("nan")), "dT_pinch": EAF["dT_pinch_heater"], "p1": P1_0}
PINCH0 = EAF["dT_pinch_heater"]


def full(x):
    """Reduced decision vector -> complete design dict (fixed values from the current design)."""
    d = dict(CURRENT)
    d.update({k: float(v) for k, v in zip(KEYS, x)})
    return d


def evaluate_design(d):
    """Results of one design as a dict, or None if it fails."""
    kw = {}
    if _accepted("eps_htr"):
        kw.update(eps_htr=d["eps_htr"], eps_ltr=d["eps_ltr"])
    if _accepted("p1"):
        kw["p1"] = d["p1"] * 1e6
    EAF["dT_pinch_heater"] = d["dT_pinch"]
    try:
        P = evaluate_plant(d["y"], d["T_b"] + K, PMAX / (d["p1"] * 1e6), T7=d["T7"] + K, **kw)
        hw = design_hardware(P, gas)
        C = cost_plant(P, hw)
    except Exception:
        return None
    finally:
        EAF["dT_pinch_heater"] = PINCH0
    hs, pin, st = P["hs"], P["res"]["pinch"], P["res"]["states"]
    return {"y": d["y"], "T_b (C)": d["T_b"], "T7 (C)": d["T7"],
            "HTR effectiveness": d["eps_htr"], "LTR effectiveness": d["eps_ltr"],
            "Heater min dT (K)": d["dT_pinch"], "p1 (MPa)": d["p1"],
            "Maximum pressure (MPa)": st[2]["p"] / 1e6,
            "Net electrical power (MW)": P["net_el"] / 1e6,
            "System exergy efficiency (%)": P["net_el"] / hs["ex_in"] * 100,
            "Net electrical efficiency (%)": P["eta_el"] * 100,
            "Total cost rate (USD/h)": C["cost_rate"],
            "Installed capital (M$)": C["TCI"] / 1e6,
            "Capital (USD/kWe)": C["capital_per_kWe"],
            "Cost per energy, steady (USD/MWh)": C["annual_cost"] / (P["net_el"] / 1e6 * C["hours"]),
            "UA HTR (kW/K)": hw["UA_HTR"] / 1e3, "UA LTR (kW/K)": hw["UA_LTR"] / 1e3,
            "UA main heater (kW/K)": hw["UA_MH"] / 1e3, "UA branch heater (kW/K)": hw["UA_BH"] / 1e3,
            "Stack (C)": hs["T_out"] - K, "T8 (C)": st[8]["T"] - K,
            "CO2 flow (kg/s)": hs["m_co2"],
            "HTR min dT (K)": pin["HTR"]["min_dT"], "LTR min dT (K)": pin["LTR"]["min_dT"],
            "Heat to the cycle (MW)": hs["Q"] / 1e6}


RESULTS = {}                       # every evaluated design, so nothing is computed twice


def problem(x):
    r = evaluate_design(full(x))
    if r is not None:
        RESULTS[tuple(np.round(x, 9))] = r
    if r is None or not np.isfinite(r["Total cost rate (USD/h)"]) or r["Net electrical power (MW)"] <= 0:
        return (0.0, 1e6), 1e3                                  # failed design: heavily infeasible
    cv = (max(0.0, DT_REC_MIN - r["HTR min dT (K)"]) + max(0.0, DT_REC_MIN - r["LTR min dT (K)"])
          + max(0.0, r["T8 (C)"] - T8_MAX))
    return (-r["System exergy efficiency (%)"], r["Total cost rate (USD/h)"]), cv


# ---- check the current design first, without error handling, so a problem is visible ----
t0 = time.time()
c_chk = evaluate_design(CURRENT)
if c_chk is None:
    raise SystemExit("The current design could not be evaluated; check the plant model inputs.")
P0 = evaluate_plant(CURRENT["y"], CURRENT["T_b"] + K, PR0, T7=CURRENT["T7"] + K)
print(f"Check: current design gives {c_chk['Net electrical power (MW)']:.3f} MW, cost rate "
      f"{c_chk['Total cost rate (USD/h)']:.1f} USD/h, one evaluation takes {time.time() - t0:.1f} s\n", flush=True)
st0 = P0["res"]["states"]

# ---- decision variables table ---------------------------------------------------------------
rows = [{"Item": n, "Symbol": s, "Unit": u, "Lower bound": lo, "Upper bound": hi,
         "Treatment": "decision variable", "Value": "", "Note": f"current design: {CURRENT[k]:.4g}"}
        for k, (n, s, u, lo, hi) in zip(KEYS, VARS)]
fixed = {"T7": ("Turbine inlet temperature", "T7", "C", T7_FIXED, "design basis; free with --free-T7"),
         "eps_htr": ("HTR effectiveness", "eps_HTR", "-", round(CURRENT["eps_htr"], 4), ""),
         "eps_ltr": ("LTR effectiveness", "eps_LTR", "-", round(CURRENT["eps_ltr"], 4), ""),
         "dT_pinch": ("Heater minimum temperature difference", "dT_pinch", "K", CURRENT["dT_pinch"], ""),
         "p1": ("Compressor inlet pressure", "p1", "MPa", round(P1_0, 3), "")}
for k, (n, s_, u, v, note) in fixed.items():
    if k not in KEYS:
        rows.append({"Item": n, "Symbol": s_, "Unit": u, "Lower bound": "", "Upper bound": "",
                     "Treatment": "fixed", "Value": v, "Note": note})
rows += [
    {"Item": "Maximum cycle pressure", "Symbol": "p_max", "Unit": "MPa", "Lower bound": "", "Upper bound": "",
     "Treatment": "fixed", "Value": round(PMAX / 1e6, 2),
     "Note": "pressure ratio = p_max / p1; no pressure factor in the cost model"},
    {"Item": "Compressor inlet temperature", "Symbol": "T1", "Unit": "C", "Lower bound": "", "Upper bound": "",
     "Treatment": "fixed", "Value": round(st0[1]["T"] - K, 2), "Note": "wet cooling tower"},
    {"Item": "Gas inlet temperature", "Symbol": "T_gas", "Unit": "C", "Lower bound": "", "Upper bound": "",
     "Treatment": "fixed", "Value": round(EAF["T_in"] - K, 2), "Note": "mean of the measured cycle"},
    {"Item": "Gas mass flow", "Symbol": "m_gas", "Unit": "kg/s", "Lower bound": "", "Upper bound": "",
     "Treatment": "fixed", "Value": round(EAF["m_gas"], 3), "Note": "mean of the measured cycle"},
    {"Item": "HTR and LTR minimum temperature difference", "Symbol": "dT_rec", "Unit": "K",
     "Lower bound": DT_REC_MIN, "Upper bound": "", "Treatment": "constraint", "Value": "", "Note": ""},
    {"Item": "HTR hot inlet temperature (state 8)", "Symbol": "T8", "Unit": "C", "Lower bound": "",
     "Upper bound": T8_MAX, "Treatment": "constraint", "Value": "", "Note": "316 stainless steel limit"},
    {"Item": "Gas stack temperature", "Symbol": "T_stack", "Unit": "C", "Lower bound": round(EAF["T_stack_min"] - K, 1),
     "Upper bound": "", "Treatment": "constraint", "Value": "", "Note": "held by the gas coupling"}]
t_vars = pd.DataFrame(rows)
t_vars.to_csv(OUT / (PRE + "decision_variables.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 80)
print("DECISION VARIABLES, FIXED PARAMETERS AND CONSTRAINTS\n")
print(t_vars.to_string(index=False))

# ---- optimisation -------------------------------------------------------------------------------
t0 = time.time()
print(f"\nNSGA-II: {len(VARS)} variables, population {POP}, generations {GENS} "
      f"(about {POP * (GENS + 1)} evaluations)\n", flush=True)
x0 = np.array([CURRENT[k] for k in KEYS])
X, F, cv, archive = nsga2(problem, LB, UB, pop=POP, gens=GENS, x0=x0,
                          log=lambda s: print(s + f" | {(time.time() - t0) / 60:.1f} min", flush=True)
                          if "generation" in s and (int(s.split("/")[0].split()[-1]) % 10 == 0) else None)

rows = [RESULTS[tuple(np.round(x, 9))] for x, f, c in archive
        if c == 0 and tuple(np.round(x, 9)) in RESULTS]
df = pd.DataFrame(rows).drop_duplicates()
df.round(5).to_csv(OUT / (PRE + "pareto_steady_archive.csv"), index=False)

eta, cost = df["System exergy efficiency (%)"].to_numpy(), df["Total cost rate (USD/h)"].to_numpy()
nd = [i for i in range(len(df))
      if not np.any((eta >= eta[i]) & (cost <= cost[i]) & ((eta > eta[i]) | (cost < cost[i])))]
pf = df.iloc[nd].sort_values("Total cost rate (USD/h)").reset_index(drop=True)

# ---- ideal point and optimal point --------------------------------------------------------------
e, c = pf["System exergy efficiency (%)"].to_numpy(), pf["Total cost rate (USD/h)"].to_numpy()
ideal_e, ideal_c = e.max(), c.min()
span_e, span_c = max(e.max() - e.min(), 1e-12), max(c.max() - c.min(), 1e-12)
dist = np.hypot((ideal_e - e) / span_e, (c - ideal_c) / span_c)       # normalised distance to ideal
pf["Distance to ideal point (normalised)"] = dist
k = int(np.argmin(dist))
opt_pt = pf.iloc[k]
pf.round(4).to_csv(OUT / (PRE + "pareto_steady.csv"), index=False, encoding="utf-8-sig")
print(f"\n{len(df)} feasible designs evaluated, {len(pf)} on the Pareto front ({(time.time() - t0) / 60:.1f} min)")
print(f"Ideal point (not attainable): exergy efficiency {ideal_e:.2f} %, cost rate {ideal_c:.1f} USD/h")

cur = evaluate_design(CURRENT)
spec = [("Branch fraction y", "y", "-"), ("Branch heater outlet T_b", "T_b (C)", "C"),
        ("HTR effectiveness", "HTR effectiveness", "-"), ("LTR effectiveness", "LTR effectiveness", "-"),
        ("Heater minimum temperature difference", "Heater min dT (K)", "K"),
        ("Compressor inlet pressure p1", "p1 (MPa)", "MPa"),
        ("Maximum pressure", "Maximum pressure (MPa)", "MPa"),
        ("Turbine inlet temperature T7", "T7 (C)", "C"),
        ("UA of HTR", "UA HTR (kW/K)", "kW/K"), ("UA of LTR", "UA LTR (kW/K)", "kW/K"),
        ("UA of main heater", "UA main heater (kW/K)", "kW/K"),
        ("UA of branch heater", "UA branch heater (kW/K)", "kW/K"),
        ("System exergy efficiency", "System exergy efficiency (%)", "%"),
        ("Total cost rate", "Total cost rate (USD/h)", "USD/h"),
        ("Net electrical power", "Net electrical power (MW)", "MW"),
        ("Net electrical efficiency", "Net electrical efficiency (%)", "%"),
        ("Installed capital", "Installed capital (M$)", "M$"),
        ("Capital per kWe", "Capital (USD/kWe)", "USD/kWe"),
        ("Cost per energy (steady)", "Cost per energy, steady (USD/MWh)", "USD/MWh"),
        ("CO2 mass flow", "CO2 flow (kg/s)", "kg/s"),
        ("Heat to the cycle", "Heat to the cycle (MW)", "MW"),
        ("Gas stack temperature", "Stack (C)", "C"),
        ("HTR hot inlet T8", "T8 (C)", "C"),
        ("HTR minimum temperature difference", "HTR min dT (K)", "K"),
        ("LTR minimum temperature difference", "LTR min dT (K)", "K")]
rows = []
for label, key, unit in spec:
    a, b = float(opt_pt[key]), (float(cur[key]) if cur else float("nan"))
    rows.append({"Quantity": label, "Unit": unit, "Optimal point": a, "Current design": b,
                 "Change (%)": (a / b - 1) * 100 if cur and b != 0 else float("nan")})
rows += [{"Quantity": "Distance to the ideal point (normalised)", "Unit": "-",
          "Optimal point": float(dist[k]), "Current design": float("nan"), "Change (%)": float("nan")},
         {"Quantity": "Ideal point: exergy efficiency", "Unit": "%", "Optimal point": ideal_e,
          "Current design": float("nan"), "Change (%)": float("nan")},
         {"Quantity": "Ideal point: total cost rate", "Unit": "USD/h", "Optimal point": ideal_c,
          "Current design": float("nan"), "Change (%)": float("nan")}]
t_opt = pd.DataFrame(rows)
t_opt.round(4).to_csv(OUT / (PRE + "optimal_point.csv"), index=False, encoding="utf-8-sig")
print("\nOPTIMAL POINT (nearest to the ideal point)\n")
print(t_opt.round(3).to_string(index=False))

# ---- figure ----------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.6, 5.6))
if FREE_T7:
    sc = ax.scatter(c, e, c=pf["T7 (C)"], cmap="Blues", vmin=pf["T7 (C)"].min() - 60, s=26,
                    edgecolor="#2a78d6", linewidth=0.5, zorder=3)
    fig.colorbar(sc, ax=ax).set_label("Turbine inlet temperature T7 (C)")
else:
    ax.scatter(c, e, s=26, color="#2a78d6", zorder=3, label="Pareto front")
ax.plot(c, e, color="#2a78d6", lw=1.0, alpha=0.5, zorder=2)
ax.plot([ideal_c, c[k]], [ideal_e, e[k]], color="#888888", lw=1.0, ls="--", zorder=2)
ax.scatter([ideal_c], [ideal_e], marker="*", s=230, color="#008300", zorder=5, label="ideal point")
ax.scatter([c[k]], [e[k]], marker="D", s=80, color="#eb6834", edgecolor="black", linewidth=0.8,
           zorder=5, label="optimal point (nearest to ideal)")
if cur:
    ax.scatter([cur["Total cost rate (USD/h)"]], [cur["System exergy efficiency (%)"]], marker="s", s=55,
               color="#555555", zorder=4, label="current design")
ax.annotate(f"optimal: {e[k]:.1f} %, {c[k]:.0f} USD/h", (c[k], e[k]), textcoords="offset points",
            xytext=(10, -16), fontsize=9)
ax.annotate(f"ideal: {ideal_e:.1f} %, {ideal_c:.0f} USD/h", (ideal_c, ideal_e), textcoords="offset points",
            xytext=(10, 4), fontsize=9)
ax.set_xlabel("Total cost rate (USD per hour of operation)")
ax.set_ylabel("System exergy efficiency (%)")
ax.set_title("Steady design at the mean gas: efficiency against cost"
             + ("" if FREE_T7 else "  (T7 fixed at 550 C)"))
ax.grid(True, color="#dddddd", lw=0.6)
ax.legend(loc="lower right", fontsize=9, frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / (PRE + "pareto_steady.png"), dpi=200)
print(f"\nSaved in {OUT} with the prefix {PRE}: pareto_steady.csv, pareto_steady_archive.csv, "
      f"decision_variables.csv, optimal_point.csv, pareto_steady.png")
