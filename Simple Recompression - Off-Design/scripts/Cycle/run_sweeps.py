"""Operating-point sweeps of the integrated off-design cycle (water-cooled PCHE with wet tower, compressors uncoupled at design speed).

Sweeps (one per run, or all):
  wet_bulb  : wet-bulb temperature 10-30 C, heat source at design
  gas_T     : gas inlet temperature 500-900 C, wet bulb at design
  gas_flow  : gas flow 50-130 % of design, wet bulb at design
Strategies (kept: fixed = no control, as the reference; fan-only T1 control for the wet-bulb sweep; gas bypass holding T7 for the heat-source sweeps gas_T and gas_flow):
  T7 held (gas bypass): the gas bypass (0-90 %) holds T7 = 550 C, used only when T7 would otherwise exceed it; nothing else is controlled (water-side control not needed at the design wet bulb)
  fixed     : all controls at design (speeds, cooler flow factor 1, no bypass, p1 = 7.7 MPa)
  fan only (T1 held): tower fan speed (air flow 0.3-1.3 x design, water at design flow) holds T1 = 32 C; nothing else is controlled
Every point starts from the nearest solved point of the same strategy (continuation from the design point outwards).
Output per sweep: tables/cycle_sweep_<name>.csv and figures/cycle_sweep_<name>.png (refreshed on every run).
Run from the repository folder (points are solved in parallel chains; results are merged into the CSV, so runs accumulate):
  python "Simple Recompression - Off-Design/scripts/Cycle/run_sweeps.py" --sweep wet_bulb --strategies "fan only (T1 held)" --values 5,10 --workers 2
  optional: --values 10,15      only these sweep values (existing rows with the same strategy and value are replaced)
            --split             one chain per value, so every value runs in parallel
            --xmin/--xmax       figure only: show a range of the sweep (e.g. --xmax 20 for the cold stage); the CSV keeps all rows
            --figure-only       redraw the figure from the existing CSV without solving
            --workers N         parallel processes (default: min(8, cores - 1)); each chain = one strategy on one side of the design point
A point that does not converge within 120 residual evaluations is abandoned and the sweep continues."""
import argparse
import os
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
from cycle_offdesign import OffDesignCycle, K

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.unicode_minus": False})
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#888888"
FAN = "fan only (T1 held)"
BYP = "T7 held (gas bypass)"
ALIAS = {"T7+T1+p2 held (fan)": FAN}                          # same runs: in the cold range the T7 and p2 holds were inactive (bypass 0 %, speed 1.00)
STYLE = {"fixed": (GREY, "o", ":"), FAN: (BLUE, "D", "-"), BYP: (ORANGE, "s", "-")}
SWEEPS = {
    "wet_bulb": dict(key="T_wb", values=[5, 10, 15, 20, 25, 28, 30], design=20, label="Wet-bulb temperature (°C)", title="wet-bulb temperature"),
    "gas_T": dict(key="T_gas", values=[550, 600, 650, 685, 750, 850], design=684.54, label="Gas inlet temperature (°C)", title="gas inlet temperature"),
    "gas_flow": dict(key="gas_flow", values=[0.5, 0.7, 0.85, 1.0, 1.15, 1.3], design=1.0, label="Gas flow / design", title="gas flow"),
}
_W = {}                                                         # per-process cache (built once in each worker)


def _setup():
    if not _W:
        res, hs, x = dp.load_design()
        cyc = OffDesignCycle(dp, res, hs, x)
        t7, t1 = res["states"][7]["T"], res["states"][1]["T"]
        _W.update(cyc=cyc, strategies={"fixed": {}, FAN: {"hold_T1": t1, "cool_mode": "fan"}, BYP: {"hold_T7": t7}})
    return _W["cyc"], _W["strategies"]


def point_kwargs(name, v, cyc):
    return {"T_wb": v} if name == "wet_bulb" else {"T_gas": v + K} if name == "gas_T" else {"m_gas": v * cyc.m_gas_des}


def record(v, s, name):
    if s is None:
        return {"x": v, "strategy": name, "converged": False}
    return {"x": v, "strategy": name, "converged": s["converged"], "residual": s["max_residual"], "evals": s["n_eval_total"],
            "time (s)": s["time_total"], "m (kg/s)": s["m"], "x_rc": s["x"], "T1 (C)": s["T1"] - K, "T7 (C)": s["T7"] - K,
            "p2 (MPa)": s["p2"] / 1e6, "p7 (MPa)": s["p7"] / 1e6, "W_turbine (MW)": s["W_t"] / 1e6, "W_MC (MW)": s["W_mc"] / 1e6,
            "W_RC (MW)": s["W_rc"] / 1e6, "W_net (MW)": s["W_net"] / 1e6, "W_aux (kW)": s["W_aux"] / 1e3,
            "W_net after aux (MW)": s["W_net_after_aux"] / 1e6, "Q_heater (MW)": s["Q_heater"] / 1e6, "eta (%)": s["eta_cycle"] * 100,
            "stack (C)": s["T_stack"] - K, "bypass": s["bypass"], "r_cool": s["r_cool"], "cooler approach (K)": s["cool"]["approach"],
            "cooler min dT (K)": s["cool"]["min_dT"], "W_pump (kW)": s["cool"]["P_pump"] / 1e3, "W_fan (kW)": s["cool"]["P_fan_tower"] / 1e3, "water (kg/s)": s["cool"]["m_w"], "evaporation (kg/s)": s["cool"]["m_evap"],
            "MC N/Ndes": s["N_mc"], "at bound": ";".join(s["at_bound"]), "flags": ";".join(k for k, v in s["flags"].items() if v)}


def run_chain(job):
    """One strategy, one side of the design point, values ordered outwards (each point starts from the previous solution)."""
    name, sname, values = job
    cyc, strategies = _setup()
    ctrl, solved, rows = strategies[sname], {}, []
    for v in values:
        near = min(solved, key=lambda q: abs(q - v)) if solved else None
        guess = solved[near] if near is not None else cyc.u0
        t0 = time.time()
        try:
            s = cyc.solve(guess=guess, **point_kwargs(name, v, cyc), **ctrl)
        except Exception as err:                                # keep going if one point fails
            print(f"  {name} {v} [{sname}] failed: {err}", flush=True)
            s = None
        if s is not None and s["converged"]:
            solved[v] = s["u"][:7]
        r = record(v, s, sname)
        rows.append(r)
        if s is not None:
            print(f"  {name} {v:>7} [{sname:13s}] conv {s['converged']!s:5} res {s['max_residual']:.0e} {s['n_eval_total']:3d} evals {time.time() - t0:4.0f} s | "
                  f"m {s['m']:6.2f} x {s['x']:.3f} T1 {s['T1'] - K:5.2f} T7 {s['T7'] - K:6.1f} p2 {s['p2'] / 1e6:5.2f} net {s['W_net'] / 1e6:5.2f} "
                  f"(aux {s['W_aux'] / 1e3:4.0f} kW) eta {s['eta_cycle'] * 100:5.2f} bypass {s['bypass'] * 100:4.1f}% r {s['r_cool']:.2f} {r['flags']}", flush=True)
    for i, (v, rw) in enumerate(zip(values, rows)):             # retry failed points from the nearest solved point (either side)
        if rw["converged"] or not solved:
            continue
        near = min(solved, key=lambda q: abs(q - v))
        try:
            s = cyc.solve(guess=solved[near], **point_kwargs(name, v, cyc), **ctrl)
        except Exception:
            continue
        if s["converged"]:
            solved[v] = s["u"][:7]
            rows[i] = record(v, s, sname)
            print(f"  {name} {v:>7} [{sname:13s}] retried from {near}: converged, net {s['W_net'] / 1e6:5.2f} MW, r {s['r_cool']:.2f}", flush=True)
    return rows


def run_sweep(name, strategies, values, workers, split=False):
    sw = SWEEPS[name]
    jobs = []
    for sname in strategies:
        below = sorted([v for v in values if v <= sw["design"]], reverse=True)       # design value first, then outwards
        above = sorted([v for v in values if v > sw["design"]])
        if split:                                               # one chain per value: all points run in parallel, each from the design guess
            jobs += [(name, sname, [v]) for v in sorted(values, key=lambda q: abs(q - sw["design"]))]
        else:
            jobs += [(name, sname, side) for side in (below, above) if side]
    print(f"  {len(jobs)} chains on {min(workers, len(jobs))} worker(s)", flush=True)
    rows = []
    if workers <= 1 or len(jobs) == 1:
        for j in jobs:
            rows += run_chain(j)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            for r in ex.map(run_chain, jobs):
                rows += r
    new = pd.DataFrame(rows)
    path = dp.TABLES / f"cycle_sweep_{name}.csv"
    if path.exists():                                           # merge: replace rows with the same strategy and value
        old = pd.read_csv(path)
        old["strategy"] = old["strategy"].replace(ALIAS)
        old = old[old["strategy"].isin(STYLE)]                  # drop strategies no longer kept
        key = set(zip(new["strategy"], new["x"].round(6)))
        old = old[[(s, round(v, 6)) not in key for s, v in zip(old["strategy"], old["x"])]]
        new = pd.concat([old, new], ignore_index=True)
    df = new.sort_values(["strategy", "x"])
    df.round(5).to_csv(path, index=False, encoding="utf-8-sig")
    return df


def figure(name, df):
    sw = SWEEPS[name]
    ok = df[df["converged"].astype(bool)]
    panels = [("W_net after aux (MW)", "Net power after auxiliaries (MW)"), ("eta (%)", "Cycle efficiency (%)"), ("T7 (C)", "Turbine inlet T7 (°C)"),
              ("T1 (C)", "Compressor inlet T1 (°C)"), ("m (kg/s)", "CO$_2$ flow (kg/s)"), ("x_rc", "Recompression fraction x"),
              ("p2 (MPa)", "Main compressor outlet p2 (MPa)"), (None, "Fan control (dotted line = assumed minimum 0.3)" if name == "wet_bulb" else "Gas bypass and stack temperature")]
    fig, ax = plt.subplots(2, 4, figsize=(21, 9.2))
    for a, (col, lab) in zip(ax.ravel(), panels):
        for sname, (c, mk, ls) in STYLE.items():
            d = ok[ok["strategy"] == sname]
            if col is None or len(d) == 0:
                continue
            a.plot(d["x"], d[col], color=c, marker=mk, ls=ls, ms=5, lw=1.8, label=sname)
        a.axvline(sw["design"], color=GREY, lw=0.8, ls="--")
        a.set_xlabel(sw["label"]); a.set_title(lab, fontsize=10); a.grid(alpha=0.3)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    a = ax[1, 3]
    a2 = a.twinx()
    if name == "wet_bulb":
        d = ok[ok["strategy"] == FAN]
        a.plot(d["x"], d["r_cool"], color=BLUE, marker="D", ms=5, label="fan air-flow fraction (left)")
        a2.plot(d["x"], d["W_aux (kW)"], color=ORANGE, marker="s", ls="--", ms=5, label="auxiliary power, pump + fan (right)")
        a.set_ylabel("fan air flow / design"); a2.set_ylabel("auxiliary power (kW)")
        a.axhline(0.3, color=GREY, lw=0.8, ls=":")
    else:                                                       # heat-source sweeps: gas bypass and stack temperature
        for sname, (c, mk, ls) in STYLE.items():
            d = ok[ok["strategy"] == sname]
            if len(d) == 0:
                continue
            if sname == BYP:
                a.plot(d["x"], d["bypass"] * 100, color=c, marker=mk, ms=5, ls="-", label="gas bypass (left)")
            a2.plot(d["x"], d["stack (C)"], color=c, marker=mk, ms=4, ls="--", lw=1.2, label=f"stack temperature, {sname} (right)")
        a.set_ylabel("gas bypass (% of gas flow)"); a2.set_ylabel("stack temperature (°C)")
    a2.spines["top"].set_visible(False)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8)
    ax[1, 2].axhline(dp.P_MAX / 1e6, color=ORANGE, lw=0.8, ls=":")
    if name != "wet_bulb":
        ax[0, 2].axhline(550.0, color=ORANGE, lw=0.8, ls=":")           # T7 target
    ax[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"Off-design cycle, sweep of {sw['title']}: control strategies (dashed vertical line = design)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(dp.FIGURES / f"cycle_sweep_{name}.png", dpi=170)
    plt.close(fig)
    print(f"Saved: {dp.TABLES / f'cycle_sweep_{name}.csv'} and {dp.FIGURES / f'cycle_sweep_{name}.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="wet_bulb", choices=["wet_bulb", "gas_T", "gas_flow", "all"])
    ap.add_argument("--strategies", default="all", help='comma-separated subset, e.g. "fixed,fan only (T1 held)" (default all)')
    ap.add_argument("--values", default=None, help="comma-separated sweep values to run (default: the full list)")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--split", action="store_true", help="one chain per value (maximum parallelism; each point starts from the design guess)")
    ap.add_argument("--xmin", type=float, default=None, help="figure only: lowest sweep value shown")
    ap.add_argument("--xmax", type=float, default=None, help="figure only: highest sweep value shown (e.g. 20 for the cold stage)")
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    for nm in (["wet_bulb", "gas_T", "gas_flow"] if a.sweep == "all" else [a.sweep]):
        print(f"\n=== sweep {nm} ===", flush=True)
        if a.figure_only:
            df = pd.read_csv(dp.TABLES / f"cycle_sweep_{nm}.csv")
            df["strategy"] = df["strategy"].replace(ALIAS)
            df = df[df["strategy"].isin(STYLE)]
        else:
            values = [float(v) for v in a.values.split(",")] if a.values else SWEEPS[nm]["values"]
            strategies = ([t.strip() for t in a.strategies.split(",")] if a.strategies != "all" else ["fixed", FAN] if nm == "wet_bulb" else ["fixed", BYP])
            df = run_sweep(nm, strategies, values, a.workers, a.split)
        if a.xmin is not None:
            df = df[df["x"] >= a.xmin]
        if a.xmax is not None:
            df = df[df["x"] <= a.xmax]
        figure(nm, df)
    print(f"\nTotal time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
