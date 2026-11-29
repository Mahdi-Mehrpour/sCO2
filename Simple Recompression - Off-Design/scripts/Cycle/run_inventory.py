"""Inventory (compressor inlet pressure p1) study on warm days: how much does raising p1 help when T1 cannot be held at 32 C?

Setting: wet-bulb above design, cooler at its maximum capacity (water and tower air at 1.3 x design, flow factor fixed),
no gas bypass, main compressor at design speed, gas at design. T1 floats (it is whatever the cooler can reach).
p1 is raised stepwise (more CO2 in the loop); p2 follows. Points above the 25 MPa limit are flagged, not corrected.
Output: tables/cycle_inventory_warm.csv and figures/cycle_inventory_warm.png (separate from the wet-bulb sweep files).
Run from the repository folder:
  python "Simple Recompression - Off-Design/scripts/Cycle/run_inventory.py" --workers 4
  inventory controller (p1 chosen so that the CO2 mass flow stays at design): add --hold-m  (writes cycle_inventory_holdm_warm.csv / .png);
    add --target p2 to hold p2 = 25 MPa instead of the mass flow (tag _holdp2 in the file names);
    with --r-cool 1.0 --cool-mode fan the cooler stays at design flow (tag _fan1 in the file names)
  optional: --wb 25,28,30   --p1 7.7,8.2,8.7,9.2 (MPa)   --figure-only
Results are merged into the CSV (rows with the same wet-bulb and p1 are replaced)."""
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
import pandas as pd
from CoolProp.CoolProp import PropsSI

import design_point as dp
from cycle_offdesign import OffDesignCycle, K

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.unicode_minus": False})
COLORS = {20: "#888888", 25: "#2a78d6", 28: "#1baf7a", 30: "#eb6834"}
R_MAX = 1.3                                                     # cooler at maximum: water and tower air at 1.3 x design
_W = {}


def _setup():
    if not _W:
        res, hs, x = dp.load_design()
        _W["cyc"] = OffDesignCycle(dp, res, hs, x)
    return _W["cyc"]


def make_row(wb, p1, s, t_s):
    rho1 = PropsSI("D", "T", s["T1"], "P", p1 * 1e6, "CO2")
    return {"T_wb (C)": wb, "p1 (MPa)": p1, "converged": s["converged"], "residual": s["max_residual"], "evals": s["n_eval_total"],
            "time (s)": t_s, "T1 (C)": s["T1"] - K, "rho1 (kg/m3)": rho1, "m (kg/s)": s["m"], "x_rc": s["x"],
            "p2 (MPa)": s["p2"] / 1e6, "T7 (C)": s["T7"] - K, "W_net (MW)": s["W_net"] / 1e6, "W_aux (kW)": s["W_aux"] / 1e3,
            "W_net after aux (MW)": s["W_net_after_aux"] / 1e6, "Q_heater (MW)": s["Q_heater"] / 1e6, "eta (%)": s["eta_cycle"] * 100,
            "cooler duty (MW)": s["cool"]["Q"] / 1e6, "cooler approach (K)": s["cool"]["approach"], "cooler min dT (K)": s["cool"]["min_dT"],
            "p2 above 25 MPa": s["p2"] > dp.P_MAX + 1e3, "flags": ";".join(k for k, v in s["flags"].items() if v)}


def run_hold_m(job):
    """Inventory controller: find p1 so that the CO2 mass flow equals its design value (target 'm') or p2 equals 25 MPa (target 'p2'), secant on p1."""
    wb, p1a, p1b, r_cool, mode, target = job                           # p1a: first trial (the 'design p1' reference when it equals 7.7 MPa), p1b: second trial
    cyc = _setup()
    m_des = float(cyc.u0[0])
    pts, guess, rows = [], cyc.u0, []
    t_start = time.time()
    p1 = p1a
    for it in range(8):
        t0 = time.time()
        s = cyc.solve(T_wb=wb, p1=p1 * 1e6, r_cool=r_cool, cool_mode=mode, guess=guess)
        if not s["converged"]:
            print(f"  wb {wb} p1 {p1:.3f} not converged", flush=True)
            break
        guess = s["u"][:7]
        pts.append((p1, (s["m"] - m_des) if target == "m" else (s["p2"] - dp.P_MAX) / 1e6))     # residual: kg/s, or MPa
        row = make_row(wb, p1, s, time.time() - t0)
        rows.append(row)
        print(f"  wb {wb:>4} iter {it} p1 {p1:6.3f} m {s['m']:6.2f} (design {m_des:.2f}) p2 {row['p2 (MPa)']:5.2f} T1 {row['T1 (C)']:5.2f} T7 {row['T7 (C)']:6.1f} "
              f"net {row['W_net after aux (MW)']:5.2f}", flush=True)
        if abs(pts[-1][1]) < (0.05 if target == "m" else 0.01):
            break
        if len(pts) == 1:
            p1 = p1b
        else:
            (pa, fa), (pb, fb) = pts[-2], pts[-1]
            p1 = pb - fb * (pb - pa) / (fb - fa) if fb != fa else pb
    if not rows:
        return []
    first = dict(rows[0], case="design p1")
    last = dict(rows[-1], case="inventory control")
    return [first, last]


def run_chain(job):
    wb, p1_list = job                                           # p1 in MPa, ascending: each point starts from the previous solution
    cyc = _setup()
    rows, guess = [], cyc.u0
    for p1 in p1_list:
        t0 = time.time()
        try:
            s = cyc.solve(T_wb=wb, p1=p1 * 1e6, r_cool=R_MAX, cool_mode="both", guess=guess)
        except Exception as err:
            print(f"  wb {wb} p1 {p1} failed: {err}", flush=True)
            rows.append({"T_wb (C)": wb, "p1 (MPa)": p1, "converged": False})
            continue
        if s["converged"]:
            guess = s["u"][:7]
        rho1 = PropsSI("D", "T", s["T1"], "P", p1 * 1e6, "CO2")
        row = {"T_wb (C)": wb, "p1 (MPa)": p1, "converged": s["converged"], "residual": s["max_residual"], "evals": s["n_eval_total"],
               "time (s)": time.time() - t0, "T1 (C)": s["T1"] - K, "rho1 (kg/m3)": rho1, "m (kg/s)": s["m"], "x_rc": s["x"],
               "p2 (MPa)": s["p2"] / 1e6, "T7 (C)": s["T7"] - K, "W_net (MW)": s["W_net"] / 1e6, "W_aux (kW)": s["W_aux"] / 1e3,
               "W_net after aux (MW)": s["W_net_after_aux"] / 1e6, "Q_heater (MW)": s["Q_heater"] / 1e6, "eta (%)": s["eta_cycle"] * 100,
               "cooler duty (MW)": s["cool"]["Q"] / 1e6, "cooler approach (K)": s["cool"]["approach"], "cooler min dT (K)": s["cool"]["min_dT"],
               "p2 above 25 MPa": s["p2"] > dp.P_MAX + 1e3, "flags": ";".join(k for k, v in s["flags"].items() if v)}
        rows.append(row)
        print(f"  wb {wb:>4} p1 {p1:4.1f} conv {s['converged']!s:5} res {s['max_residual']:.0e} {s['n_eval_total']:3d} evals {row['time (s)']:4.0f} s | "
              f"T1 {row['T1 (C)']:5.2f} rho1 {rho1:5.1f} m {s['m']:6.2f} p2 {row['p2 (MPa)']:5.2f} T7 {row['T7 (C)']:6.1f} "
              f"net {row['W_net after aux (MW)']:5.2f} eta {row['eta (%)']:5.2f} cooler {row['cooler duty (MW)']:5.2f} MW {row['flags']}", flush=True)
    return rows


def figure(df):
    ok = df[df["converged"].astype(bool)]
    panels = [("W_net after aux (MW)", "Net power after auxiliaries (MW)"), ("eta (%)", "Cycle efficiency (%)"), ("T1 (C)", "Compressor inlet T1 (°C)"),
              ("rho1 (kg/m3)", "Compressor inlet density (kg/m$^3$)"), ("m (kg/s)", "CO$_2$ flow (kg/s)"), ("p2 (MPa)", "Main compressor outlet p2 (MPa)"),
              ("T7 (C)", "Turbine inlet T7 (°C)"), ("cooler duty (MW)", "Cooler duty (MW)")]
    fig, ax = plt.subplots(2, 4, figsize=(21, 9.2))
    for a, (col, lab) in zip(ax.ravel(), panels):
        for wb, c in COLORS.items():
            d = ok[ok["T_wb (C)"] == wb].sort_values("p1 (MPa)")
            if len(d):
                a.plot(d["p1 (MPa)"], d[col], color=c, marker="o", ms=5, lw=1.8, label=f"wet-bulb {wb:g} °C")
        a.set_xlabel("Compressor inlet pressure p1 (MPa)"); a.set_title(lab, fontsize=10); a.grid(alpha=0.3)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    ax[1, 1].axhline(dp.P_MAX / 1e6, color="#eb6834", lw=0.8, ls=":")
    ax[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("Inventory study: compressor inlet pressure p1 on warm days (cooler at maximum capacity, T1 floating, gas at design)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(dp.FIGURES / "cycle_inventory_warm.png", dpi=170)
    plt.close(fig)
    print(f"Saved: {dp.TABLES / 'cycle_inventory_warm.csv'} and {dp.FIGURES / 'cycle_inventory_warm.png'}")


def main_hold_m(a):
    t0 = time.time()
    tag = ("" if (a.r_cool == R_MAX and a.cool_mode == "both") else f"_{a.cool_mode}{a.r_cool:g}") + ("_holdp2" if a.target == "p2" else "")
    path = dp.TABLES / f"cycle_inventory_holdm_warm{tag}.csv"
    wbs = [float(v) for v in a.wb.split(",")]
    if not a.figure_only:
        jobs = [(wb, a.p1a, a.p1b, a.r_cool, a.cool_mode, a.target) for wb in wbs]
        rows = []
        with ProcessPoolExecutor(max_workers=min(a.workers, len(jobs))) as ex:
            for r in ex.map(run_hold_m, jobs):
                rows += r
        new = pd.DataFrame(rows)
        if path.exists():
            old = pd.read_csv(path)
            if "case" not in old:
                old["case"] = "inventory control"
            key = set(zip(new["T_wb (C)"].round(6), new["case"]))
            old = old[[(w, c) not in key for w, c in zip(old["T_wb (C)"].round(6), old["case"])]]
            new = pd.concat([old, new], ignore_index=True)
        new.sort_values(["case", "T_wb (C)"]).round(5).to_csv(path, index=False, encoding="utf-8-sig")
    both = pd.read_csv(path)
    if "case" not in both:
        both["case"] = "inventory control"
    df = both[both["case"] == "inventory control"]
    ref = both[(both["case"] == "design p1") & ((both["p1 (MPa)"] - 7.7).abs() < 0.01)]      # reference only where the first trial was p1 = 7.7 MPa
    panels = [("p1 (MPa)", "Compressor inlet pressure p1 (MPa)"), ("T1 (C)", "Compressor inlet T1 (°C)"), ("m (kg/s)", "CO$_2$ flow (kg/s)"),
              ("p2 (MPa)", "Main compressor outlet p2 (MPa)"), ("T7 (C)", "Turbine inlet T7 (°C)"), ("W_net after aux (MW)", "Net power after auxiliaries (MW)"),
              ("eta (%)", "Cycle efficiency (%)"), ("cooler duty (MW)", "Cooler duty (MW)")]
    fig, ax = plt.subplots(2, 4, figsize=(21, 9.2))
    for a_, (col, lab) in zip(ax.ravel(), panels):
        d = df.sort_values("T_wb (C)")
        a_.plot(d["T_wb (C)"], d[col], color="#2a78d6", marker="D", ms=5, lw=1.8, label="p1 chosen: " + ("CO$_2$ flow at design" if a.target == "m" else "p2 = 25 MPa"))
        if len(ref) and col != "p1 (MPa)":
            r0 = ref[ref["converged"]].sort_values("T_wb (C)")
            a_.plot(r0["T_wb (C)"], r0[col], color="#888888", marker="o", ls=":", ms=5, label="p1 = 7.7 MPa (no inventory control)")
        a_.set_xlabel("Wet-bulb temperature (°C)"); a_.set_title(lab, fontsize=10); a_.grid(alpha=0.3)
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    ax[1, 0].axhline(dp.P_MAX / 1e6, color="#eb6834", lw=0.8, ls=":")
    ax[0, 0].legend(frameon=False, fontsize=9)
    cool_txt = ("cooler at maximum: water and air 1.3 x design" if tag == "" else f"cooler setting {a.cool_mode}, factor {a.r_cool:g} x design")
    goal = "the CO$_2$ mass flow stays at its design value" if a.target == "m" else "the main compressor outlet pressure p2 stays at 25 MPa"
    fig.suptitle(f"Inventory controller on warm days: p1 set so that {goal} ({cool_txt}, gas at design)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(dp.FIGURES / f"cycle_inventory_holdm_warm{tag}.png", dpi=170)
    plt.close(fig)
    print(f"Saved: {path} and {dp.FIGURES / f'cycle_inventory_holdm_warm{tag}.png'}\nTotal time {time.time() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wb", default="25,28,30", help="wet-bulb temperatures (C)")
    ap.add_argument("--p1", default="7.7,8.2,8.7,9.2", help="compressor inlet pressures (MPa)")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--r-cool", type=float, default=R_MAX, help="cooler capacity factor with --hold-m (default 1.3 = maximum; 1.0 = design flow)")
    ap.add_argument("--cool-mode", default="both", choices=["both", "fan"], help="both = water and air scaled together, fan = fan only (water at design)")
    ap.add_argument("--p1a", type=float, default=7.7, help="--hold-m: first trial p1 (MPa); it is also the reference case, so keep 7.7 unless a start fails")
    ap.add_argument("--p1b", type=float, default=8.2, help="--hold-m: second trial p1 (MPa)")
    ap.add_argument("--target", default="m", choices=["m", "p2"], help="--hold-m: what the inventory controller holds: m = CO2 mass flow at design, p2 = main compressor outlet pressure at 25 MPa")
    ap.add_argument("--hold-m", action="store_true", help="inventory controller: p1 chosen so that the CO2 mass flow equals the design value")
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    if a.hold_m:
        main_hold_m(a)
        return
    path = dp.TABLES / "cycle_inventory_warm.csv"
    t0 = time.time()
    if not a.figure_only:
        wbs = [float(v) for v in a.wb.split(",")]
        p1s = sorted(float(v) for v in a.p1.split(","))
        jobs = [(wb, p1s) for wb in wbs]
        rows = []
        with ProcessPoolExecutor(max_workers=min(a.workers, len(jobs))) as ex:
            for r in ex.map(run_chain, jobs):
                rows += r
        new = pd.DataFrame(rows)
        if path.exists():
            old = pd.read_csv(path)
            key = set(zip(new["T_wb (C)"].round(6), new["p1 (MPa)"].round(6)))
            old = old[[(w, p) not in key for w, p in zip(old["T_wb (C)"].round(6), old["p1 (MPa)"].round(6))]]
            new = pd.concat([old, new], ignore_index=True)
        new.sort_values(["T_wb (C)", "p1 (MPa)"]).round(5).to_csv(path, index=False, encoding="utf-8-sig")
    figure(pd.read_csv(path))
    print(f"\nTotal time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
