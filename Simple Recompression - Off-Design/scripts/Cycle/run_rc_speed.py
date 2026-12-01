"""Recompressor drive: fixed speed (on the turbine shaft) against free speed (separate motor + VFD).

Fixed speed : N_rc = 1.0 (design speed), the recompression fraction x floats (as in all sweeps so far).
Free speed  : x is held at its design value and the recompressor speed N_rc floats (cycle_offdesign.solve(hold_x=...)).
Both use the same control strategy as the existing sweeps: gas T and gas flow with the gas bypass holding T7 (active only above design),
wet bulb with the tower fan holding T1. The comparison shows how far the free speed moves from 1.0 (criterion for a shared shaft: within
about +-5 %) and how much net power the fixed speed costs (or gains).
Output: tables/cycle_rc_speed.csv (rows are merged, runs accumulate) and figures/cycle_rc_speed.png (refreshed on every run).
Run from the repository folder:
  python "Simple Recompression - Off-Design/scripts/Cycle/run_rc_speed.py"
  optional: --sweeps gas_T,wet_bulb   --values 450,550     --figure-only"""
import argparse
import sys
import time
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
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#888888"
FIXED, FREE = "fixed speed (N_rc = 1)", "free speed (x held)"
SWEEPS = {
    "gas_T": dict(values=[450, 550, 650, 685, 750, 850], design=684.54, label="Gas inlet temperature (°C)", hold="T7"),
    "gas_flow": dict(values=[0.5, 0.7, 0.85, 1.0, 1.15, 1.3], design=1.0, label="Gas flow / design", hold="T7"),
    "wet_bulb": dict(values=[10, 15, 20, 25, 28, 30], design=20, label="Wet-bulb temperature (°C)", hold="T1"),
}
CSV, PNG = dp.TABLES / "cycle_rc_speed.csv", dp.FIGURES / "cycle_rc_speed.png"


def kwargs(sweep, v, cyc, t7, t1):
    pt = {"T_gas": v + K} if sweep == "gas_T" else {"m_gas": v * cyc.m_gas_des} if sweep == "gas_flow" else {"T_wb": v}
    ctrl = {"hold_T7": t7} if SWEEPS[sweep]["hold"] == "T7" else {"hold_T1": t1, "cool_mode": "fan"}
    return pt, ctrl


def record(sweep, v, mode, s):
    row = {"sweep": sweep, "x": v, "mode": mode, "converged": bool(s and s["converged"])}
    if s and s["converged"]:
        row.update({"N_rc": s["N_rc"], "x_rc": s["x"], "m (kg/s)": s["m"],
                    "W_net (MW)": s["W_net"] / 1e6, "W_net after aux (MW)": s["W_net_after_aux"] / 1e6, "W_RC (MW)": s["W_rc"] / 1e6,
                    "eta (%)": s["eta_cycle"] * 100, "T1 (C)": s["T1"] - K, "T7 (C)": s["T7"] - K, "p2 (MPa)": s["p2"] / 1e6,
                    "bypass": s["bypass"], "RC eta": s["rcp"]["eta"], "flags": ";".join(k for k, f in s["flags"].items() if f)})
    return row


def run(sweeps, only):
    res, hs, x0 = dp.load_design()
    cyc = OffDesignCycle(dp, res, hs, x0)
    t7, t1 = res["states"][7]["T"], res["states"][1]["T"]
    rows = []
    for sw in sweeps:
        cfg = SWEEPS[sw]
        vals = only or cfg["values"]
        order = sorted(vals, key=lambda v: abs(v - cfg["design"]))               # continuation outwards from the design point
        for mode in (FIXED, FREE):
            cyc.last_u = cyc.u0.copy()
            solved = {}
            for v in order:
                pt, ctrl = kwargs(sw, v, cyc, t7, t1)
                if mode == FREE:
                    ctrl["hold_x"] = x0
                near = min(solved, key=lambda w: abs(w - v)) if solved else None
                t0 = time.time()
                s = cyc.solve(guess=solved[near] if near is not None else None, **pt, **ctrl)
                if s["converged"]:
                    solved[v] = s["u"][:7]
                r = record(sw, v, mode, s)
                rows.append(r)
                print(f"  {sw:8s} {v:8.2f} {mode:24s} {'ok ' if r['converged'] else 'FAIL'} "
                      + (f"N_rc {r['N_rc']:.3f}  x {r['x_rc']:.3f}  W_net {r['W_net (MW)']:.3f} MW  flags: {r['flags'] or '-'}" if r["converged"] else "")
                      + f"  [{time.time() - t0:.0f} s]", flush=True)
    new = pd.DataFrame(rows)
    old = pd.read_csv(CSV) if CSV.exists() else pd.DataFrame()
    df = pd.concat([old, new], ignore_index=True).drop_duplicates(["sweep", "x", "mode"], keep="last")
    df = df.sort_values(["sweep", "mode", "x"])
    df.to_csv(CSV, index=False)
    return df


def summary(df):
    print("\nSummary (free speed against fixed speed)")
    for sw, g in df.groupby("sweep"):
        a = g[g["mode"] == FIXED].set_index("x")
        b = g[g["mode"] == FREE].set_index("x")
        ok = [v for v in a.index if v in b.index and a.loc[v, "converged"] and b.loc[v, "converged"]]
        if not ok:
            continue
        dW = [(a.loc[v, "W_net (MW)"] - b.loc[v, "W_net (MW)"]) / b.loc[v, "W_net (MW)"] * 100 for v in ok]
        n = b.loc[ok, "N_rc"]
        print(f"  {sw:9s}: free-speed N_rc {n.min():.3f}-{n.max():.3f}; net power of the fixed speed relative to free speed {min(dW):+.2f} to {max(dW):+.2f} %")


def figure(df):
    sweeps = [s for s in SWEEPS if s in set(df["sweep"])]
    fig, ax = plt.subplots(2, len(sweeps), figsize=(4.6 * len(sweeps), 6.4), squeeze=False)
    for j, sw in enumerate(sweeps):
        g = df[(df["sweep"] == sw) & df["converged"]]
        a, b = g[g["mode"] == FIXED].set_index("x"), g[g["mode"] == FREE].set_index("x")
        ax[0, j].axhspan(0.95, 1.05, color=GREY, alpha=0.15, lw=0)
        ax[0, j].plot(b.index, b["N_rc"], "-o", color=BLUE, label="free speed: N_rc needed (x held)")
        ax[0, j].axhline(1.0, color=GREY, ls=":", lw=1)
        ax[0, j].set_ylabel(r"$N_{rc}/N_{rc,des}$"), ax[0, j].set_title(sw.replace("_", " "), fontsize=11)
        ax[0, j].legend(fontsize=8, frameon=False)
        ax[1, j].plot(a.index, a["x_rc"], "-s", color=ORANGE, label="fixed speed: x")
        ax[1, j].axhline(float(b["x_rc"].iloc[0]) if len(b) else 0.27, color=BLUE, ls="--", lw=1, label="free speed: x held")
        ax[1, j].set_ylabel("Recompression fraction x"), ax[1, j].set_xlabel(SWEEPS[sw]["label"])
        ax1 = ax[1, j].twinx()
        common = [v for v in a.index if v in b.index]
        dW = [(a.loc[v, "W_net (MW)"] - b.loc[v, "W_net (MW)"]) / b.loc[v, "W_net (MW)"] * 100 for v in common]
        ax1.plot(common, dW, "-^", color="#1baf7a", label="net power, fixed vs free (%)")
        ax1.set_ylabel("Net power, fixed vs free (%)")
        h0, l0 = ax[1, j].get_legend_handles_labels()
        h1, l1 = ax1.get_legend_handles_labels()
        ax[1, j].legend(h0 + h1, l0 + l1, fontsize=8, frameon=False, loc="best")
    fig.suptitle("Recompressor drive:\nfixed speed (turbine shaft) against\nfree speed (separate drive)" if len(sweeps) == 1 else "Recompressor drive: fixed speed (turbine shaft) against free speed (separate drive)", fontsize=12)
    fig.tight_layout()
    fig.savefig(PNG, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", default="gas_T,gas_flow,wet_bulb")
    ap.add_argument("--values", default=None, help="comma-separated sweep values (same list for every sweep selected)")
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    if a.figure_only:
        df = pd.read_csv(CSV)
    else:
        df = run(a.sweeps.split(","), [float(v) for v in a.values.split(",")] if a.values else None)
    summary(df)
    figure(df)
    print(f"\nWrote {CSV} and {PNG}")


if __name__ == "__main__":
    main()
