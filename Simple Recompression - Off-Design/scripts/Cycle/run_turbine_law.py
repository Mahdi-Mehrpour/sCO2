"""Turbine flow law: nozzle (Dyreby) against Stodola, in the full off-design cycle.

Both laws reproduce the design point exactly, so the comparison shows only how the choice of swallowing-capacity law moves the
off-design results (net power, efficiency, turbine inlet pressure p7, speed ratio nu). Same control strategy as the other sweeps:
gas T and gas flow with the gas bypass holding T7 (active only above design), wet bulb with the tower fan holding T1;
recompressor on the turbine shaft at design speed (N_rc = 1, x floats).
Output: tables/cycle_turbine_law.csv (rows are merged, runs accumulate) and figures/cycle_turbine_law.png (refreshed on every run).
Run from the repository folder:
  python "Simple Recompression - Off-Design/scripts/Cycle/run_turbine_law.py"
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
import pandas as pd

import design_point as dp
from cycle_offdesign import OffDesignCycle, K

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.unicode_minus": False})
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#888888"
LAWS = {"nozzle": BLUE, "stodola": ORANGE}
NU_RANGE = (0.50, 0.94)                                                            # speed-ratio range covered by the efficiency table
SWEEPS = {
    "gas_T": dict(values=[450, 550, 650, 685, 750, 850], design=684.54, label="Gas inlet temperature (°C)", hold="T7"),
    "gas_flow": dict(values=[0.5, 0.7, 0.85, 1.0, 1.15, 1.3], design=1.0, label="Gas flow / design", hold="T7"),
    "wet_bulb": dict(values=[10, 15, 20, 25, 28, 30], design=20, label="Wet-bulb temperature (°C)", hold="T1"),
}
CSV, PNG = dp.TABLES / "cycle_turbine_law.csv", dp.FIGURES / "cycle_turbine_law.png"


def kwargs(sweep, v, cyc, t7, t1):
    pt = {"T_gas": v + K} if sweep == "gas_T" else {"m_gas": v * cyc.m_gas_des} if sweep == "gas_flow" else {"T_wb": v}
    ctrl = {"hold_T7": t7} if SWEEPS[sweep]["hold"] == "T7" else {"hold_T1": t1, "cool_mode": "fan"}
    return pt, ctrl


def record(sweep, v, law, s):
    row = {"sweep": sweep, "x": v, "law": law, "converged": bool(s and s["converged"])}
    if s and s["converged"]:
        tb = s["tb"]
        row.update({"m (kg/s)": s["m"], "x_rc": s["x"], "W_net (MW)": s["W_net"] / 1e6, "W_net after aux (MW)": s["W_net_after_aux"] / 1e6,
                    "eta (%)": s["eta_cycle"] * 100, "T1 (C)": s["T1"] - K, "T7 (C)": s["T7"] - K, "p2 (MPa)": s["p2"] / 1e6,
                    "p7 (MPa)": s["p7"] / 1e6, "p8 (MPa)": s["p8"] / 1e6, "beta_t": tb["beta"], "nu": tb["nu"], "eta_t": tb["eta"],
                    "bypass": s["bypass"], "flags": ";".join(k for k, f in s["flags"].items() if f)})
    return row


def run(sweeps, only):
    res, hs, x0 = dp.load_design()
    t7, t1 = res["states"][7]["T"], res["states"][1]["T"]
    rows = []
    for law in LAWS:
        cyc = OffDesignCycle(dp, res, hs, x0, turbine_law=law)
        for sw in sweeps:
            cfg = SWEEPS[sw]
            vals = only or cfg["values"]
            order = sorted(vals, key=lambda v: abs(v - cfg["design"]))               # continuation outwards from the design point
            cyc.last_u = cyc.u0.copy()
            solved = {}
            for v in order:
                pt, ctrl = kwargs(sw, v, cyc, t7, t1)
                near = min(solved, key=lambda w: abs(w - v)) if solved else None
                t0 = time.time()
                s = cyc.solve(guess=solved[near] if near is not None else None, **pt, **ctrl)
                if s["converged"]:
                    solved[v] = s["u"][:7]
                r = record(sw, v, law, s)
                rows.append(r)
                print(f"  {sw:8s} {v:8.2f} {law:8s} {'ok ' if r['converged'] else 'FAIL'} "
                      + (f"W_net {r['W_net (MW)']:.3f} MW  p7 {r['p7 (MPa)']:.2f} MPa  nu {r['nu']:.3f}  flags: {r['flags'] or '-'}" if r["converged"] else "")
                      + f"  [{time.time() - t0:.0f} s]", flush=True)
    new = pd.DataFrame(rows)
    old = pd.read_csv(CSV) if CSV.exists() else pd.DataFrame()
    df = pd.concat([old, new], ignore_index=True).drop_duplicates(["sweep", "x", "law"], keep="last")
    df = df.sort_values(["sweep", "law", "x"])
    df.to_csv(CSV, index=False)
    return df


def summary(df):
    print("\nSummary (Stodola against nozzle law)")
    for sw, g in df.groupby("sweep"):
        a = g[(g["law"] == "nozzle") & g["converged"]].set_index("x")
        b = g[(g["law"] == "stodola") & g["converged"]].set_index("x")
        ok = [v for v in a.index if v in b.index]
        if not ok:
            continue
        dW = [(b.loc[v, "W_net after aux (MW)"] - a.loc[v, "W_net after aux (MW)"]) / a.loc[v, "W_net after aux (MW)"] * 100 for v in ok]
        dp7 = [(b.loc[v, "p7 (MPa)"] - a.loc[v, "p7 (MPa)"]) / a.loc[v, "p7 (MPa)"] * 100 for v in ok]
        deta = [b.loc[v, "eta (%)"] - a.loc[v, "eta (%)"] for v in ok]
        print(f"  {sw:9s}: net power after aux {min(dW):+.2f} to {max(dW):+.2f} %; p7 {min(dp7):+.2f} to {max(dp7):+.2f} %; "
              f"cycle efficiency {min(deta):+.2f} to {max(deta):+.2f} points")
    out = df[df["converged"] & ((df["nu"] < NU_RANGE[0]) | (df["nu"] > NU_RANGE[1]))]
    if len(out):
        print("\n  Points with nu outside the efficiency-table range (0.50-0.94):")
        print(out[["sweep", "x", "law", "nu"]].to_string(index=False))


def figure(df):
    sweeps = [s for s in SWEEPS if s in set(df["sweep"])]
    fig, ax = plt.subplots(3, len(sweeps), figsize=(4.6 * len(sweeps), 8.6), squeeze=False)
    for j, sw in enumerate(sweeps):
        for law, col in LAWS.items():
            g = df[(df["sweep"] == sw) & (df["law"] == law) & df["converged"]]
            ls = "-o" if law == "nozzle" else "--s"
            ax[0, j].plot(g["x"], g["W_net after aux (MW)"], ls, color=col, label=law)
            ax[1, j].plot(g["x"], g["p7 (MPa)"], ls, color=col, label=law)
            ax[2, j].plot(g["x"], g["nu"], ls, color=col, label=law)
        ax[2, j].axhspan(*NU_RANGE, color=GREY, alpha=0.15, lw=0)
        ax[0, j].set_title(sw.replace("_", " "), fontsize=11)
        ax[0, j].set_ylabel("Net power after auxiliaries (MW)")
        ax[1, j].set_ylabel("Turbine inlet pressure $p_7$ (MPa)")
        ax[2, j].set_ylabel(r"Turbine speed ratio $\nu$")
        ax[2, j].set_xlabel(SWEEPS[sw]["label"])
        ax[0, j].legend(fontsize=8, frameon=False, title="turbine flow law", title_fontsize=8)
    fig.suptitle("Turbine flow law: nozzle (Dyreby) against Stodola (grey band: efficiency-table range)", fontsize=12)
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
