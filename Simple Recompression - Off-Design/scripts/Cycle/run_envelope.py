"""Operating envelope for a deteriorating heat source: gas inlet temperature AND gas flow both below design, no control.

Setting: wet bulb at design, no control of any kind (fan and water at design, compressors at design speed, p1 at design, no gas bypass).
One chain per gas flow (design flow downwards); inside a chain the gas temperature is stepped down from the first value, every point
starting from the previous solution (a failed point is retried from the design guess). The chains run in parallel.
Every point is judged with the indicators and the PROVISIONAL limits of run_gas_T_limits.py (LIMITS and the model flags) and put in
one of three states (provisional rules, to be agreed):
  A  normal      : converged, no flag, no limit reached
  B  degraded    : converged, net power after auxiliaries >= 0, at least one limit reached (turbine efficiency, heater minimum dT,
                   generator load, ...)
  C  idle region : not converged, or net power after auxiliaries < 0, or a compressor surge / outside-map flag
Output: tables/cycle_envelope_noctl.csv (rows are merged, runs accumulate; every indicator of run_gas_T_limits.py plus 'flow', 'state',
'limits tripped') and figures/cycle_envelope_noctl.png (refreshed on every run). A matrix of net power and state is printed.
Run from the repository folder:
  python "Simple Recompression - Off-Design/scripts/Cycle/run_envelope.py"
  optional: --temps 684.54,650,600,550,500,450,400,350   --flows 1.0,0.9,0.8,0.7,0.6,0.5,0.4,0.3   --workers 4   --figure-only"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import run_gas_T_limits as lim

K = 273.15
BLUE, ORANGE, GREY, RED = "#2a78d6", "#eb6834", "#888888", "#cc3333"
HARD_FLAGS = ["MC surge", "RC surge", "MC outside map", "RC outside map"]           # a compressor flag puts the point in state C
ROOT = HERE.parent.parent
CSV, PNG = ROOT / "tables" / "cycle_envelope_noctl.csv", ROOT / "figures" / "cycle_envelope_noctl.png"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.unicode_minus": False})


def classify(r):
    if not r["converged"] or r["W_net after aux (MW)"] < 0.0 or any(r.get(k, 0) for k in HARD_FLAGS):
        return "C"
    return "B" if lim.violated(r) else "A"


def run_chain(flow, temps):
    """One gas flow, gas temperature stepped down. Returns (flow, list of result dictionaries)."""
    import design_point as dp
    from cycle_offdesign import OffDesignCycle
    res, hs, x = dp.load_design()
    cyc = OffDesignCycle(dp, res, hs, x)
    guess, rows, fails = cyc.u0, [], 0
    for T in temps:
        s = None
        for g in (guess, cyc.u0):                                       # continuation first, design guess as the second try
            try:
                s = cyc.solve(T_gas=T + K, m_gas=flow * cyc.m_gas_des, guess=g)
            except Exception:
                s = None
                continue
            if s["converged"]:
                break
        if s is None:
            fails += 1
        else:
            r = lim.record(T, s)
            r["flow"] = flow
            r["state"] = classify(r)
            r["limits tripped"] = "; ".join(lim.violated(r))
            rows.append(r)
            if s["converged"]:
                guess, fails = s["u"][:7], 0
            else:
                fails += 1
        if fails >= 2:
            break
    return flow, rows


def matrices(df):
    d = df.copy()
    T = sorted(d["T_gas (C)"].unique())
    F = sorted(d["flow"].unique())
    def grid(col):
        z = np.full((len(F), len(T)), np.nan)
        for _, r in d.iterrows():
            z[F.index(r["flow"]), T.index(r["T_gas (C)"])] = r[col] if (r["converged"] or col == "state_num") else np.nan
        return z
    d["state_num"] = d["state"].map({"A": 0, "B": 1, "C": 2})
    return np.array(T), np.array(F), grid, d


def summary(df):
    T, F, grid, d = matrices(df)
    net = grid("W_net after aux (MW)")
    print("\nNet power after auxiliaries (MW) and state (A normal, B degraded, C idle region); rows = gas flow / design, columns = gas T (C)")
    print("  flow \\ T " + "".join(f"{t:>9.0f}" for t in T[::-1]))
    for i in range(len(F) - 1, -1, -1):
        cells = []
        for j in range(len(T) - 1, -1, -1):
            sub = d[(d["flow"] == F[i]) & (d["T_gas (C)"] == T[j])]
            cells.append(f"{net[i, j]:6.2f} {sub['state'].iloc[0]}" if len(sub) and not np.isnan(net[i, j]) else "   n/c  ")
        print(f"  {F[i]:7.2f}  " + "".join(f"{c:>9s}" for c in cells))
    print("\nFirst-limit boundary by flow (highest gas T at which each state C or B starts, interpolation not applied):")
    for f in F[::-1]:
        g = d[d["flow"] == f].sort_values("T_gas (C)", ascending=False)
        b = g[g["state"] != "A"]["T_gas (C)"].max() if (g["state"] != "A").any() else np.nan
        c = g[g["state"] == "C"]["T_gas (C)"].max() if (g["state"] == "C").any() else np.nan
        print(f"  flow {f:4.2f}: first B/C point {b:6.1f} C; first C point {c:6.1f} C")


def figure(df):
    T, F, grid, d = matrices(df)
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.2))
    def panel(a, z, title, cmap, levels=None, lab=None, line=None, line_col=RED):
        m = a.pcolormesh(T, F, np.ma.masked_invalid(z), cmap=cmap, shading="nearest")
        cb = fig.colorbar(m, ax=a)
        cb.set_label(lab)
        if line is not None and np.isfinite(z).sum() > 3:
            try:
                cs = a.contour(T, F, np.ma.masked_invalid(z), levels=[line], colors=line_col, linewidths=1.4)
                a.clabel(cs, fmt=f"{line:g}", fontsize=8)
            except Exception:
                pass
        a.set_title(title, fontsize=10.5)
        a.set_xlabel("Gas inlet temperature (°C)")
        a.set_ylabel("Gas flow / design")
        a.invert_xaxis()
    panel(ax[0, 0], grid("W_net after aux (MW)"), "Net power after auxiliaries", "Blues", lab="MW", line=0.0)
    st = grid("state_num")
    a = ax[0, 1]
    a.pcolormesh(T, F, np.ma.masked_invalid(st), cmap=ListedColormap([BLUE, ORANGE, GREY]), vmin=-0.5, vmax=2.5, shading="nearest")
    for _, r in d.iterrows():
        a.text(r["T_gas (C)"], r["flow"], r["state"], ha="center", va="center", fontsize=9, color="white" if r["state"] != "B" else "black")
    a.legend(handles=[Patch(color=BLUE, label="A normal"), Patch(color=ORANGE, label="B degraded"), Patch(color=GREY, label="C idle region")],
             loc="lower left", fontsize=8, frameon=True, framealpha=0.9)
    a.set_title("Operating state (provisional rules)", fontsize=10.5)
    a.set_xlabel("Gas inlet temperature (°C)")
    a.set_ylabel("Gas flow / design")
    a.invert_xaxis()
    panel(ax[1, 0], grid("TUR_eta"), "Turbine isentropic efficiency (line: 0.80)", "Blues", lab="-", line=0.80)
    panel(ax[1, 1], grid("heater min dT (K)"), "Heater minimum ΔT (line: 10 K)", "Blues", lab="K", line=10.0)
    fig.suptitle("Gas temperature and gas flow below design, no control (wet bulb 20 °C, p1 7.7 MPa, compressors at design speed)", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(PNG, dpi=190)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--temps", default="684.54,650,600,550,500,450,400,350")
    ap.add_argument("--flows", default="1.0,0.9,0.8,0.7,0.6,0.5,0.4,0.3")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    old = pd.read_csv(CSV) if CSV.exists() else pd.DataFrame()
    if not a.figure_only:
        temps = [float(v) for v in a.temps.split(",")]
        flows = [float(v) for v in a.flows.split(",")]
        t0 = time.time()
        rows = []
        print(f"  {len(flows)} chains of {len(temps)} points on {a.workers} worker(s)", flush=True)
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(run_chain, f, temps) for f in flows]
            for fu in as_completed(futs):
                f, rr = fu.result()
                rows += rr
                n_ok = sum(1 for r in rr if r["converged"])
                print(f"  flow {f:4.2f}: {n_ok} of {len(temps)} points converged, states " + "".join(r["state"] for r in rr)
                      + f"  [{time.time() - t0:.0f} s]", flush=True)
        new = pd.DataFrame(rows)
        df = pd.concat([old, new], ignore_index=True) if len(old) else new
        df = df.drop_duplicates(["T_gas (C)", "flow"], keep="last").sort_values(["flow", "T_gas (C)"], ascending=[False, False])
        df.to_csv(CSV, index=False)
        print(f"\nsolved in {time.time() - t0:.0f} s")
    else:
        df = old
    if not len(df):
        print("no data yet")
        return
    summary(df)
    figure(df)
    print(f"\nwrote {CSV}\nwrote {PNG}")


if __name__ == "__main__":
    main()
