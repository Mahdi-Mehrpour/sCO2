"""Wet-bulb temperature study (5-35 C), gas at design, cooler never above its design capacity.

Scenarios (one chain each, run in parallel; every point starts from the previous solution, stepping away from the design wet bulb 20 C):
  no control : fan and water at 1.0 x design, p1 at 7.7 MPa (reference), 5-35 C
  fan speed  : T1 held at 32 C by the tower fan (water at design flow), fan factor 0.3-1.0, 5-20 C
  inventory  : cooler at 1.0 x design (fan and water), p1 raised (secant) so that p2 = 25 MPa, 20-35 C
Proposed control = fan speed up to 20 C, inventory control above 20 C (they meet at the design point).
Outputs (new files; the old wet-bulb files are not touched):
  tables/wet_bulb_study.csv          every point of every scenario
  figures/wet_bulb_study.png         net power, efficiency, T1, p1, CO2 flow, auxiliary power with fan factor
  figures/wet_bulb_margins.png       T1 above the pseudo-critical temperature, compressor inlet density, cooler minimum dT, main compressor phi*
Run from the repository folder:
  python "Simple Recompression - Off-Design/scripts/Cycle/run_wet_bulb_study.py"
  optional: --wb 5,7.5,10,12.5,15,17.5,20,22.5,25,27.5,30,32.5,35   --workers 4   --figure-only"""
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

ROOT = HERE.parent.parent
CSV = ROOT / "tables" / "wet_bulb_study.csv"
PNG1, PNG2 = ROOT / "figures" / "wet_bulb_study.png", ROOT / "figures" / "wet_bulb_margins.png"
K = 273.15
P_MAX, T1_HOLD, WB_DES = 25.0e6, 32.0, 20.0
GREY, BLUE, ORANGE = "#888888", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.unicode_minus": False})


def t_pc(p):
    """Pseudo-critical temperature (cp maximum) of CO2 at pressure p (Pa), deg C."""
    from CoolProp.CoolProp import PropsSI
    T = np.linspace(300.0, 345.0, 181)
    cp = [PropsSI("C", "T", t, "P", p, "CO2") for t in T]
    return float(T[int(np.argmax(cp))] - K)


def record(scn, wb, p1, s):
    r = {"scenario": scn, "T_wb (C)": wb, "p1 (MPa)": p1 / 1e6, "converged": bool(s["converged"]), "residual": s["max_residual"]}
    if not s["converged"]:
        return r
    r.update({"T1 (C)": s["T1"] - K, "m (kg/s)": s["m"], "p2 (MPa)": s["p2"] / 1e6, "T7 (C)": s["T7"] - K,
              "W_net after aux (MW)": s["W_net_after_aux"] / 1e6, "W_aux (kW)": s["W_aux"] / 1e3, "eta (%)": s["eta_cycle"] * 100,
              "fan factor": s.get("r_cool", 1.0), "cooler duty (MW)": s["cool"]["Q"] / 1e6, "cooler min dT (K)": s["cool"]["min_dT"],
              "MC phi*": s["mcp"]["phi_star"], "T_pc (C)": t_pc(p1), "at bound": ",".join(s.get("at_bound", [])),
              "flags": ";".join(k for k, v in s["flags"].items() if v)})
    r["T1 - T_pc (K)"] = r["T1 (C)"] - r["T_pc (C)"]
    return r


def run_chain(job):
    """job = (scenario, list of wet-bulb values ordered away from 20 C). Returns the rows."""
    scn, wbs = job
    import design_point as dp
    from cycle_offdesign import OffDesignCycle
    res, hs, x = dp.load_design()
    cyc = OffDesignCycle(dp, res, hs, x)
    guess, rows, p1, r_prev, fails = cyc.u0, [], cyc.p1_des, 1.0, 0
    t0 = time.time()
    for wb in wbs:
        try:
            if scn == "fan speed":
                s = cyc.solve(T_wb=wb, hold_T1=T1_HOLD + K, cool_mode="fan", r_cool=r_prev, guess=guess)
            elif scn == "no control":
                s = cyc.solve(T_wb=wb, guess=guess)
            else:                                                       # inventory: secant on p1 so that p2 = 25 MPa
                pts, s = [], None
                trial = p1
                for it in range(10):
                    s = cyc.solve(T_wb=wb, p1=trial, guess=guess)
                    if not s["converged"]:
                        break
                    pts.append((trial, (s["p2"] - P_MAX) / 1e6))
                    if abs(pts[-1][1]) < 0.01:
                        break
                    if len(pts) == 1:
                        trial = trial + (0.25e6 if pts[-1][1] < 0 else -0.25e6)
                    else:
                        (pa, fa), (pb, fb) = pts[-2], pts[-1]
                        trial = pb - fb * (pb - pa) / (fb - fa) if fb != fa else pb
                    trial = float(min(max(trial, cyc.p1_des), 12.0e6))
                    guess = s["u"][:7]
                p1 = pts[-1][0] if pts else p1
        except Exception as err:
            print(f"  [{scn}] wb {wb}: failed ({err})", flush=True)
            fails += 1
            rows.append({"scenario": scn, "T_wb (C)": wb, "converged": False})
            if fails >= 2:
                break
            continue
        r = record(scn, wb, p1 if scn == "inventory" else cyc.p1_des, s)
        rows.append(r)
        if s["converged"]:
            guess, fails = s["u"][:7], 0
            r_prev = s.get("r_cool", 1.0)
            print(f"  [{scn}] wb {wb:5.1f}: p1 {r['p1 (MPa)']:5.2f} T1 {r['T1 (C)']:5.2f} p2 {r['p2 (MPa)']:5.2f} m {r['m (kg/s)']:5.1f} "
                  f"net {r['W_net after aux (MW)']:5.2f} fan {r['fan factor']:.2f} {r['flags']}  [{time.time() - t0:.0f} s]", flush=True)
        else:
            fails += 1
            print(f"  [{scn}] wb {wb:5.1f}: NOT converged", flush=True)
            if fails >= 2:
                break
    return rows


def add_density(df):
    """Density at the main compressor inlet (kg/m3) from T1 and p1; computed here so that --figure-only works on an existing table."""
    from CoolProp.CoolProp import PropsSI
    df = df.copy()
    df["rho1 (kg/m3)"] = [PropsSI("D", "T", t + K, "P", p * 1e6, "CO2") if ok_ else np.nan
                          for t, p, ok_ in zip(df.get("T1 (C)", np.nan), df.get("p1 (MPa)", np.nan), df["converged"] == True)]  # noqa: E712
    return df


def figures(df):
    df = add_density(df)
    df.to_csv(CSV, index=False)
    ok = df[df["converged"] == True]  # noqa: E712
    def line(a, scn, col, color, lab, wb_min=None, wb_max=None, ls="-", marker="o", ms=4, lw=1.8):
        d = ok[ok["scenario"] == scn].sort_values("T_wb (C)")
        if wb_min is not None:
            d = d[d["T_wb (C)"] >= wb_min]
        if wb_max is not None:
            d = d[d["T_wb (C)"] <= wb_max]
        if len(d):
            a.plot(d["T_wb (C)"], d[col], ls, color=color, marker=marker, ms=ms, lw=lw, label=lab)
    def proposed(a, col, **kw):
        line(a, "fan speed", col, BLUE, "Fan speed, T1 held (5–20 °C)", wb_max=WB_DES, **kw)
        line(a, "inventory", col, ORANGE, "Inventory, p2 held (20–35 °C)", wb_min=WB_DES, **kw)
    def deco(a, title, yl):
        a.axvline(WB_DES, color=GREY, ls="--", lw=0.8)
        a.set_title(title, fontsize=10.5)
        a.set_xlabel("Wet-bulb temperature (°C)")
        a.set_ylabel(yl)
        a.grid(alpha=0.25)
    from matplotlib.lines import Line2D
    def twin_legend(a, left, right):
        """One legend: scenario colours, then the line style of the left-axis (solid) and right-axis (dotted) quantity."""
        h = [Line2D([0], [0], color=GREY, ls="--", marker="o", ms=4, label="No control (cooler at design)"),
             Line2D([0], [0], color=BLUE, marker="o", ms=4, label="Fan speed, T1 held (5–20 °C)"),
             Line2D([0], [0], color=ORANGE, marker="o", ms=4, label="Inventory, p2 held (20–35 °C)"),
             Line2D([0], [0], color="black", ls="-", marker="o", ms=4, label=f"{left} (left axis)"),
             Line2D([0], [0], color="black", ls=":", marker="s", ms=4, mfc="white", label=f"{right} (right axis)")]
        a.legend(handles=h, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    for a, col, t, yl in [(ax[0, 0], "W_net after aux (MW)", "Net power after auxiliaries", "MW"), (ax[0, 1], "eta (%)", "Cycle efficiency", "%"),
                          (ax[0, 2], "T1 (C)", "Main compressor inlet temperature T1", "°C"),
                          (ax[1, 0], "p1 (MPa)", "Main compressor inlet pressure p1", "MPa")]:
        line(a, "no control", col, GREY, "No control (cooler at design)", ls="--")
        proposed(a, col)
        deco(a, t, yl)
    ax[0, 0].legend(fontsize=8)
    a = ax[1, 1]
    line(a, "no control", "m (kg/s)", GREY, "No control", ls="--")
    proposed(a, "m (kg/s)")
    deco(a, "CO$_2$ mass flow", "kg/s")
    a = ax[1, 2]
    line(a, "fan speed", "W_aux (kW)", BLUE, "Auxiliary power, fan speed (left axis)", wb_max=WB_DES)
    line(a, "inventory", "W_aux (kW)", ORANGE, "Auxiliary power, inventory (left axis)", wb_min=WB_DES)
    deco(a, "Auxiliary power (fan + pump) and fan factor", "kW")
    a2 = a.twinx()
    d = ok[ok["scenario"] == "fan speed"].sort_values("T_wb (C)")
    a2.plot(d["T_wb (C)"], d["fan factor"], ":", color=BLUE, lw=1.6, label="Fan factor, air flow / design (right axis)")
    a2.hlines(0.3, 5, 20, color=GREY, ls=":", lw=0.8)
    a2.set_ylim(0, 1.1)
    a2.set_ylabel("Fan factor (minimum 0.3, dotted grey)")
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower right")
    fig.suptitle("Wet-bulb study, gas at design: cooler never above design capacity (water-cooled PCHE, wet tower)", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(PNG1, dpi=190)
    plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(11.5, 8))
    ax = ax.ravel()
    for a, col, t, yl in [(ax[0], "T1 - T_pc (K)", "T1 above the pseudo-critical temperature", "K"),
                          (ax[1], "rho1 (kg/m3)", "CO$_2$ density at the main compressor inlet", "kg/m$^3$"),
                          (ax[2], "cooler min dT (K)", "Cooler minimum ΔT (CO$_2$–water)", "K"),
                          (ax[3], "MC phi*", "Main compressor flow coefficient φ*", "-")]:
        line(a, "no control", col, GREY, "No control", ls="--")
        proposed(a, col)
        deco(a, t, yl)
    ax[0].axhline(0, color="black", lw=0.8)
    ax[0].legend(fontsize=8)
    fig.suptitle("Wet-bulb study: compressor inlet state and margins", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(PNG2, dpi=190)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wb", default="5,7.5,10,12.5,15,17.5,20,22.5,25,27.5,30,32.5,35")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    if not a.figure_only:
        wbs = sorted(float(v) for v in a.wb.split(","))
        cold = [w for w in wbs if w <= WB_DES][::-1]                    # 20 downwards
        warm = [w for w in wbs if w >= WB_DES]                           # 20 upwards
        jobs = [("no control", warm), ("no control", [w for w in cold if w != WB_DES]), ("fan speed", cold), ("inventory", warm)]
        t0, rows = time.time(), []
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(run_chain, j) for j in jobs if j[1]]
            for fu in as_completed(futs):
                rows += fu.result()
        df = pd.DataFrame(rows).drop_duplicates(["scenario", "T_wb (C)"], keep="first").sort_values(["scenario", "T_wb (C)"])
        CSV.parent.mkdir(exist_ok=True)
        df.to_csv(CSV, index=False)
        print(f"\nsolved in {time.time() - t0:.0f} s; wrote {CSV}")
    else:
        df = pd.read_csv(CSV)
    figures(df)
    print(f"wrote {PNG1}\nwrote {PNG2}")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    cols = ["scenario", "T_wb (C)", "p1 (MPa)", "T1 (C)", "p2 (MPa)", "m (kg/s)", "W_net after aux (MW)", "eta (%)", "fan factor", "W_aux (kW)", "T1 - T_pc (K)", "cooler min dT (K)", "flags"]
    print(df[[c for c in cols if c in df.columns]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
