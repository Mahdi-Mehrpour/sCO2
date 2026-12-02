"""Operating envelope for a deteriorating heat source WITH the idle (hot standby) state: gas temperature AND gas flow below design.

Same grid and indicators as run_envelope.py, with the current conditions: wet bulb 20 C, p1 7.7 MPa, compressor inlet temperature held at 32 C by the
cooler fan (nested control), compressors at design speed, no gas bypass. At EVERY grid point two operating points are solved:
  normal : the cycle running on the gas (as in run_envelope.py, but with the T1 control)
  idle   : turbine isolated (bypass valve), recompressor stopped, HP pressure IDLE_P2 held by the valve. The main compressor speed and the fan
           factor are FROZEN at the values that give CO2 flow IDLE_M of design and T1 32 C at the reference gas (400 C, 0.5 of the flow); at other
           gas states the CO2 flow and T1 float. Gas bypass limiting T7 to 560 C (setpoint of the idle scan, run_idle.py: 0.4 and 14 MPa gave the lowest draw
           without a compressor flag: about 0.41 MW at gas 400 C and 0.5 of the flow)
Operating state (provisional rules, to be agreed):
  A  normal   : normal point converged, no flag, no limit reached
  B  degraded : normal point converged, net power after auxiliaries >= 0, at least one limit reached (see run_gas_T_limits.py)
  I  idle     : the normal point is not worth running (not converged, net after auxiliaries < 0, or a compressor flag) and the idle point
                converged without a compressor flag
  C  none     : neither the normal nor the idle point can be held (the model has no state for it: shutdown)
'net under the logic' = net after auxiliaries in A and B, the idle draw (negative) in I.
Output: tables/cycle_envelope_idle.csv (rows are merged, runs accumulate) and figures/cycle_envelope_idle.png (refreshed on every run).
Run from the repository folder:
  python "Simple Recompression - Off-Design/scripts/Cycle/run_envelope_idle.py"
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
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.patches import Patch

import run_gas_T_limits as lim

K = 273.15
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#3d9a5f", "#888888"
HARD_FLAGS = ["MC surge", "RC surge", "MC outside map", "RC outside map"]
ROOT = HERE.parent.parent
CSV, PNG = ROOT / "tables" / "cycle_envelope_idle.csv", ROOT / "figures" / "cycle_envelope_idle.png"
T1_HOLD, T_WB, T7_MAX = 32.0, 20.0, 560.0                      # C
IDLE_M, IDLE_P2, P_DES = 0.40, 14.0e6, 25.0e6                   # idle setpoints (CO2 flow / design, Pa)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.unicode_minus": False})


def idle_point(cyc, kw, mem):
    """Idle solution for the gas in kw. mem keeps the last solution (start values). Without one, or if the step from it fails, the point is
    reached from the design state by continuation (flow reduced at the design pressure, then p2 lowered)."""
    def one(m_r, p2, g, N, byp, rc):
        s = cyc.solve(hold_m=m_r, hold_p2=p2, guess=g, N_mc=N, bypass=byp, r_cool=rc, rc_off=True, maxfev=300, **kw)
        return s
    if mem.get("u") is not None:
        s = one(IDLE_M, IDLE_P2, mem["u"], mem["N"], mem["byp"], mem["rc"])
        if s["converged"]:
            mem.update(u=s["u"][:7], N=s["N_mc"], byp=s["bypass"], rc=s["r_cool"])
            return s
    g, N, byp, rc, s = cyc.u0, 1.0, 0.0, 1.0, None
    for m_r, p2 in [(m, P_DES) for m in np.linspace(0.8, IDLE_M, 3)] + [(IDLE_M, p) for p in (20e6, 16e6, IDLE_P2)]:
        s = one(m_r, p2, g, N, byp, rc)
        if not s["converged"]:
            return s
        g, N, byp, rc = s["u"][:7], s["N_mc"], s["bypass"], s["r_cool"]
    mem.update(u=g, N=N, byp=byp, rc=rc)
    return s


REF_GAS = (400.0, 0.5)                                         # gas (C, flow / design) at which the idle settings are calibrated


def calibrate_idle(cyc):
    """Idle settings (main compressor speed, fan factor) and a start solution: the setpoint idle (CO2 flow IDLE_M, p2 IDLE_P2, T1 held) at the
    reference gas, reached by continuation. Done once; the settings are then frozen for every other gas state."""
    kw = dict(T_gas=REF_GAS[0] + K, m_gas=REF_GAS[1] * cyc.m_gas_des, T_wb=T_WB, cool_mode="fan", hold_T1=T1_HOLD + K, hold_T7=T7_MAX + K)
    s = idle_point(cyc, kw, {})
    if not s["converged"]:
        raise RuntimeError("idle calibration did not converge")
    return {"N": s["N_mc"], "rc": s["r_cool"], "u": s["u"][:7], "byp": s["bypass"], "T1": s["T1"] - K, "m": s["m"], "W": s["W_net_after_aux"] / 1e6}


def idle_point_frozen(cyc, kw, cal, mem):
    """Idle point at the gas in kw with the frozen settings of cal (N_mc, fan factor); the valve holds p2, flow and T1 float.
    Starts from the previous solution in mem, then from the calibration solution."""
    kw = {k: v for k, v in kw.items() if k != "hold_T1"}
    s = None
    for g, byp in ((mem.get("u"), mem.get("byp", 0.0)), (cal["u"], cal["byp"])):
        if g is None:
            continue
        s = cyc.solve(idle=True, hold_p2=IDLE_P2, guess=g, N_mc=cal["N"], r_cool=cal["rc"], bypass=byp, rc_off=True, maxfev=200, **kw)
        if s["converged"]:
            mem.update(u=s["u"][:7], byp=s["bypass"])
            break
    return s


def classify(r):
    bad = (not r["converged"]) or r["W_net after aux (MW)"] < 0.0 or any(r.get(k, 0) for k in HARD_FLAGS)
    if not bad:
        return "B" if lim.violated(r) else "A"
    return "I" if r["idle ok"] else "C"


def run_chain(flow, temps, cal):
    """One gas flow, gas temperature stepped down. Returns (flow, list of result dictionaries)."""
    import design_point as dp
    from cycle_offdesign import OffDesignCycle
    res, hs, x = dp.load_design()
    cyc = OffDesignCycle(dp, res, hs, x)
    guess, rc_n, mem, rows = cyc.u0, 1.0, {}, []
    for T in temps:
        kw = dict(T_gas=T + K, m_gas=flow * cyc.m_gas_des, T_wb=T_WB, cool_mode="fan", hold_T1=T1_HOLD + K)
        s = None
        for g in (guess, cyc.u0):                                       # continuation first, design guess as the second try
            try:
                s = cyc.solve(guess=g, r_cool=rc_n, **kw)
            except Exception:
                s = None
                continue
            if s["converged"]:
                break
        if s is None:
            r = {"T_gas (C)": T, "converged": False, "W_net after aux (MW)": float("nan")}
        else:
            r = lim.record(T, s)
            if s["converged"]:
                guess, rc_n = s["u"][:7], s["r_cool"]
        r["flow"] = flow
        r["fan factor"] = s["r_cool"] if s is not None and s["converged"] else float("nan")
        try:                                                            # idle point at the same gas
            si = idle_point_frozen(cyc, dict(kw, hold_T7=T7_MAX + K), cal, mem)
        except Exception:
            si = None
        ok = si is not None and si["converged"]
        r["idle converged"] = bool(ok)
        flags = [k for k, v in si["flags"].items() if v and k in HARD_FLAGS] if ok else []
        r["idle ok"] = bool(ok and not flags)
        r["idle flags"] = ",".join(flags)
        if ok:
            r.update({"idle net (MW)": si["W_net_after_aux"] / 1e6, "idle W MC (MW)": si["W_mc"] / 1e6, "idle fan+pump (kW)": si["W_aux"] / 1e3,
                      "idle T1 (C)": si["T1"] - K, "idle T7 (C)": si["T7"] - K, "idle T stack (C)": si["T_stack"] - K,
                      "idle Q gas (MW)": si["Q_gas"] / 1e6, "idle gas bypass": si["bypass"], "idle N_mc": si["N_mc"],
                      "idle fan factor": si["r_cool"], "idle MC phi*": si["mcp"]["phi_star"], "idle m (kg/s)": si["m"]})
        r["state"] = classify(r)
        r["limits tripped"] = "; ".join(lim.violated(r)) if r.get("converged") else ""
        r["net under logic (MW)"] = r["W_net after aux (MW)"] if r["state"] in "AB" else (r.get("idle net (MW)", np.nan) if r["state"] == "I" else np.nan)
        rows.append(r)
    return flow, rows


def matrices(df):
    d = df.copy()
    T = sorted(d["T_gas (C)"].unique())
    F = sorted(d["flow"].unique())

    def grid(col):
        z = np.full((len(F), len(T)), np.nan)
        for _, r in d.iterrows():
            if col in r and pd.notna(r[col]):
                z[F.index(r["flow"]), T.index(r["T_gas (C)"])] = r[col]
        return z
    d["state_num"] = d["state"].map({"A": 0, "B": 1, "I": 2, "C": 3})
    return np.array(T), np.array(F), grid, d


def summary(df):
    T, F, grid, d = matrices(df)
    net = grid("net under logic (MW)")
    print("\nNet power under the logic (MW) and state (A normal, B degraded, I idle, C none); rows = gas flow / design, columns = gas T (C)")
    print("  flow \\ T " + "".join(f"{t:>9.0f}" for t in T[::-1]))
    for i in range(len(F) - 1, -1, -1):
        cells = []
        for j in range(len(T) - 1, -1, -1):
            sub = d[(d["flow"] == F[i]) & (d["T_gas (C)"] == T[j])]
            cells.append(f"{net[i, j]:6.2f} {sub['state'].iloc[0]}" if len(sub) and not np.isnan(net[i, j]) else ("   -   " + (sub['state'].iloc[0] if len(sub) else " ")))
        print(f"  {F[i]:7.2f}  " + "".join(f"{c:>9s}" for c in cells))
    print("\nIdle draw (MW, net after auxiliaries of the idle point) at the same grid:")
    idle = grid("idle net (MW)")
    print("  flow \\ T " + "".join(f"{t:>9.0f}" for t in T[::-1]))
    for i in range(len(F) - 1, -1, -1):
        print(f"  {F[i]:7.2f}  " + "".join((f"{idle[i, j]:9.2f}" if not np.isnan(idle[i, j]) else "      n/c") for j in range(len(T) - 1, -1, -1)))


def figure(df):
    T, F, grid, d = matrices(df)
    fig, ax = plt.subplots(2, 3, figsize=(18.5, 9.2))

    def style(a, title):
        a.set_title(title, fontsize=10.5)
        a.set_xlabel("Gas inlet temperature (°C)")
        a.set_ylabel("Gas flow / design")
        a.invert_xaxis()

    def panel(a, z, title, cmap, lab, norm=None, line=None):
        m = a.pcolormesh(T, F, np.ma.masked_invalid(z), cmap=cmap, norm=norm, shading="nearest")
        fig.colorbar(m, ax=a).set_label(lab)
        if line is not None and np.isfinite(z).sum() > 3:
            try:
                a.clabel(a.contour(T, F, np.ma.masked_invalid(z), levels=[line], colors="#cc3333", linewidths=1.4), fmt=f"{line:g}", fontsize=8)
            except Exception:
                pass
        style(a, title)
    z = grid("net under logic (MW)")
    lo, hi = np.nanmin(z), np.nanmax(z)
    panel(ax[0, 0], z, "Net power under the idle logic (idle draw shown negative)", "RdBu", "MW", TwoSlopeNorm(0.0, min(lo, -0.01), max(hi, 0.01)))
    a = ax[0, 1]
    a.pcolormesh(T, F, np.ma.masked_invalid(grid("state_num")), cmap=ListedColormap([BLUE, ORANGE, GREEN, GREY]), vmin=-0.5, vmax=3.5, shading="nearest")
    for _, r in d.iterrows():
        a.text(r["T_gas (C)"], r["flow"], r["state"], ha="center", va="center", fontsize=9, color="black" if r["state"] == "B" else "white")
    a.legend(handles=[Patch(color=BLUE, label="A normal"), Patch(color=ORANGE, label="B degraded"), Patch(color=GREEN, label="I idle"),
                      Patch(color=GREY, label="C none (shutdown)")], loc="lower left", fontsize=8, frameon=True, framealpha=0.9)
    style(a, "Operating state (provisional rules)")
    panel(ax[0, 2], grid("W_net after aux (MW)"), "Normal operation: net power after auxiliaries", "Blues", "MW", line=0.0)
    panel(ax[1, 0], grid("idle net (MW)"), "Idle draw (net after auxiliaries of the idle point)", "Reds_r", "MW")
    panel(ax[1, 1], grid("TUR_eta"), "Turbine isentropic efficiency, normal operation (line: 0.80)", "Blues", "-", line=0.80)
    panel(ax[1, 2], grid("idle T7 (C)"), "Heater outlet temperature in idle (hot-standby level)", "Oranges", "°C")
    fig.suptitle("Gas temperature and flow below design with the idle state (wet bulb 20 °C, p1 7.7 MPa, T1 held at 32 °C by the fan; "
                 f"idle: {IDLE_M:g} of design flow, p2 {IDLE_P2 / 1e6:g} MPa, recompressor stopped)", fontsize=11.5)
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
        t0, rows = time.time(), []
        import design_point as dp
        from cycle_offdesign import OffDesignCycle
        res, hs, x0 = dp.load_design()
        cal = calibrate_idle(OffDesignCycle(dp, res, hs, x0))
        print(f"  idle settings calibrated at gas {REF_GAS[0]:g} C, flow {REF_GAS[1]:g}: N_mc {cal['N']:.3f}, fan factor {cal['rc']:.3f} "
              f"(CO2 flow {cal['m']:.1f} kg/s, T1 {cal['T1']:.1f} C, net {cal['W']:+.2f} MW); frozen for all other points  [{time.time() - t0:.0f} s]", flush=True)
        print(f"  {len(flows)} chains of {len(temps)} points on {a.workers} worker(s)", flush=True)
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(run_chain, f, temps, cal) for f in flows]
            for fu in as_completed(futs):
                f, rr = fu.result()
                rows += rr
                print(f"  flow {f:4.2f}: states " + "".join(r["state"] for r in rr) + f"  [{time.time() - t0:.0f} s]", flush=True)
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
