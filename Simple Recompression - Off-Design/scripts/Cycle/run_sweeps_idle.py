"""Gas temperature and gas flow sweeps WITH the idle (hot standby) state highlighted.

The two heat-source sweeps of run_sweeps.py (gas_T: gas inlet temperature; gas_flow: gas flow / design), extended down to the range where normal
operation stops being worth running, with the same strategies ('fixed' = no control; 'T7 held (gas bypass)'), wet bulb at design.
At every point the normal operating point is solved as in run_sweeps.py and, at the same gas, the IDLE point (turbine isolated, recompressor
stopped, p2 14 MPa held by the valve, T7 limited to 560 C; main compressor speed and fan factor frozen at the settings calibrated at gas 400 C / 0.5 flow, so the CO2 flow and T1 float; see run_envelope_idle.py). Operating state:
  A normal | B degraded (net after auxiliaries >= 0 but a provisional limit reached, run_gas_T_limits.py) |
  I idle (normal point not converged, net after auxiliaries < 0 or a compressor flag, and the idle point holds) | C none (neither holds)
'net under logic' = net after auxiliaries in A and B, the idle draw (negative) in I. The idle region is shaded in the figure.
Output: tables/cycle_sweep_<name>_idle.csv (rows merge, runs accumulate), figures/cycle_sweep_<name>_idle.png and figures/cycle_sweep_<name>_machines.png (compressor and turbine charts; both refreshed on every run);\nthe gas_T sweep runs the 'T7 held' strategy only at and above the design gas temperature (below it the bypass never opens and the results equal 'fixed');
the committed tables and figures of run_sweeps.py are not touched.
Run from the repository folder:
  python "Simple Recompression - Off-Design/scripts/Cycle/run_sweeps_idle.py" --sweep all --workers 4
  optional: --sweep gas_T|gas_flow|all   --values 350,400,450   --strategies fixed   --figure-only"""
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
import run_gas_T_limits as lim
import run_sweeps as rs
from run_envelope_idle import HARD_FLAGS, IDLE_M, IDLE_P2, REF_GAS, T1_HOLD, T7_MAX, calibrate_idle, idle_point_frozen
from run_sweeps import BLUE, BYP, GREY, ORANGE, STYLE, K

GREEN = "#3d9a5f"
MIN_LOAD, EXIT_LOAD = 0.25, 0.30      # generator (shaft) load / design: entry to idle below 25 % (typical OEM minimum load of steam turbines, POWER Magazine
                                      # 'Managing minimum load'; no sCO2 value is published), return to normal above 30 % (hysteresis, provisional)
SWEEPS = {
    "gas_T": dict(key="T_gas", values=[350, 380, 400, 410, 420, 430, 440, 450, 475, 500, 550, 600, 650, 684.54, 750, 850], design=684.54, label="Gas inlet temperature (°C)",
                  title="gas inlet temperature"),
    "gas_flow": dict(key="gas_flow", values=[0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.75, 2.1], design=1.0, label="Gas flow / design", title="gas flow"),   # up to 2.1: the furnace profile reaches 2.8e5 / 1.34e5 = 2.09
}


def run_chain(job):
    """One strategy, one side of the design point, values ordered outwards. Returns the rows (normal point + idle point + state)."""
    name, sname, values, idle_all, cal = job
    cyc, strategies = rs._setup()
    ctrl, solved, rows, mem = strategies[sname], {}, [], {}
    for v in values:
        near = min(solved, key=lambda q: abs(q - v)) if solved else None
        guess = solved[near] if near is not None else cyc.u0
        t0 = time.time()
        try:
            s = cyc.solve(guess=guess, **rs.point_kwargs(name, v, cyc), **ctrl)
        except Exception as err:
            print(f"  {name} {v} [{sname}] failed: {err}", flush=True)
            s = None
        if s is not None and s["converged"]:
            solved[v] = s["u"][:7]
        r = rs.record(v, s, sname)
        ok_n = s is not None and s["converged"]
        T_C = v if name == "gas_T" else cyc.T_gas_des - K
        r["limits tripped"] = ""
        if ok_n:
            try:
                r["limits tripped"] = "; ".join(m_ for m_ in lim.violated(lim.record(T_C, s)) if not m_.startswith("generator load"))
            except Exception:
                pass
        if ok_n:                                                       # compressor and turbine indicators for the machine charts
            r["MC phi*"] = s["mcp"]["phi_star"]
            r["RC phi* (min stage)"] = min(a_["phi_star"] for a_ in s["rcp"]["stage"]) if s["x"] > 1e-6 else float("nan")
            r["MC overload"] = int(bool(s["mcp"].get("overload", 0)))
            r["RC overload"] = int(bool(s["rcp"].get("overload", 0)))
            for k_, v_ in s["tb"].items():
                if isinstance(v_, (int, float, np.integer, np.floating)) and not isinstance(v_, bool):
                    r[f"TUR_{k_}"] = float(v_)
            for k_ in ("eta", "pr"):
                for tag_, res_ in (("MC", s["mcp"]), ("RC", s["rcp"])):
                    if isinstance(res_.get(k_), (int, float, np.floating)):
                        r[f"{tag_}_{k_}"] = float(res_[k_])
            try:                                                       # derived turbine indicators (as in run_gas_T_limits.py)
                r["TUR_loading"] = s["tb"]["eta"] / (2.0 * s["tb"]["nu"] ** 2)
                from CoolProp.CoolProp import PropsSI
                s7_ = PropsSI("S", "T", s["T7"], "P", s["p7"], "CO2")
                r["TUR_Mach0"] = s["tb"]["Cs"] / PropsSI("A", "P", s["p7"] / s["tb"]["beta"], "S", s7_, "CO2")
            except Exception:
                pass
            r["W_turbine (MW)"] = s["W_t"] / 1e6
            r["W_MC (MW)"] = s["W_mc"] / 1e6
            r["W_RC (MW)"] = s["W_rc"] / 1e6
        hard = ok_n and any(s["flags"].get(k) for k in HARD_FLAGS)
        gen = (s["W_t"] - s["W_rc"]) / cal["gen_des"] if ok_n else float("nan")      # generator load: turbine minus recompressor power (the main compressor has its own motor)
        r["gen load (% of design)"] = gen * 100
        low_load = ok_n and gen < MIN_LOAD
        r["hard flags"] = bool(hard)
        kw = dict(rs.point_kwargs(name, v, cyc), T_wb=cyc.T_wb_des, cool_mode="fan", hold_T1=T1_HOLD + K, hold_T7=T7_MAX + K)
        normal_ok = ok_n and r["W_net after aux (MW)"] >= 0.0 and not hard and not low_load
        si = None
        above_design = v > SWEEPS[name]["design"] + 1e-9                # idle is never considered above the design gas temperature / flow
        if idle_all or (not normal_ok and not above_design):           # the idle point is needed only where normal operation is not viable (below design)
            try:
                si = idle_point_frozen(cyc, kw, cal, mem)
            except Exception:
                si = None
        ok_i = si is not None and si["converged"]
        flags = [k for k, f in si["flags"].items() if f and k in HARD_FLAGS] if ok_i else []
        r["idle ok"] = bool(ok_i and not flags)
        r["idle flags"] = ",".join(flags)
        if ok_i:
            r.update({"idle net (MW)": si["W_net_after_aux"] / 1e6, "idle T7 (C)": si["T7"] - K, "idle T1 (C)": si["T1"] - K,
                      "idle Q gas (MW)": si["Q_gas"] / 1e6, "idle N_mc": si["N_mc"], "idle MC phi*": si["mcp"]["phi_star"],
                      "idle gas bypass": si["bypass"], "idle fan factor": si["r_cool"], "idle m (kg/s)": si["m"],
                      "idle stack (C)": si["T_stack"] - K, "idle p2 (MPa)": si["p2"] / 1e6, "idle W_MC (MW)": si["W_mc"] / 1e6})
            if isinstance(si["mcp"].get("eta"), (int, float, np.floating)):
                r["idle MC eta"] = float(si["mcp"]["eta"])
        if normal_ok:
            r["state"] = "B" if r["limits tripped"] else "A"
        else:
            r["state"] = "I" if r["idle ok"] else "C"
        r["net under logic (MW)"] = (r["W_net after aux (MW)"] if r["state"] in ("A", "B") else (r.get("idle net (MW)", np.nan) if r["state"] == "I" else np.nan))
        rows.append(r)
        print(f"  {name} {v:>7} [{sname:20s}] state {r['state']} | normal: " + (f"net {r['W_net after aux (MW)']:5.2f} MW" if ok_n else "not converged")
              + f" | gen load {r['gen load (% of design)']:5.1f} %" + " | idle: " + (f"{r['idle net (MW)']:5.2f} MW, T7 {r['idle T7 (C)']:5.1f} C {r['idle flags']}" if ok_i else ("not needed" if si is None and normal_ok else ("skipped (above design)" if si is None and above_design else "not converged")))
              + f" | {time.time() - t0:3.0f} s", flush=True)
    return rows


def run_sweep(name, strategies, values, workers, cal, idle_all=False):
    sw = SWEEPS[name]
    jobs = []
    for sname in strategies:
        below = sorted([v for v in values if v <= sw["design"]], reverse=True)
        above = sorted([v for v in values if v > sw["design"]])
        if name == "gas_T" and sname == BYP:                           # the gas bypass never opens below the design gas temperature: results equal 'fixed', not run
            below = []
            above = sorted([v for v in values if v >= sw["design"]])
        for side in (below, above):
            if side:
                jobs.append((name, sname, side, idle_all, cal))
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
    path = dp.TABLES / f"cycle_sweep_{name}_idle.csv"
    if path.exists():
        old = pd.read_csv(path)
        key = set(zip(new["strategy"], new["x"].round(6)))
        old = old[[(s, round(v, 6)) not in key for s, v in zip(old["strategy"], old["x"])]]
        if name == "gas_T":                                            # drop the old 'T7 held' rows below the design gas temperature (no longer run, equal 'fixed')
            old = old[~((old["strategy"] == BYP) & (old["x"] < sw["design"] - 1e-6))]
        new = pd.concat([old, new], ignore_index=True)
    df = new.sort_values(["strategy", "x"])
    df.round(5).to_csv(path, index=False, encoding="utf-8-sig")
    return df


def shade_idle(a, d, xs_all):
    """Shade the x intervals of the idle points (half a grid step each side)."""
    xs = np.array(sorted(xs_all))
    for x in d[d["state"] == "I"]["x"].unique():
        i = int(np.argmin(abs(xs - x)))
        lo = x - (x - xs[i - 1]) / 2 if i > 0 else x - (xs[i + 1] - x) / 2 if len(xs) > 1 else x
        hi = x + (xs[i + 1] - x) / 2 if i < len(xs) - 1 else x + (x - xs[i - 1]) / 2 if len(xs) > 1 else x
        a.axvspan(lo, hi, color=GREEN, alpha=0.16, lw=0)


def figure(name, df):
    sw = SWEEPS[name]
    xs_all = df["x"].unique()
    fig, ax = plt.subplots(2, 4, figsize=(21, 9.2))
    panels = [("net under logic (MW)", "Net power under the idle logic (MW; idle = its draw)"), ("W_net after aux (MW)", "Normal operation: net power after auxiliaries (MW)"),
              ("eta (%)", "Cycle efficiency, normal operation (%)"), ("T7 (C)", "Turbine inlet T7 (°C): normal operation, idle (green)"),
              ("m (kg/s)", "CO$_2$ flow (kg/s): normal operation, idle (green)"), ("p2 (MPa)", "Main compressor outlet p2 (MPa): normal operation, idle (green)"),
              ("stack (C)", "Stack temperature (°C): normal operation, idle (green)"), ("idle net (MW)", "Idle draw (MW, net after auxiliaries)")]
    IDLE_OF = {"T7 (C)": "idle T7 (C)", "m (kg/s)": "idle m (kg/s)", "p2 (MPa)": "idle p2 (MPa)", "stack (C)": "idle stack (C)"}
    if "idle p2 (MPa)" not in df.columns:                              # older table: the valve holds p2 at the idle setpoint
        df = df.assign(**{"idle p2 (MPa)": np.where(df["state"] == "I", IDLE_P2 / 1e6, np.nan)})
    idle_rows = df[(df["strategy"] == "fixed") & (df["state"] == "I")].sort_values("x")
    for a, (col, lab) in zip(ax.ravel(), panels):
        for sname, (c, mk, ls) in STYLE.items():
            d = df[df["strategy"] == sname]
            if col not in d.columns or d[col].notna().sum() == 0:
                continue
            if col in ("net under logic (MW)", "idle net (MW)"):
                ok = d
            else:                                                      # normal operation: only where it is operated (not in the idle region)
                ok = d[d["converged"].astype(bool) & (d["state"] != "I")]
            a.plot(ok["x"], ok[col], color=c, marker=mk, ls=ls, ms=5, lw=1.8, label=sname)
        if col in IDLE_OF and IDLE_OF[col] in idle_rows.columns and idle_rows[IDLE_OF[col]].notna().any():
            a.plot(idle_rows["x"], idle_rows[IDLE_OF[col]], color=GREEN, marker="d", ls="-", ms=5, lw=1.8, label="idle state")
        shade_idle(a, df, xs_all)
        a.axvline(sw["design"], color=GREY, lw=0.8, ls="--")
        if col in ("net under logic (MW)", "W_net after aux (MW)", "idle net (MW)"):
            a.axhline(0.0, color=GREY, lw=0.8)
        a.set_xlabel(sw["label"]); a.set_title(lab, fontsize=10); a.grid(alpha=0.3)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    ax[0, 0].plot([], [], color=GREEN, alpha=0.4, lw=8, label="idle region (shaded)")
    ax[0, 0].plot([], [], color=GREEN, marker="d", ls="-", ms=5, lw=1.8, label="idle state values (T7, CO$_2$ flow, p2, stack)")
    ax[0, 0].legend(frameon=False, fontsize=9)
    ax[0, 3].axhline(550.0, color=ORANGE, lw=0.8, ls=":")
    fig.suptitle(f"Off-design cycle, sweep of {sw['title']} with the idle state (green = idle; idle: {IDLE_M:g} of design CO$_2$ flow, p2 {IDLE_P2 / 1e6:g} MPa, "
                 f"recompressor stopped, N_mc and fan frozen; wet bulb 20 °C; dashed vertical line = design)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(dp.FIGURES / f"cycle_sweep_{name}_idle.png", dpi=170)
    plt.close(fig)
    print(f"Saved: {dp.TABLES / f'cycle_sweep_{name}_idle.csv'} and {dp.FIGURES / f'cycle_sweep_{name}_idle.png'}")


def machines_figure(name, df):
    """Compressor and turbine charts (15 panels). Flow coefficients are shown relative to their design-point values (rows at the design value of the sweep
    variable, strategy 'fixed'); lines: surge 0.76, surge plus the required 10 % flow margin 0.83, choke 1.38 (compressor.py notes: surge at phi* of about 0.76
    of design at design speed, choke at about 1.38 of design). p1 is 7.7 MPa in these sweeps (pressure ratio = p2 / 7.7). Turbine flow parameter =
    m sqrt(T7) / p7 (nozzle capacity), shown relative to design. Inside the idle region (green shading) only the idle-state data are drawn; the normal solution is not shown there."""
    sw = SWEEPS[name]
    P1 = 7.7
    xs_all = df["x"].unique()
    df = df.copy()
    df["MC pressure ratio"] = df["p2 (MPa)"] / P1
    df["TUR flow parameter"] = df["m (kg/s)"] * np.sqrt(df["T7 (C)"] + K) / df["p7 (MPa)"]
    df["idle PR"] = np.where(df["state"] == "I", IDLE_P2 / 1e6 / P1, np.nan)
    dsg = df[(df["strategy"] == "fixed") & (abs(df["x"] - sw["design"]) < 1e-6)]
    df_all = df
    idle_rows = df_all[(df_all["strategy"] == "fixed") & (df_all["state"] == "I")].sort_values("x")
    df = df_all[df_all["state"] != "I"]                                  # normal operation only where it is operated (idle region: idle data only)
    def des(col):
        return float(dsg[col].iloc[0]) if col in df.columns and len(dsg) and np.isfinite(dsg[col].iloc[0]) else None
    fig, ax = plt.subplots(3, 5, figsize=(26, 13))
    A = ax.ravel()
    # (column, title, divide by design value, reference lines)
    lines_phi = ((0.76, "surge", "#cc3333"), (0.83, "surge + 10 % margin", ORANGE), (1.38, "choke", "#cc3333"))
    panels = [("MC phi*", "Main compressor flow coefficient φ* / design", True, lines_phi), ("RC phi* (min stage)", "Recompressor flow coefficient φ* / design (lowest stage)", True, lines_phi),
              ("MC_eta", "Main compressor isentropic efficiency", False, ()), ("RC_eta", "Recompressor isentropic efficiency", False, ()),
              ("MC pressure ratio", "Main compressor pressure ratio p$_2$/p$_1$", False, ()),
              ("TUR_eta", "Turbine isentropic efficiency", False, ()), ("TUR_nu", "Turbine velocity ratio U/C$_0$", False, ()),
              ("TUR_Mach0", "Nozzle Mach number (upper bound)", False, ()), ("TUR_loading", "Turbine blade loading ψ = w/U$^2$", False, ()),
              ("TUR_beta", "Turbine expansion ratio p$_7$/p$_8$", False, ())]
    def finish(a, lab, xlab=None):
        shade_idle(a, df_all, xs_all) if xlab is None else None
        if xlab is None:
            a.axvline(sw["design"], color=GREY, lw=0.8, ls="--")
        a.set_xlabel(xlab or sw["label"]); a.set_title(lab, fontsize=10); a.grid(alpha=0.3)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        if not a.lines:
            a.text(0.5, 0.5, "not recorded", transform=a.transAxes, ha="center", color=GREY)
    for a, (col, lab, is_phi, refs) in zip(A, panels):
        for sname, (c, mk, ls) in STYLE.items():
            d = df[(df["strategy"] == sname) & df["converged"].astype(bool)]
            if col not in d.columns or d[col].notna().sum() == 0:
                continue
            y = d[col] / des(col) if is_phi and des(col) else d[col]
            a.plot(d["x"], y, color=c, marker=mk, ls=ls, ms=5, lw=1.8, label=sname)
        idle_col = {"MC phi*": "idle MC phi*", "MC_eta": "idle MC eta", "MC pressure ratio": "idle PR"}.get(col)
        if idle_col and idle_col in idle_rows.columns and idle_rows[idle_col].notna().any():
            yi = idle_rows[idle_col] / des(col) if is_phi and des(col) else idle_rows[idle_col]
            a.plot(idle_rows["x"], yi, color=GREEN, marker="d", ls="-", ms=5, lw=1.8, label="idle state")
        elif len(idle_rows) and (col.startswith("TUR") or col.startswith("RC")):
            a.text(idle_rows["x"].mean(), 0.5, "idle:\n" + ("turbine isolated" if col.startswith("TUR") else "recompressor stopped"), transform=a.get_xaxis_transform(),
                   ha="center", va="center", fontsize=8, color=GREEN)
        for lv, tx, cc in refs:
            a.axhline(lv, color=cc, lw=0.9, ls=":")
            a.text(a.get_xlim()[0], lv, f" {tx}", fontsize=8, va="bottom", color=cc)
        finish(a, lab)
    # compressor operating track: pressure ratio against flow coefficient (relative to design)
    a = A[10]
    for sname, (c, mk, ls) in STYLE.items():
        d = df[(df["strategy"] == sname) & df["converged"].astype(bool)].sort_values("x")
        if "MC phi*" in d.columns and des("MC phi*") and d["MC phi*"].notna().any():
            a.plot(d["MC phi*"] / des("MC phi*"), d["MC pressure ratio"], color=c, marker=mk, ls=ls, ms=5, lw=1.5, label=sname)
    if len(idle_rows) and "idle MC phi*" in idle_rows.columns and des("MC phi*"):
        a.plot(idle_rows["idle MC phi*"] / des("MC phi*"), idle_rows["idle PR"], color=GREEN, marker="d", ls="-", ms=5, lw=1.5, label="idle state")
    for lv, tx, cc in lines_phi:
        a.axvline(lv, color=cc, lw=0.9, ls=":")
        a.text(lv, a.get_ylim()[1], f" {tx}", fontsize=8, va="top", rotation=90, color=cc)
    a.set_ylabel("p$_2$/p$_1$")
    finish(a, "Main compressor operating track", "Main compressor φ* / design")
    # turbine capacity: flow parameter relative to design
    a = A[11]
    for sname, (c, mk, ls) in STYLE.items():
        d = df[(df["strategy"] == sname) & df["converged"].astype(bool)]
        if des("TUR flow parameter"):
            a.plot(d["x"], d["TUR flow parameter"] / des("TUR flow parameter"), color=c, marker=mk, ls=ls, ms=5, lw=1.8, label=sname)
    finish(a, "Turbine flow parameter m√T$_7$/p$_7$ / design (nozzle capacity)")
    # powers (strategy 'fixed')
    a = A[12]
    d = df[(df["strategy"] == "fixed") & df["converged"].astype(bool)].sort_values("x")
    for col, lab_, cc in (("W_turbine (MW)", "Turbine", BLUE), ("W_MC (MW)", "Main compressor", ORANGE), ("W_RC (MW)", "Recompressor", GREEN)):
        if col in d.columns:
            a.plot(d["x"], d[col], color=cc, marker="o", ms=4, lw=1.8, label=lab_)
    if "idle W_MC (MW)" in idle_rows.columns and idle_rows["idle W_MC (MW)"].notna().any():
        a.plot(idle_rows["x"], idle_rows["idle W_MC (MW)"], color=GREEN, marker="d", ls="-", ms=4, lw=1.8, label="Main compressor, idle state")
    a.set_ylabel("MW")
    a.legend(frameon=False, fontsize=8)
    finish(a, "Shaft powers: normal operation ('fixed'), idle (green)")
    for a in A[13:]:
        a.axis("off")
    A[0].plot([], [], color=GREEN, alpha=0.4, lw=8, label="idle state (idle data only)")
    A[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Compressors and turbine, sweep of {sw['title']} (wet bulb 20 °C; dashed vertical line = design)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(dp.FIGURES / f"cycle_sweep_{name}_machines.png", dpi=150)
    plt.close(fig)
    print(f"Saved: {dp.FIGURES / f'cycle_sweep_{name}_machines.png'}")


def table(name, df):
    cols = [c for c in ("x", "strategy", "state", "gen load (% of design)", "W_net after aux (MW)", "idle net (MW)", "net under logic (MW)", "T7 (C)", "idle T7 (C)", "T1 (C)", "limits tripped") if c in df.columns]
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60)
    print(f"\n{name}:")
    print(df[cols].round(3).to_string(index=False))


def switch_points(name, df):
    """Value of the sweep variable at which the generator load crosses the entry (25 %) and exit (30 %) thresholds (linear interpolation, strategy 'fixed')."""
    d = df[(df["strategy"] == "fixed") & df["gen load (% of design)"].notna()].sort_values("x")
    out = []
    for lv in (MIN_LOAD, EXIT_LOAD):
        x, y = d["x"].to_numpy(), d["gen load (% of design)"].to_numpy() / 100.0
        lo = np.where((y[:-1] < lv) & (y[1:] >= lv))[0]
        out.append(f"{lv * 100:g} % at {x[lo[0]] + (lv - y[lo[0]]) * (x[lo[0] + 1] - x[lo[0]]) / (y[lo[0] + 1] - y[lo[0]]):.3f}" if len(lo) else f"{lv * 100:g} %: not crossed")
    print(f"switch point, {name} (generator load): " + "; ".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="all", choices=["gas_T", "gas_flow", "all"])
    ap.add_argument("--strategies", default="all", help='comma-separated subset, e.g. "fixed" (default: fixed and T7 held)')
    ap.add_argument("--values", default=None, help="comma-separated sweep values (default: the list in SWEEPS)")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--idle-all", action="store_true", help="solve the idle point at every value (default: only where normal operation is not viable)")
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    cal = None
    if not a.figure_only:
        res, hs, x0 = dp.load_design()
        cyc0 = rs.OffDesignCycle(dp, res, hs, x0)
        cal = calibrate_idle(cyc0)
        s0 = rs.OffDesignCycle(dp, res, hs, x0).solve()                 # design point on a fresh model (not warm-started from the idle state): generator load reference
        cal["gen_des"] = s0["W_t"] - s0["W_rc"]
        print(f"generator reference (turbine minus recompressor power at design): {cal['gen_des'] / 1e6:.2f} MW; idle entry below {MIN_LOAD * 100:g} % "
              f"({MIN_LOAD * cal['gen_des'] / 1e6:.2f} MW), return above {EXIT_LOAD * 100:g} %", flush=True)
        print(f"idle settings calibrated at gas {REF_GAS[0]:g} C, flow {REF_GAS[1]:g}: N_mc {cal['N']:.3f}, fan factor {cal['rc']:.3f} "
              f"(CO2 flow {cal['m']:.1f} kg/s, T1 {cal['T1']:.1f} C, net {cal['W']:+.2f} MW); frozen for all other points  [{time.time() - t0:.0f} s]", flush=True)
    for nm in (["gas_T", "gas_flow"] if a.sweep == "all" else [a.sweep]):
        print(f"\n=== sweep {nm} ===", flush=True)
        if a.figure_only:
            df = pd.read_csv(dp.TABLES / f"cycle_sweep_{nm}_idle.csv")
        else:
            values = [float(v) for v in a.values.split(",")] if a.values else SWEEPS[nm]["values"]
            strategies = [t.strip() for t in a.strategies.split(",")] if a.strategies != "all" else ["fixed", BYP]
            df = run_sweep(nm, strategies, values, a.workers, cal, a.idle_all)
        table(nm, df)
        switch_points(nm, df)
        figure(nm, df)
        machines_figure(nm, df)
    print(f"\nTotal time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
