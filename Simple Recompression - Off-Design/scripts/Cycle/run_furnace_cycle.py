"""Cycle performance over one furnace cycle: the measured EAF off-gas profile (gas temperature and flow) with the idle logic.

Gas profile: Dal Magro (2017), Fig. 3.40, the 40-min reference cycle, digitised by eye (temperature about +-30 C, flow about +-0.2e5 Nm3/h). The flow
in 1e5 Nm3/h is converted with the design basis (1.34e5 Nm3/h = 48.389 kg/s, so the flow ratio is F / 1.34); the digitised time means are 681 C and
1.42e5 Nm3/h (1.06 of the design flow). The cycle is not exactly periodic (it starts at 350 C and ends at 400 C).
Model: QUASI-STEADY, i.e. at every time step the steady off-design cycle is solved for the gas of that moment (no heater thermal inertia yet:
the heater responds in 80-430 s, which is long against the gas fluctuations, so the results are the quasi-steady upper bound of the gas-following
ability). Normal operation = the strategy 'T7 held (gas bypass)' of the sweeps, wet bulb 20 C, fan and water at design, T1 uncontrolled.
Idle = turbine isolated, recompressor stopped, p2 14 MPa, main compressor speed and fan factor frozen at the calibration (see run_envelope_idle.py).
At each step both points are solved; the state logic is then applied in time (it can be re-applied alone with --logic-only):
  N normal (A: no warning, B: a warning limit reached) -> I idle when the normal point is not viable: not converged, net after auxiliaries < 0,
  compressor flag, or generator load < MIN_LOAD (25 %: typical OEM minimum of steam turbines; no sCO2 value published; generator load = turbine minus
  recompressor power over its design value);  I -> N when the normal point is viable with generator load >= EXIT_LOAD (30 %) and the unit has
  been idle for at least MIN_IDLE (1 min);  C (no state: neither point holds, counted as shut down, power 0).
Strategies compared over the cycle (energy = integral of net power after auxiliaries): idle logic; always normal (no idle logic, signed net power:
unrealistic where the net is negative); always idle; run only when net > 0 and shut down otherwise (an upper bound: restart time and cost ignored).
Output: tables/furnace_cycle_timeseries.csv, tables/furnace_cycle_summary.csv, figures/furnace_cycle.png.
Run from the repository folder:
  python "Simple Recompression - Off-Design/scripts/Cycle/run_furnace_cycle.py" --workers 4
  optional: --dt 0.5   --min-load 0.25 --exit-load 0.30 --min-idle 1.0   --logic-only (re-apply the logic to the stored time series)"""
import argparse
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
from run_envelope_idle import HARD_FLAGS, REF_GAS, T7_MAX, calibrate_idle, idle_point_frozen
from run_sweeps import BLUE, BYP, GREY, ORANGE, K

GREEN = "#3d9a5f"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.unicode_minus": False})
CSV_TS, CSV_SUM, PNG = dp.TABLES / "furnace_cycle_timeseries.csv", dp.TABLES / "furnace_cycle_summary.csv", dp.FIGURES / "furnace_cycle.png"
F_DESIGN = 1.34                      # 1e5 Nm3/h, design gas flow (48.389 kg/s)
T_CP_PEAK = 32.9                     # C, cp peak at 7.7 MPa (T1 margin reference)

# Dal Magro (2017) Fig. 3.40, reference cycle: (time min, gas temperature C) and (time min, gas flow 1e5 Nm3/h), digitised by eye
EAF_REF_T = [
    (0, 350), (1, 320), (2, 285), (3, 255), (3.5, 250), (4.3, 305), (5.4, 417), (6.2, 487), (7, 640), (7.7, 770), (8.5, 720), (9.3, 775), (10, 740),
    (11, 720), (11.5, 760), (12, 800), (12.5, 900), (13, 950), (13.8, 860), (14.6, 955), (15.8, 820), (16.5, 880), (17.5, 860), (18.5, 760),
    (19.3, 710), (20, 800), (21, 870), (22, 900), (23, 930), (23.5, 900), (24, 920), (24.8, 880), (25.5, 800), (26.5, 720), (27, 705), (27.6, 780),
    (28.5, 880), (29, 890), (29.7, 880), (30.5, 810), (31.5, 740), (32.5, 700), (33.5, 650), (34.5, 600), (35.5, 570), (36.5, 520), (37.5, 480),
    (39, 430), (40, 400)]
EAF_REF_F = [
    (0, 0.9), (0.5, 1.5), (1, 2.5), (1.5, 2.8), (2, 2.6), (3, 2.3), (3.5, 2), (4, 1.7), (4.5, 1.5), (5, 1.35), (5.5, 1.3), (6, 1.25), (7, 0.9),
    (7.5, 0.6), (8, 1.2), (9, 1.4), (10, 1.5), (11, 1.3), (12, 1.4), (13, 1.6), (14, 1.7), (15, 1.4), (16, 1.5), (17, 1.8), (18, 1.4), (19, 1.2),
    (20, 1.5), (21, 1.5), (22, 1.4), (23, 1.5), (24, 1.5), (25, 1.4), (26, 1.5), (27, 1.4), (28, 1.6), (29, 1.6), (30, 1.4), (31, 1.4), (32, 1.3),
    (33, 1), (33.5, 0.6), (34, 1), (35, 1.3), (36, 1.15), (37, 1.1), (38, 1), (39, 1.05), (40, 1.1)]


def profile(dt):
    t = np.arange(0.0, EAF_REF_T[-1][0] + 1e-9, dt)
    return t, np.interp(t, *zip(*EAF_REF_T)), np.interp(t, *zip(*EAF_REF_F)) / F_DESIGN


def run_block(job):
    """A contiguous block of time steps: normal point and idle point at each. Returns the raw rows."""
    idx, t_arr, T_arr, f_arr, cal = job
    cyc, strategies = rs._setup()
    ctrl, guess, mem, rows = strategies[BYP], cyc.u0, {}, []
    for t, T, f in zip(t_arr, T_arr, f_arr):
        t0 = time.time()
        kw = dict(T_gas=T + K, m_gas=f * cyc.m_gas_des)
        s = None
        for g in (guess, cyc.u0):
            try:
                s = cyc.solve(guess=g, **kw, **ctrl)
            except Exception:
                s = None
                continue
            if s["converged"]:
                break
        ok = s is not None and s["converged"]
        r = {"t (min)": t, "gas T (C)": T, "gas flow ratio": f, "n converged": bool(ok)}
        if ok:
            guess = s["u"][:7]
            warn = []
            try:
                warn = [m_ for m_ in lim.violated(lim.record(T, s)) if not m_.startswith("generator load")]
            except Exception:
                pass
            r.update({"n net (MW)": s["W_net_after_aux"] / 1e6, "n gen (MW)": (s["W_t"] - s["W_rc"]) / 1e6, "n gen load": (s["W_t"] - s["W_rc"]) / cal["gen_des"],
                      "n W_t (MW)": s["W_t"] / 1e6, "n W_MC (MW)": s["W_mc"] / 1e6, "n W_RC (MW)": s["W_rc"] / 1e6, "n aux (kW)": s["W_aux"] / 1e3,
                      "n T7 (C)": s["T7"] - K, "n T1 (C)": s["T1"] - K, "n stack (C)": s["T_stack"] - K, "n gas bypass": s["bypass"], "n m (kg/s)": s["m"],
                      "n Q heater (MW)": s["Q_heater"] / 1e6, "n hard flag": any(s["flags"].get(k) for k in HARD_FLAGS), "n warnings": "; ".join(warn)})
        kwi = dict(kw, T_wb=cyc.T_wb_des, cool_mode="fan", hold_T7=T7_MAX + K)
        try:
            si = idle_point_frozen(cyc, kwi, cal, mem)
        except Exception:
            si = None
        oki = si is not None and si["converged"]
        flags = [k for k, v in si["flags"].items() if v and k in HARD_FLAGS] if oki else []
        r["i ok"] = bool(oki and not flags)
        if oki:
            r.update({"i net (MW)": si["W_net_after_aux"] / 1e6, "i W_MC (MW)": si["W_mc"] / 1e6, "i aux (kW)": si["W_aux"] / 1e3, "i T7 (C)": si["T7"] - K,
                      "i T1 (C)": si["T1"] - K, "i stack (C)": si["T_stack"] - K, "i Q heater (MW)": si["Q_heater"] / 1e6, "i gas bypass": si["bypass"],
                      "i m (kg/s)": si["m"], "i flags": ",".join(flags)})
        rows.append(r)
        print(f"  t {t:5.1f} min  gas {T:5.0f} C x{f:4.2f} | normal: " + (f"net {r['n net (MW)']:5.2f} MW, gen {r['n gen load'] * 100:5.1f} %" if ok else "not converged")
              + " | idle: " + (f"{r['i net (MW)']:5.2f} MW" + (" " + ",".join(flags) if flags else "") if oki else "not converged") + f" | {time.time() - t0:3.0f} s", flush=True)
    return rows


def apply_logic(df, min_load, exit_load, min_idle):
    """State in time (N / I / C), net power under the logic."""
    states, t_enter, state = [], 0.0, None
    for _, r in df.iterrows():
        conv = bool(r["n converged"])
        base = conv and r["n net (MW)"] >= 0.0 and not bool(r["n hard flag"])
        ok_entry = base and r["n gen load"] >= min_load
        ok_exit = base and r["n gen load"] >= exit_load
        idle_ok = bool(r["i ok"])
        t = r["t (min)"]
        if state is None:
            state = "N" if ok_entry else ("I" if idle_ok else "C")
            t_enter = t
        elif state == "N":
            if not ok_entry:
                state, t_enter = ("I" if idle_ok else "C"), t
        elif state == "I":
            if ok_exit and t - t_enter >= min_idle - 1e-9:
                state, t_enter = "N", t
            elif not idle_ok:
                state, t_enter = "C", t
        else:                                                           # C: no state holds
            if ok_exit and t - t_enter >= min_idle - 1e-9:
                state, t_enter = "N", t
            elif idle_ok:
                state, t_enter = "I", t
        states.append(state)
    d = df.copy()
    d["state"] = states
    warn = d["n warnings"].fillna("").astype(str) if "n warnings" in d else ""
    d["label"] = [("B" if w else "A") if s == "N" else s for s, w in zip(d["state"], warn)]
    d["net logic (MW)"] = [r["n net (MW)"] if r["state"] == "N" else (r["i net (MW)"] if r["state"] == "I" else 0.0) for _, r in d.iterrows()]
    return d


def summary(d, cal, dt, min_load, exit_load, min_idle):
    tm = d["t (min)"].to_numpy()
    dur = (tm[-1] - tm[0]) / 60.0                                       # h, first to last time point (trapezoidal integration)
    idle_fb = cal["W"]
    always_run = d["n net (MW)"].fillna(0.0)
    always_idle = d["i net (MW)"].fillna(idle_fb)
    shut = d["n net (MW)"].fillna(0.0).clip(lower=0.0)
    rows = []
    for name, p in (("idle logic", d["net logic (MW)"]), ("always normal (no idle logic, signed)", always_run), ("always idle", always_idle),
                    ("run when net > 0, else shut down (upper bound)", shut)):
        pv = np.asarray(p, dtype=float)
        e = float(np.sum((pv[1:] + pv[:-1]) * np.diff(tm)) / 2.0 / 60.0)
        rows.append({"strategy": name, "energy (MWh)": e, "mean power (MW)": e / dur, "min power (MW)": float(pv.min())})
    s = pd.DataFrame(rows)
    share = {k: 100.0 * (d["label"] == k).mean() for k in ("A", "B", "I", "C")}
    entries = int(((d["state"] == "I") & (d["state"].shift(1) == "N")).sum())
    extra = {"cycle duration (min)": float(tm[-1] - tm[0]), "time share A (%)": share["A"], "time share B (%)": share["B"], "time share I (%)": share["I"], "time share C (%)": share["C"],
             "idle entries": entries, "min generator load, always normal (%)": 100.0 * d["n gen load"].min(),
             "time below min load, always normal (%)": 100.0 * float((d["n gen load"] < min_load).mean()),
             "design net power (MW)": 7.276, "min load": min_load, "exit load": exit_load, "min idle (min)": min_idle}
    return s, extra


def figure(d, dt, min_load, exit_load):
    t = d["t (min)"].to_numpy()
    fig, ax = plt.subplots(2, 3, figsize=(19, 9.2))

    def shade(a):
        lab = d["state"].to_numpy()
        i = 0
        while i < len(t):
            if lab[i] in ("I", "C"):
                j = i
                while j + 1 < len(t) and lab[j + 1] == lab[i]:
                    j += 1
                a.axvspan(t[i] - dt / 2, t[j] + dt / 2, color=GREEN if lab[i] == "I" else GREY, alpha=0.18, lw=0)
                i = j + 1
            else:
                i += 1

    def deco(a, title, ylab):
        shade(a)
        a.set_title(title, fontsize=10.5)
        a.set_xlabel("Time in the furnace cycle (min)")
        a.set_ylabel(ylab)
        a.set_xlim(t[0], t[-1])
        a.grid(alpha=0.3)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    a = ax[0, 0]
    a.plot(t, d["gas T (C)"], color=ORANGE, lw=1.8, label="gas temperature (left)")
    a2 = a.twinx()
    a2.plot(t, d["gas flow ratio"], color=BLUE, lw=1.5, label="gas flow / design (right)")
    a2.set_ylabel("Gas flow / design")
    a2.spines["top"].set_visible(False)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8)
    deco(a, "Gas profile (Dal Magro 2017, digitised); green = idle", "Gas temperature (°C)")
    a = ax[0, 1]
    a.plot(t, d["n net (MW)"], color=GREY, lw=1.2, ls=":", label="normal operation (if it were run)")
    a.plot(t, d["i net (MW)"], color=GREEN, lw=1.2, ls="--", label="idle")
    a.plot(t, d["net logic (MW)"], color=BLUE, lw=2.0, label="under the idle logic")
    a.axhline(0.0, color=GREY, lw=0.8)
    a.legend(frameon=False, fontsize=8)
    deco(a, "Net power after auxiliaries", "MW")
    a = ax[0, 2]
    a.plot(t, d["n gen load"] * 100, color=BLUE, lw=1.8)
    a.axhline(min_load * 100, color="#cc3333", lw=1.0, ls="--")
    a.axhline(exit_load * 100, color=ORANGE, lw=1.0, ls="--")
    a.text(t[len(t) // 2], min_load * 100 - 1.5, f"entry {min_load * 100:g} %", va="top", ha="center", fontsize=8, color="#cc3333")
    a.text(t[len(t) // 2], exit_load * 100 + 1.5, f"return {exit_load * 100:g} %", va="bottom", ha="center", fontsize=8, color=ORANGE)
    deco(a, "Generator load of the normal point (turbine minus recompressor power)", "% of design")
    a = ax[1, 0]
    a.plot(t, np.where(d["state"] == "I", d["i T7 (C)"], d["n T7 (C)"]), color=ORANGE, lw=1.8, label="heater outlet T7")
    a.plot(t, np.where(d["state"] == "I", d["i stack (C)"], d["n stack (C)"]), color=GREY, lw=1.5, label="stack temperature")
    a.axhline(550.0, color=ORANGE, lw=0.8, ls=":")
    a.legend(frameon=False, fontsize=8)
    deco(a, "Heater outlet and stack temperature (state in force)", "°C")
    a = ax[1, 1]
    a.plot(t, np.where(d["state"] == "I", d["i T1 (C)"], d["n T1 (C)"]), color=BLUE, lw=1.8)
    a.axhline(T_CP_PEAK, color="#cc3333", lw=1.0, ls="--")
    a.text(t[-1], T_CP_PEAK, " cp peak at 7.7 MPa", va="bottom", ha="right", fontsize=8, color="#cc3333")
    deco(a, "Compressor inlet temperature T1 (state in force)", "°C")
    a = ax[1, 2]
    for name, p, c, ls in (("idle logic", d["net logic (MW)"], BLUE, "-"), ("always normal (signed)", d["n net (MW)"].fillna(0.0), GREY, ":"),
                           ("always idle", d["i net (MW)"].fillna(-0.41), GREEN, "--"), ("shut down when net < 0", d["n net (MW)"].fillna(0.0).clip(lower=0.0), ORANGE, "-.")):
        pv = np.asarray(p, dtype=float)
        a.plot(t, np.concatenate([[0.0], np.cumsum((pv[1:] + pv[:-1]) / 2.0 * np.diff(t) / 60.0)]), color=c, ls=ls, lw=1.8, label=name)
    a.axhline(0.0, color=GREY, lw=0.8)
    a.legend(frameon=False, fontsize=8)
    deco(a, "Cumulative electric energy over the cycle", "MWh")
    fig.suptitle("Cycle performance over the measured EAF furnace cycle with the idle logic (quasi-steady; wet bulb 20 °C; green = idle)", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(PNG, dpi=190)
    plt.close(fig)


def report(d, cal, dt, a):
    s, extra = summary(d, cal, dt, a.min_load, a.exit_load, a.min_idle)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("\nState in time (every 2 min): t, gas T, flow ratio, generator load of the normal point, state, net power under the logic")
    for _, r in d.iloc[:: max(1, int(round(2.0 / dt)))].iterrows():
        print(f"  {r['t (min)']:5.1f}  {r['gas T (C)']:5.0f} C  x{r['gas flow ratio']:4.2f}  gen {r['n gen load'] * 100:6.1f} %  {r['label']}  {r['net logic (MW)']:6.2f} MW")
    print("\nEnergy over the cycle:")
    print(s.round(3).to_string(index=False))
    print("\n" + "; ".join(f"{k} {v:.1f}" if isinstance(v, float) else f"{k} {v}" for k, v in extra.items()))
    s.round(4).to_csv(CSV_SUM, index=False, encoding="utf-8-sig")
    pd.DataFrame([extra]).round(4).to_csv(CSV_SUM.with_name("furnace_cycle_shares.csv"), index=False, encoding="utf-8-sig")
    d.round(5).to_csv(CSV_TS, index=False, encoding="utf-8-sig")
    figure(d, dt, a.min_load, a.exit_load)
    print(f"\nwrote {CSV_TS}\nwrote {CSV_SUM}\nwrote {CSV_SUM.with_name('furnace_cycle_shares.csv')}\nwrote {PNG}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dt", type=float, default=0.5, help="time step (min)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-load", type=float, default=0.25)
    ap.add_argument("--exit-load", type=float, default=0.30)
    ap.add_argument("--min-idle", type=float, default=1.0, help="minimum time in idle before returning to normal (min)")
    ap.add_argument("--logic-only", action="store_true", help="re-apply the state logic to the stored time series")
    a = ap.parse_args()
    t0 = time.time()
    if a.logic_only:
        raw = pd.read_csv(CSV_TS)
        dt = float(raw["t (min)"].diff().dropna().median())
        d = apply_logic(raw, a.min_load, a.exit_load, a.min_idle)
        report(d, {"W": -0.413}, dt, a)
        return
    res, hs, x0 = dp.load_design()
    cyc0 = rs.OffDesignCycle(dp, res, hs, x0)
    cal = calibrate_idle(cyc0)
    s0 = rs.OffDesignCycle(dp, res, hs, x0).solve()
    cal["gen_des"] = s0["W_t"] - s0["W_rc"]
    print(f"idle settings calibrated at gas {REF_GAS[0]:g} C, flow {REF_GAS[1]:g}: N_mc {cal['N']:.3f}, fan factor {cal['rc']:.3f}, net {cal['W']:+.2f} MW; "
          f"generator reference {cal['gen_des'] / 1e6:.2f} MW  [{time.time() - t0:.0f} s]", flush=True)
    t, T, f = profile(a.dt)
    print(f"profile: {len(t)} steps of {a.dt} min; mean gas {T.mean():.0f} C, mean flow ratio {f.mean():.2f}, max flow ratio {f.max():.2f}", flush=True)
    blocks = np.array_split(np.arange(len(t)), min(a.workers, len(t)))
    jobs = [(k, t[b], T[b], f[b], cal) for k, b in enumerate(blocks)]
    rows = []
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        for r in ex.map(run_block, jobs):
            rows += r
    raw = pd.DataFrame(rows).sort_values("t (min)").reset_index(drop=True)
    raw.round(5).to_csv(CSV_TS, index=False, encoding="utf-8-sig")
    d = apply_logic(raw, a.min_load, a.exit_load, a.min_idle)
    report(d, cal, a.dt, a)
    print(f"\nTotal time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
