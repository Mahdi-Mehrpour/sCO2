"""Low gas temperature study: which indicator reaches its limit first as the gas inlet temperature falls?

Setting: wet bulb at design, gas flow at design, no control (fan and water at design, compressors at design speed, p1 at design); gas temperature stepped down from design (684.5 C),
every point starting from the previous solution. Results are written after every point (safe to stop at any time).
Indicators and limits:
  - the model flags (the model raises these itself): MC / RC surge, MC / RC outside map, p2 above 25 MPa, LTR / HTR Reynolds number outside the correlation range, cooler temperature cross;
  - indicators with NO alarm in the model, checked here against provisional limits (edit LIMITS below; they are placeholders, not design values):
      heater minimum CO2-gas temperature difference, LTR and HTR minimum temperature difference, stack temperature, turbine efficiency (falls as the velocity ratio U/C0 drifts above its optimum at fixed speed), net power after auxiliaries.
  - every scalar returned by the compressor, turbine, heater and recuperator models is also written to the CSV (columns prefixed MC_, RC_, TUR_, HTR_, LTR_, HEAT_) so that unlisted margins can be inspected.
Output: tables/cycle_gas_T_limits.csv and figures/cycle_gas_T_limits.png (separate from the gas_T sweep files); a summary of the first indicator to trip is printed at the end.
Run from the repository folder:
  python "Simple Recompression - Off-Design/scripts/Cycle/run_gas_T_limits.py"
  optional: --values 650,600,550,500,450,400,350   --figure-only"""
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

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.unicode_minus": False})
K = 273.15
T_DESIGN = 684.54
W_NET_DESIGN = 7.38          # MW, design net shaft power (generator load reference; provisional)
# provisional limits (placeholders to be replaced by design values): (column, "min" or "max", limit, label)
LIMITS = [("heater min dT (K)", "min", 10.0, "heater minimum ΔT below 10 K"),
          ("LTR min dT (K)", "min", 3.0, "LTR minimum ΔT below 3 K"),
          ("HTR min dT (K)", "min", 3.0, "HTR minimum ΔT below 3 K"),
          ("stack (C)", "min", 150.0, "stack temperature below 150 °C"),
          ("TUR_eta", "min", 0.80, "turbine efficiency below 0.80 (10 points under design)"),
          ("gen load (% of design)", "min", 25.0, "generator load below 25 % of design (minimum stable load, provisional)"),
          ("gen load (% of design)", "max", 105.0, "generator load above 105 % of design"),
          ("T7 (C)", "max", 560.0, "turbine inlet temperature above 560 °C (provisional)"),
          ("W_net after aux (MW)", "min", 0.0, "net power after auxiliaries below 0")]
FLAG_COLS = ["MC surge", "MC overload", "MC outside map", "RC surge", "RC overload", "RC outside map", "pressure above limit", "LTR Re outside", "HTR Re outside", "cooler temperature cross"]   # overload = high-flow (choke) side of the map
BLUE, ORANGE, RED, GREY = "#2a78d6", "#eb6834", "#cc3333", "#888888"


def scalars(prefix, d):
    out = {}
    for k, v in d.items():
        if isinstance(v, (bool, np.bool_)):
            out[f"{prefix}_{k}"] = int(v)
        elif isinstance(v, (int, float, np.integer, np.floating)):
            out[f"{prefix}_{k}"] = float(v)
    return out


def add_derived(df):
    """Columns computed from the recorded values (also works on an old CSV):
    gen load: net shaft power / design (generator loading);
    TUR_Mach0: upper-bound nozzle Mach number = spouting velocity C0 / speed of sound at the isentropic turbine-outlet state (full expansion in the nozzle);
    TUR_loading: blade loading coefficient = specific work / U^2 = eta / (2 nu^2)."""
    df = df.copy()
    df["gen load (% of design)"] = df["W_net (MW)"] / W_NET_DESIGN * 100
    if {"TUR_eta", "TUR_nu"} <= set(df.columns):
        df["TUR_loading"] = df["TUR_eta"] / (2 * df["TUR_nu"] ** 2)
    mach = []
    try:
        import CoolProp.CoolProp as CP
    except ImportError:
        CP = None
    for _, r in df.iterrows():
        try:
            p7 = r["p7 (MPa)"] * 1e6
            s7 = CP.PropsSI("S", "T", r["T7 (C)"] + K, "P", p7, "CO2")
            a = CP.PropsSI("A", "P", p7 / r["TUR_beta"], "S", s7, "CO2")
            mach.append(r["TUR_Cs"] / a)
        except Exception:
            mach.append(np.nan)
    df["TUR_Mach0"] = mach
    return df


def record(T, s):
    r = {"T_gas (C)": T, "converged": bool(s["converged"]), "residual": s["max_residual"], "time (s)": s["time_total"],
         "m (kg/s)": s["m"], "x_rc": s["x"], "T7 (C)": s["T7"] - K, "T1 (C)": s["T1"] - K, "p2 (MPa)": s["p2"] / 1e6, "p7 (MPa)": s["p7"] / 1e6,
         "p8 (MPa)": s["p8"] / 1e6, "W_turbine (MW)": s["W_t"] / 1e6, "W_MC (MW)": s["W_mc"] / 1e6, "W_RC (MW)": s["W_rc"] / 1e6,
         "W_net (MW)": s["W_net"] / 1e6, "W_net after aux (MW)": s["W_net_after_aux"] / 1e6, "eta (%)": s["eta_cycle"] * 100,
         "Q_heater (MW)": s["Q_heater"] / 1e6, "stack (C)": s["T_stack"] - K, "heater min dT (K)": s["hr"]["min_dT"],
         "LTR min dT (K)": s["ltr"]["min_dT"], "HTR min dT (K)": s["htr"]["min_dT"], "cooler min dT (K)": s["cool"]["min_dT"]}
    for k in FLAG_COLS:
        if k in s["flags"]:
            r[k] = int(s["flags"][k])
    r["MC overload"] = int(bool(s["mcp"].get("overload", 0)))           # not raised by the cycle code, read from the compressor result
    r["RC overload"] = int(bool(s["rcp"].get("overload", 0)))
    r.update(scalars("MC", s["mcp"]))
    r.update(scalars("RC", s["rcp"]))
    r.update(scalars("TUR", s["tb"]))
    r.update(scalars("HEAT", s["hr"]))
    r.update(scalars("LTR", s["ltr"]))
    r.update(scalars("HTR", s["htr"]))
    return add_derived(pd.DataFrame([r])).iloc[0].to_dict()


def violated(r):
    """List of indicators that are at or past their limit in this row."""
    v = [k for k in FLAG_COLS if r.get(k, 0)]
    for col, kind, lim, label in LIMITS:
        x = r.get(col)
        if x is not None and ((kind == "min" and x < lim) or (kind == "max" and x > lim)):
            v.append(label)
    return v


def make_figure(df, path):
    d = add_derived(df)
    d = d[d["converged"]].sort_values("T_gas (C)")
    fig, ax = plt.subplots(3, 5, figsize=(21, 12))
    panels = [("W_net after aux (MW)", "Net power after auxiliaries (MW)"), ("eta (%)", "Cycle efficiency (%)"), ("m (kg/s)", "CO$_2$ flow (kg/s)"),
              ("p2 (MPa)", "Main compressor outlet p$_2$ (MPa)"), ("stack (C)", "Stack temperature (°C)"), ("heater min dT (K)", "Heater minimum ΔT (K)"),
              (("LTR min dT (K)", "HTR min dT (K)"), "Recuperator minimum ΔT (K)"), ("MC_phi", "Main compressor flow coefficient φ"),
              ("TUR_eta", "Turbine isentropic efficiency"), ("TUR_nu", "Turbine velocity ratio U/C$_0$"),
              ("TUR_Mach0", "Nozzle Mach number (upper bound, full expansion)"), ("TUR_loading", "Blade loading ψ = w/U$^2$"),
              ("gen load (% of design)", "Generator load (% of design net power)"), ("T7 (C)", "Turbine inlet temperature T$_7$ (°C)")]
    lim = {c: (kind, v) for c, kind, v, _ in LIMITS}
    for a in ax.ravel()[len(panels):]:
        a.axis("off")
    for a, (col, lab) in zip(ax.ravel(), panels):
        if False:
            pass
        elif isinstance(col, tuple):
            for c, colr in zip(col, (BLUE, ORANGE)):
                a.plot(d["T_gas (C)"], d[c], marker="o", ms=4, lw=1.6, color=colr, label=c.split(" ")[0])
                a.axhline(lim[c][1], color=colr, lw=0.9, ls="-.")
            a.legend(frameon=False, fontsize=8)
        else:
            a.plot(d["T_gas (C)"], d[col], marker="o", ms=4, lw=1.6, color=BLUE)
            for c2, kind2, v2, _ in LIMITS:
                if c2 == col:
                    a.axhline(v2, color=RED, lw=0.9, ls="-.")
        if col in ("MC_phi", "TUR_Mach0", "TUR_loading"):
            des = d[(d["T_gas (C)"] - T_DESIGN).abs() < 1.0]
            if len(des) and col in des and des[col].notna().all():
                a.axhline(float(des[col].iloc[0]), color=GREY, lw=0.9, ls=":")       # design-point value
        a.axvline(T_DESIGN, color=GREY, lw=0.8, ls="--")
        a.set_xlabel("Gas inlet temperature (°C)")
        a.set_title(lab, fontsize=10)
        a.grid(alpha=0.3)
        a.invert_xaxis()
    fig.suptitle("Low gas temperature, no control: indicators and provisional limits (dash-dot = limit, dashed vertical = design)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def summary(df):
    d = add_derived(df).sort_values("T_gas (C)", ascending=False)
    print("\nFirst indicator to reach its limit (gas temperature going down):")
    first = {}
    for _, r in d.iterrows():
        if not r["converged"]:
            print(f"  {r['T_gas (C)']:.0f} C: not converged (residual {r['residual']:.0e}) - stopping the list here")
            break
        for name in violated(r):
            first.setdefault(name, r["T_gas (C)"])
    if first:
        for name, T in sorted(first.items(), key=lambda kv: -kv[1]):
            print(f"  {T:6.1f} C  {name}")
    else:
        print("  none of the indicators reached its limit in the range solved")
    cols = ["T_gas (C)", "T7 (C)", "m (kg/s)", "p2 (MPa)", "W_net after aux (MW)", "eta (%)", "stack (C)", "heater min dT (K)", "LTR min dT (K)", "HTR min dT (K)"]
    print("\n" + d[d["converged"]][cols].round(2).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--values", default="650,600,550,500,450,400,350", help="gas temperatures (C), solved in this order, each from the previous one")
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    root = HERE.parent.parent
    tab, fig = root / "tables" / "cycle_gas_T_limits.csv", root / "figures" / "cycle_gas_T_limits.png"
    tab.parent.mkdir(exist_ok=True)
    fig.parent.mkdir(exist_ok=True)
    df = pd.read_csv(tab) if tab.exists() else pd.DataFrame()
    if not a.figure_only:
        import design_point as dp
        from cycle_offdesign import OffDesignCycle
        res, hs, x = dp.load_design()
        cyc = OffDesignCycle(dp, res, hs, x)
        guess, t0 = cyc.u0, time.time()
        fails = 0
        for T in [float(v) for v in a.values.split(",")]:
            t1 = time.time()
            try:
                s = cyc.solve(T_gas=T + K, guess=guess)
            except Exception as err:
                print(f"  gas {T:.0f} C failed: {err}", flush=True)
                fails += 1
                if fails >= 2:
                    break
                continue
            r = record(T, s)
            if s["converged"]:
                guess, fails = s["u"][:7], 0
            else:
                fails += 1
            bad = violated(r)
            print(f"  gas {T:5.0f} C conv {s['converged']!s:5} res {s['max_residual']:.0e} {time.time() - t1:4.0f} s | T7 {r['T7 (C)']:5.1f} m {r['m (kg/s)']:5.2f} p2 {r['p2 (MPa)']:5.2f} "
                  f"net {r['W_net after aux (MW)']:5.2f} MW eta {r['eta (%)']:5.2f}% stack {r['stack (C)']:5.1f} heater dT {r['heater min dT (K)']:5.1f} "
                  f"LTR dT {r['LTR min dT (K)']:4.1f} HTR dT {r['HTR min dT (K)']:4.1f} | {', '.join(bad) or 'no limit reached'}", flush=True)
            if len(df):
                df = df[df["T_gas (C)"].round(3) != round(T, 3)]
            df = pd.concat([df, pd.DataFrame([r])], ignore_index=True).sort_values("T_gas (C)", ascending=False)
            df.to_csv(tab, index=False)
            make_figure(df, fig)
            if fails >= 2:
                print("  two points in a row did not converge: stopping", flush=True)
                break
        print(f"\nsolved in {time.time() - t0:.0f} s")
    if not len(df):
        print("no data yet")
        return
    make_figure(df, fig)
    summary(df)
    print(f"\nwrote {tab}\nwrote {fig}")


if __name__ == "__main__":
    main()
