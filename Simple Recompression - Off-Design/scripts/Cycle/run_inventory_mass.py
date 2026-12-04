"""CO2 inventory change of the loop under inventory control (wet bulb 20-35 C) and first sizing of a storage tank.

For every inventory-control point of tables/wet_bulb_study.csv (scenario 'inventory', p1 from the table) the cycle is solved again to get the
state points; the CO2 mass held in the loop is the sum of (volume x mean density) of each component, split into
  low-pressure side  : HTR hot side (states 8-9), LTR hot side (9-10), cooler (10-1)
  high-pressure side : LTR cold side (2-3), HTR cold side (5-6), heater (6-7)
The mass added to the loop relative to the design point (wet bulb 20 C) is the mass the tank must supply. Then:
  tank volume  : the mass stored as saturated liquid at --T-tank (default 20 C, about 5.7 MPa, below the lowest loop p1 so that CO2 returns
                 to the tank through a valve alone), with --fill filling fraction (default 0.8)
  transfer rate: for a wet-bulb ramp of --ramp K/h (default 2) at the slope of the loop mass over the wet bulb
VOLUMES (m3) are HAND ESTIMATES from the documented geometry, not read from the component models (replace them when the real values are known):
  cooler  : 85,843 semicircular channels, d = 2.0 mm, length 1.120 m
  HTR/LTR : 173,757 channels per side, d = 1.9 mm (recuperator_reference_data.csv, Nikitin et al. 2006 Heatric PCHE; the same d and channel count
            on both sides in the model), channel length 0.48 m / 0.68 m = the length of the zigzag FLOW PATH (core length is about 0.405 m /
            0.573 m = path x cos 32.5 deg), so no further zigzag correction is needed. (Until 4 Dec 2026 this script used d = 2.0 mm: 10 % too much.)
  heater  : 11,686 m of tube, d_i = 20 mm
  headers and manifolds: --header-frac (default 0.15) of the channel volume of each exchanger. ASSUMPTION, no data.
  piping: SIZED BY VELOCITY (m_dot / (rho v)) at the design point for the lengths and velocities of PIPES below (a compact skid: ASSUMPTIONS, to
          be replaced by the real layout); --len-scale multiplies all lengths (0.5 and 2 give the range); --no-pipes switches them off.
  casings: turbine --casing-turbine (default 0.5 m3) and each compressor --casing-comp (default 0.15 m3) at the mean density of their end states.
           ASSUMPTIONS (no machine data).
  --pipe-lp / --pipe-hp still add extra volume (m3) at the mean state of that side.
Mean density of a component = mean of the densities at its two end states (the cooler crosses the cp peak, so this is approximate).
Output: tables/inventory_mass.csv and a printed table.
Run from the repository folder (needs tables/wet_bulb_study.csv):
  python "Simple Recompression - Off-Design/scripts/Cycle/run_inventory_mass.py"
  optional: --T-tank 20 --fill 0.8 --ramp 2 --pipe-lp 0 --pipe-hp 0"""
import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
from CoolProp.CoolProp import PropsSI

ROOT = HERE.parent.parent
K = 273.15
A_SEMI = lambda d: math.pi * d * d / 8.0                      # semicircular channel area (m2)
V_COOLER = 85843 * A_SEMI(2.0e-3) * 1.120
V_HTR = 173757 * A_SEMI(1.9e-3) * 0.48
V_LTR = 173757 * A_SEMI(1.9e-3) * 0.68
V_HEATER = 11686.0 * math.pi / 4.0 * 0.020 ** 2


# (name, side, state(s) for the density, flow: m = turbine flow, mc = main compressor flow (1-x) m, rc = recompressor flow x m, length m, velocity m/s)
# lengths and velocities: ASSUMPTIONS for a compact skid (dense lines 4-6 m/s, hot gas lines 15-25 m/s), to be replaced by the real layout
PIPES = [("turbine outlet to HTR", "LP", (8,), "m", 4.0, 25.0), ("HTR to LTR, hot side", "LP", (9,), "m", 3.0, 25.0),
         ("LTR hot outlet to cooler", "LP", (10,), "mc", 4.0, 25.0), ("cooler to main compressor", "LP", (1,), "mc", 4.0, 4.0),
         ("recompressor suction", "LP", (10,), "rc", 4.0, 25.0), ("main compressor to LTR", "HP", (2,), "mc", 4.0, 5.0),
         ("recompressor discharge to mixing", "HP", (4, 3), "rc", 4.0, 6.0), ("mixing to HTR", "HP", (5,), "m", 4.0, 6.0),
         ("HTR to heater", "HP", (6,), "m", 3.0, 6.0), ("heater to turbine", "HP", (7,), "m", 6.0, 15.0)]
CASINGS = [("turbine", (7, 8)), ("main compressor", (1, 2)), ("recompressor", (10, 4))]


def rho_at(st, keys):
    for k in keys:
        if k in st:
            return rho(st[k])
    raise KeyError(keys)


def size_pipes(st, m, x, scale):
    """Pipe volumes (m3) from velocity sizing at the design point: V = m_dot / (rho v) L. Returns a list of dicts."""
    out = []
    for name, side, keys, fl, L, v in PIPES:
        flow = {"m": m, "mc": (1.0 - x) * m, "rc": x * m}[fl]
        r = rho_at(st, keys)
        A = flow / (r * v)
        out.append({"name": name, "side": side, "keys": keys, "L (m)": L * scale, "v (m/s)": v, "rho (kg/m3)": r, "ID (mm)": 1e3 * math.sqrt(4.0 * A / math.pi),
                    "V (m3)": A * L * scale})
    return out


def rho(s):
    return PropsSI("D", "H", s["h"], "P", s["p"], "CO2")


def mean_rho(sa, sb):
    return 0.5 * (rho(sa) + rho(sb))


def loop_mass(st, pipe_lp, pipe_hp, hdr=0.0, pipes=(), casing_t=0.0, casing_c=0.0):
    """Mass (kg) on the low-pressure side, the high-pressure side and in pipes and casings (the pipes carry their own side label in the table)."""
    f = 1.0 + hdr                                                # headers and manifolds: a fraction of the channel volume of each exchanger
    lp = f * (V_HTR * mean_rho(st[8], st[9]) + V_LTR * mean_rho(st[9], st[10]) + V_COOLER * mean_rho(st[10], st[1]))
    hp = f * (V_LTR * mean_rho(st[2], st[3]) + V_HTR * mean_rho(st[5], st[6])) + V_HEATER * mean_rho(st[6], st[7])
    lp += pipe_lp * mean_rho(st[10], st[1])
    hp += pipe_hp * mean_rho(st[2], st[7])
    extra = 0.0
    for p_ in pipes:
        extra += p_["V (m3)"] * rho_at(st, p_["keys"])
    for (nm, keys), vol in zip(CASINGS, (casing_t, casing_c, casing_c)):
        ks = [k for k in keys if k in st]
        extra += vol * (sum(rho(st[k]) for k in ks) / len(ks))
    return lp, hp, extra


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--T-tank", type=float, default=20.0, help="storage tank temperature (C), saturated liquid")
    ap.add_argument("--fill", type=float, default=0.8)
    ap.add_argument("--ramp", type=float, default=2.0, help="wet-bulb ramp rate (K/h)")
    ap.add_argument("--pipe-lp", type=float, default=0.0, help="extra low-pressure volume (m3)")
    ap.add_argument("--pipe-hp", type=float, default=0.0, help="extra high-pressure volume (m3)")
    ap.add_argument("--no-pipes", action="store_true", help="do not add the velocity-sized pipes, headers and casings")
    ap.add_argument("--len-scale", type=float, default=1.0, help="multiplier on all pipe lengths (0.5 and 2 give the range)")
    ap.add_argument("--header-frac", type=float, default=0.15, help="header and manifold volume as a fraction of the channel volume of each exchanger")
    ap.add_argument("--casing-turbine", type=float, default=0.5, help="turbine casing internal volume (m3)")
    ap.add_argument("--casing-comp", type=float, default=0.15, help="internal volume of each compressor casing (m3)")
    a = ap.parse_args()
    import design_point as dp
    from cycle_offdesign import OffDesignCycle
    tab = pd.read_csv(ROOT / "tables" / "wet_bulb_study.csv")
    tab = tab[(tab["scenario"] == "inventory") & (tab["converged"] == True)].sort_values("T_wb (C)")  # noqa: E712
    res, hs, x = dp.load_design()
    cyc = OffDesignCycle(dp, res, hs, x)
    rows, guess, pipes = [], cyc.u0, []
    hdr, ct, cc = (0.0, 0.0, 0.0) if a.no_pipes else (a.header_frac, a.casing_turbine, a.casing_comp)
    for _, r in tab.iterrows():
        s = cyc.solve(T_wb=float(r["T_wb (C)"]), p1=float(r["p1 (MPa)"]) * 1e6, guess=guess)
        if not s["converged"]:
            print(f"wb {r['T_wb (C)']}: not converged")
            continue
        guess = s["u"][:7]
        if not pipes and not a.no_pipes:                           # the pipes are sized once, at the first point (design wet bulb), and keep their volume
            pipes = size_pipes(s["st"], s["m"], s["x"], a.len_scale)
        lp, hp, ex = loop_mass(s["st"], a.pipe_lp, a.pipe_hp, hdr, pipes, ct, cc)
        rows.append({"T_wb (C)": r["T_wb (C)"], "p1 (MPa)": r["p1 (MPa)"], "T1 (C)": s["T1"] - K, "rho1 (kg/m3)": rho(s["st"][1]),
                     "LP side (kg)": lp, "HP side (kg)": hp, "pipes and casings (kg)": ex, "loop total (kg)": lp + hp + ex})
    df = pd.DataFrame(rows)
    base = df.iloc[0]
    df["added vs 20 C (kg)"] = df["loop total (kg)"] - base["loop total (kg)"]
    df["added (%)"] = 100.0 * df["added vs 20 C (kg)"] / base["loop total (kg)"]
    rho_l = PropsSI("D", "T", a.T_tank + K, "Q", 0, "CO2")
    p_tank = PropsSI("P", "T", a.T_tank + K, "Q", 0, "CO2") / 1e6
    df["tank volume (m3)"] = df["added vs 20 C (kg)"] / (rho_l * a.fill)
    slope = np.polyfit(df["T_wb (C)"], df["loop total (kg)"], 1)[0]           # kg per K of wet bulb
    df.to_csv(ROOT / "tables" / "inventory_mass.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(f"Component volumes (m3): cooler {V_COOLER:.3f}, HTR side {V_HTR:.3f} (d 1.9 mm), LTR side {V_LTR:.3f} (d 1.9 mm), heater {V_HEATER:.2f}; "
          f"headers +{hdr:.0%} of the exchanger channel volume; extra pipes: LP {a.pipe_lp}, HP {a.pipe_hp}")
    if pipes:
        print(f"\nPipes sized by velocity at the design point (length scale {a.len_scale:g}; ASSUMED lengths and velocities):")
        print(pd.DataFrame([{k: v for k, v in p_.items() if k != "keys"} for p_ in pipes]).round(3).to_string(index=False))
        print(f"  total pipe volume {sum(p_['V (m3)'] for p_ in pipes):.2f} m3; casings: turbine {ct} m3, compressors {cc} m3 each\n")
    print(df.round(2).to_string(index=False))
    print(f"\nTank: saturated liquid at {a.T_tank:.0f} C ({p_tank:.2f} MPa, {rho_l:.0f} kg/m3), fill {a.fill:.0%}.")
    print(f"Loop mass slope {slope:.1f} kg per K of wet bulb; for a ramp of {a.ramp:.1f} K/h the transfer rate is {slope * a.ramp / 3600.0 * 1000:.1f} g/s "
          f"({slope * a.ramp:.1f} kg/h).")
    print(f"wrote {ROOT / 'tables' / 'inventory_mass.csv'}")


if __name__ == "__main__":
    main()
