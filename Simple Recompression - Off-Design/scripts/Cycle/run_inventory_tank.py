"""Sizing of the CO2 inventory accumulator: a dense-phase tank at a controlled temperature, connected to both sides of the loop.

Layout (all passive, no pump, no venting):
  V_out : high-pressure tap (main compressor outlet, p2 = 25 MPa) -> tank   (CO2 leaves the loop when the weather warms)
  V_in  : tank -> low-pressure side (main compressor inlet, p1)             (CO2 returns when the weather cools)
  Flow in either direction needs the tank pressure inside a window:
    p_low  = p1_max + dp_in   (so that V_in can feed the low side at its highest p1)
    p_high = p2    - dp_out   (so that V_out can fill the tank from the high side)
  The tank is thermostatted at --T-tank (insulation plus heat tracing) because an ambient-temperature tank cannot cover the window (CO2 is
  denser at p_low and 0 C than at p_high and 45 C).
Sizing: the tank must take the mass dm (the largest inventory change of tables/inventory_mass.csv, times --margin for the volumes not yet
known: piping, headers, casings) between the pressures p_low and p_high:  V >= dm / (rho(p_high, T_tank) - rho(p_low, T_tank)).
The initial charge M0 is the mass that gives p_low at T_tank; the tank is then full at M0 + dm (p_high).
For comparison: hydraulic power of a liquid pump that would return the same CO2 (the option NOT chosen).
Run from the repository folder (needs tables/inventory_mass.csv):
  python "Simple Recompression - Off-Design/scripts/Cycle/run_inventory_tank.py"
  optional: --T-tank 40 --dp-in 1.0 --dp-out 2.0 --margin 3 --p2 25"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
import pandas as pd
from CoolProp.CoolProp import PropsSI

K = 273.15


def rho(p_mpa, t_c):
    return PropsSI("D", "T", t_c + K, "P", p_mpa * 1e6, "CO2")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--T-tank", type=float, default=40.0, help="thermostatted tank temperature (C)")
    ap.add_argument("--dp-in", type=float, default=1.0, help="pressure margin tank above the highest p1 (MPa)")
    ap.add_argument("--dp-out", type=float, default=2.0, help="pressure margin tank below p2 (MPa)")
    ap.add_argument("--p2", type=float, default=25.0)
    ap.add_argument("--margin", type=float, default=3.0, help="factor on the mass change for the volumes not yet included (piping etc.)")
    ap.add_argument("--ramp", type=float, default=2.0, help="wet-bulb ramp (K/h)")
    a = ap.parse_args()
    t = pd.read_csv(ROOT / "tables" / "inventory_mass.csv")
    dm_calc = float(t["added vs 20 C (kg)"].abs().max())
    p1_max = float(t["p1 (MPa)"].max())
    dm = dm_calc * a.margin
    p_low, p_high = p1_max + a.dp_in, a.p2 - a.dp_out
    print(f"Mass change from the table: {dm_calc:.1f} kg (p1 max {p1_max:.2f} MPa); design mass {dm:.1f} kg with margin {a.margin:g}")
    print(f"Tank pressure window {p_low:.2f}-{p_high:.2f} MPa\n")
    print("T_tank (C) | rho(p_low) | rho(p_high) | V_min (m3) | V with margin (m3) | M0 (kg) | M0+dm (kg)")
    for tt in [20, 30, 35, 40, 50, 60]:
        d = rho(p_high, tt) - rho(p_low, tt)
        if d <= 0:
            print(f"{tt:9.0f}  | window gives no usable density difference")
            continue
        v = dm_calc / d
        vm = dm / d
        m0 = vm * rho(p_low, tt)
        flag = "  <-- selected" if abs(tt - a.T_tank) < 1e-9 else ""
        print(f"{tt:9.0f}  | {rho(p_low, tt):10.1f} | {rho(p_high, tt):11.1f} | {v:10.3f} | {vm:18.3f} | {m0:7.0f} | {m0 + dm:10.0f}{flag}")
    d = rho(p_high, a.T_tank) - rho(p_low, a.T_tank)
    if d > 0:
        vm = dm / d
        print(f"\nSelected: T_tank {a.T_tank:.0f} C, volume {vm:.2f} m3 (rated above p2 = {a.p2:.0f} MPa, same class as the high-pressure side), "
              f"initial charge {vm * rho(p_low, a.T_tank):.0f} kg")
    # liquid-pump alternative (not chosen): hydraulic power for the same transfer
    rho_l = PropsSI("D", "T", 20 + K, "Q", 0, "CO2")
    slope = float(abs(pd.Series(t["added vs 20 C (kg)"]).iloc[-1]) / (t["T_wb (C)"].iloc[-1] - t["T_wb (C)"].iloc[0]))
    mdot = slope * a.ramp / 3600.0
    print(f"\nPump alternative: transfer {mdot * 1000:.1f} g/s at {a.ramp:g} K/h; hydraulic power for lifting liquid from 5.7 MPa to {p1_max:.2f} MPa: "
          f"{mdot * (p1_max - 5.73) * 1e6 / rho_l:.1f} W (small, but needs a cryogenic-type pump, subcooling and NPSH)")


if __name__ == "__main__":
    main()
