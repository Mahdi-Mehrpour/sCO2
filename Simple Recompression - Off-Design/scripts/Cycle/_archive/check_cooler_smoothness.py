"""Is the cooler + tower response T1(r_cool) smooth and reproducible? (cause of the solver stalls at low wet bulb)

The cycle solver finds the cooler flow factor r_cool that holds T1 = 32 C with a finite-difference Jacobian (step 1e-3 in r_cool). If T1(r_cool)
carries numerical noise or kinks of the size of that step (T1 changes by about 3e-4 K per step), the Jacobian is wrong and the solve stalls just
short of convergence. This script isolates the cooler from the cycle: design CO2 state at the cooler inlet, wet bulb 15 C, r_cool scanned
from 0.78 to 0.90 for the two strategies (fan only: water at design flow; water + air together).
  A  reproducibility: the same point solved from different start values of the water outlet temperature, loose (1e-4) and tight (1e-8) tolerance
  B  smoothness: T1 on a fine grid with the loose tolerance (as the cycle uses it), first and second differences, and the deviation from the
     tight-tolerance values
Console output only. Run from the repository folder:
  python "Simple Recompression - Off-Design/scripts/Cycle/check_cooler_smoothness.py"
  optional: --wb 15"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np

import design_point as dp
from cycle_offdesign import OffDesignCycle, K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wb", type=float, default=15.0)
    a = ap.parse_args()
    res, hs, x = dp.load_design()
    cyc = OffDesignCycle(dp, res, hs, x)
    cl, st = cyc.cooler, res["states"]
    h10, p1, mc = st[10]["h"], st[1]["p"], (1.0 - x) * hs["m_co2"]

    def T1(r, mode, tol, it, T0=None):
        rw = 1.0 if mode == "fan" else r
        s = cl.solve_coupled(a.wb, rw * cl.m_w_des, r * cl.m_air_des, h10, p1, mc, tol=tol, max_iter=it, T_w_out0=T0)
        return s["T1"] - K

    print(f"wet bulb {a.wb:g} C, design CO2 state at the cooler inlet\n")
    print("A  Same point, different start of the water-loop iteration (T1 in C; spread = max - min)")
    for mode in ("fan", "both"):
        r = 0.83 if mode == "fan" else 0.86
        for tol, it in ((1e-4, 25), (1e-8, 80)):
            v = [T1(r, mode, tol, it, T0) for T0 in (None, cl.T_w_out_des - 3.0, cl.T_w_out_des, cl.T_w_out_des + 3.0)]
            print(f"   {mode:4s} r {r:.2f} tol {tol:.0e}: " + ", ".join(f"{q:.5f}" for q in v) + f"   spread {max(v) - min(v):.1e} K")

    print("\nB  T1 against r_cool (loose tolerance as in the cycle; dev = loose - tight)")
    for mode in ("fan", "both"):
        rs = np.linspace(0.78, 0.90, 25)
        t0 = time.time()
        loose = np.array([T1(r, mode, 1e-4, 25) for r in rs])
        tight = np.array([T1(r, mode, 1e-8, 80) for r in rs])
        d1 = np.diff(tight) / np.diff(rs)
        d2 = np.diff(tight, 2)
        print(f"\n   {mode}: r, T1 loose, T1 tight, dev (K), slope dT1/dr (K per unit r, tight)   [{time.time() - t0:.0f} s]")
        for i, r in enumerate(rs):
            print(f"   {r:.3f}  {loose[i]:.5f}  {tight[i]:.5f}  {loose[i] - tight[i]:+.1e}  " + (f"{d1[i]:8.2f}" if i < len(d1) else ""))
        print(f"   largest |dev| {np.abs(loose - tight).max():.1e} K; slope range {d1.min():.2f} to {d1.max():.2f}; "
              f"largest |second difference| {np.abs(d2).max():.1e} K (a smooth curve gives about {abs(np.median(d2)):.1e})")


if __name__ == "__main__":
    main()
