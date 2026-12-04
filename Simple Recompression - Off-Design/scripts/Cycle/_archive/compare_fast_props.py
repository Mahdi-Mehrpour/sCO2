"""Does the spline-based k and cp change the results, and how much faster is it? The same cycle is built and solved twice:
CoolProp for k and cp (FAST = False) and the spline tables (FAST = True). Cases: the design point (no control) and the wet-bulb 15 C
case with T1 held by the tower fan. Prints the key results, their differences and the run times. Console only; the first run builds
the k tables (about 15 s). Run from the repository folder:
  python "Simple Recompression - Off-Design/scripts/Cycle/compare_fast_props.py"     (optional: --wb 15)"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for sub in ("Cooler", "LTR & HTR"):
    sys.path.insert(0, str(SCRIPTS / sub))
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))

import design_point as dp
import recuperator as rcp
import water_cooler as wc
from cycle_offdesign import OffDesignCycle, K

KEYS = [("m (kg/s)", lambda s: s["m"]), ("x", lambda s: s["x"]), ("T1 (C)", lambda s: s["T1"] - K), ("p2 (MPa)", lambda s: s["p2"] / 1e6),
        ("W_net (MW)", lambda s: s["W_net"] / 1e6), ("eta (%)", lambda s: s["eta_cycle"] * 100), ("aux (kW)", lambda s: s["W_aux"] / 1e3),
        ("net after aux (MW)", lambda s: s["W_net_after_aux"] / 1e6), ("r_cool", lambda s: s["r_cool"]),
        ("LTR min dT (K)", lambda s: s["ltr"]["min_dT"]), ("HTR min dT (K)", lambda s: s["htr"]["min_dT"]), ("T_stack (C)", lambda s: s["T_stack"] - K)]


def run(fast, wb):
    rcp.CO2Table.FAST = fast
    wc.CO2Table.FAST = fast
    res, hs, x = dp.load_design()
    t0 = time.time()
    cyc = OffDesignCycle(dp, res, hs, x)
    t_build = time.time() - t0
    t1 = res["states"][1]["T"]
    out = {}
    for label, kw in (("design point", {}), (f"wet bulb {wb:g} C, fan holds T1", {"T_wb": wb, "hold_T1": t1, "cool_mode": "fan"})):
        cyc.last_u = cyc.u0.copy()
        t0 = time.time()
        s = cyc.solve(**kw)
        out[label] = (s, time.time() - t0)
    return out, t_build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wb", type=float, default=15.0)
    a = ap.parse_args()
    slow, tb_s = run(False, a.wb)
    fast, tb_f = run(True, a.wb)
    print(f"\nBuild of the model: CoolProp {tb_s:.1f} s, splines {tb_f:.1f} s (the first spline run also builds the k tables)")
    for label in slow:
        s0, t0 = slow[label]
        s1, t1 = fast[label]
        print(f"\n{label}: converged {s0['converged']} / {s1['converged']}; evaluations {s0['n_eval_total']} / {s1['n_eval_total']}; "
              f"time {t0:.0f} s / {t1:.0f} s (speed-up {t0 / t1:.1f}x)")
        print(f"  {'':22s}{'CoolProp':>12s}{'splines':>12s}{'difference':>14s}")
        for k, f in KEYS:
            v0, v1 = f(s0), f(s1)
            print(f"  {k:22s}{v0:12.5f}{v1:12.5f}{v1 - v0:+14.2e}")


if __name__ == "__main__":
    main()
