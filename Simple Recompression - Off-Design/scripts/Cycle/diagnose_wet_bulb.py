"""Diagnosis of the solver stalls at low wet bulb (10 and 15 C): which step fails, and where.

For each wet bulb the same point is solved in three ways, each started from the design point:
  1  no control        : fan and water at design flow, nothing adjusted (the first step of every controlled solve);
  2  fan only          : tower air flow holds T1 = 32 C, water at design flow (the strategy of the earlier sweeps);
  3  water + air       : both flows scaled together at constant L/G hold T1 = 32 C (the strategy of the component check).
For every solve the script prints convergence, the largest residual and which of the seven closure equations carries it, the controls,
T1, p2, m, x, the compressor flags (surge, overload, validity) and the cooler result. Console output only; nothing is written.
Run from the repository folder:
  python "Simple Recompression - Off-Design/scripts/Cycle/diagnose_wet_bulb.py"
  optional: --wb 15,10"""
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

EQ = ["turbine flow - m", "p4 - p3", "h8 turbine", "h9 HTR hot out", "p9 HTR hot out", "h10 LTR hot out", "p10 LTR - cooler", "control"]


def fmt(v, nd=4):
    """Number, or a list of numbers (the recompressor reports one value per stage), or anything else as it is."""
    if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool):
        return f"{v:.{nd}f}"
    if isinstance(v, (tuple, list, np.ndarray)):
        return "[" + ", ".join(fmt(q, nd) for q in v) + "]"
    return str(v)


def report(label, s, dt):
    if s is None:
        print(f"  {label}: exception, no result [{dt:.0f} s]")
        return
    r = np.asarray(s["residual"], float)
    k = int(np.argmax(np.abs(r)))
    print(f"  {label}: converged {s['converged']}, max residual {s['max_residual']:.1e} ({EQ[min(k, 7)]}), {s['n_eval_total']} evals, {dt:.0f} s")
    print(f"     residuals {np.array2string(r, precision=1, floatmode='fixed')}")
    print(f"     controls {s['controls']}, at bound {s['at_bound']}, r_cool {s['r_cool']:.3f}")
    print(f"     m {s['m']:.2f} kg/s, x {s['x']:.4f}, T1 {s['T1'] - K:.2f} C, T7 {s['T7'] - K:.1f} C, p2 {s['p2'] / 1e6:.2f} MPa, net {s['W_net'] / 1e6:.3f} MW")
    for tag, c in (("MC", s["mcp"]), ("RC", s["rcp"])):
        print(f"     {tag}: phi {fmt(c.get('phi'))}, eta {fmt(c.get('eta'), 3)}, surge {c.get('surge')}, overload {c.get('overload')}, "
              f"outside {c.get('outside')}, valid {c.get('valid')}")
    cl = s["cool"]
    print(f"     cooler: T1 {cl['T1'] - K:.2f} C, duty {cl['Q'] / 1e6:.2f} MW, min dT {cl['min_dT']:.2f} K, approach {cl['approach']:.2f} K, "
          f"aux {cl['P_aux'] / 1e3:.0f} kW, flags {s['flags']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wb", default="15,10")
    a = ap.parse_args()
    res, hs, x = dp.load_design()
    cyc = OffDesignCycle(dp, res, hs, x)
    t1 = res["states"][1]["T"]
    cases = [("1 no control", {}), ("2 fan only, T1 held", {"hold_T1": t1, "cool_mode": "fan"}), ("3 water + air, T1 held", {"hold_T1": t1, "cool_mode": "both"})]
    for wb in [float(v) for v in a.wb.split(",")]:
        print(f"\n=== wet bulb {wb:g} C ===")
        for label, kw in cases:
            cyc.last_u = cyc.u0.copy()
            t0 = time.time()
            try:
                s = cyc.solve(T_wb=wb, **kw)
            except Exception as err:
                print(f"  {label}: {type(err).__name__}: {err}")
                continue
            report(label, s, time.time() - t0)


if __name__ == "__main__":
    main()
