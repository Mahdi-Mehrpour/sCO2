"""Why does the T1-control solve stall? Three ways of holding T1 = 32 C at a low wet bulb, same cycle, same cooler.
  A  as in the code: r_cool is an extra unknown of the 8x8 hybr solve (maxfev 120 per run)
  B  the same with maxfev 500 (is it only the evaluation budget?)
  C  nested: the cycle is solved with r_cool fixed (7 unknowns, the robust uncontrolled solve) and r_cool is found by a 1-D secant
     on T1(r_cool); every cycle solve starts from the previous one
For each: converged, T1, r_cool, number of cycle evaluations, time. Console only. Run from the repository folder:
  python "Simple Recompression - Off-Design/scripts/Cycle/test_control_solve.py"   (optional: --wb 15,10 --mode fan|both)"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import design_point as dp
from cycle_offdesign import OffDesignCycle, K


def nested(cyc, wb, mode, t1, r0=0.9, tol=2e-3):
    """Secant on r_cool; each evaluation is an uncontrolled cycle solve warm-started from the previous one."""
    n_eval, t0 = 0, time.time()
    cyc.last_u = cyc.u0.copy()
    hist = []

    def F(r):
        nonlocal n_eval
        s = cyc.solve(T_wb=wb, r_cool=r, cool_mode=mode)
        n_eval += s["n_eval_total"]
        hist.append((r, s))
        return (s["T1"] - t1) if s["converged"] else float("nan")
    r_a, f_a = r0, F(r0)
    r_b = r_a + f_a / 8.0                                   # T1 falls by about 8 K per unit r_cool (fan only)
    f_b = F(r_b)
    for _ in range(12):
        if abs(f_b) < tol or f_b != f_b:
            break
        r_c = r_b - f_b * (r_b - r_a) / (f_b - f_a)
        r_a, f_a, r_b, f_b = r_b, f_b, r_c, F(r_c)
    s = hist[-1][1]
    return s, n_eval, time.time() - t0, len(hist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wb", default="15,10")
    ap.add_argument("--mode", default="fan")
    a = ap.parse_args()
    res, hs, x = dp.load_design()
    cyc = OffDesignCycle(dp, res, hs, x)
    t1 = res["states"][1]["T"]
    for wb in [float(v) for v in a.wb.split(",")]:
        print(f"\n=== wet bulb {wb:g} C, cool_mode {a.mode} ===")
        for label, mf in (("A  8x8 hybr, maxfev 120", 120), ("B  8x8 hybr, maxfev 500", 500)):
            cyc.last_u = cyc.u0.copy()
            t0 = time.time()
            s = cyc.solve(T_wb=wb, hold_T1=t1, cool_mode=a.mode, maxfev=mf)
            print(f"  {label}: converged {s['converged']}, T1 {s['T1'] - K:.4f} C, r_cool {s['controls'].get('r_cool', float('nan')):.4f}, "
                  f"max residual {s['max_residual']:.1e}, {s['n_eval_total']} evals, {time.time() - t0:.0f} s")
        s, n, dt, k = nested(cyc, wb, a.mode, t1)
        print(f"  C  nested secant       : converged {s['converged']}, T1 {s['T1'] - K:.4f} C, r_cool {s['r_cool']:.4f}, "
              f"{k} cycle solves, {n} evals, {dt:.0f} s, aux {s['W_aux'] / 1e3:.1f} kW, net after aux {s['W_net_after_aux'] / 1e6:.4f} MW")


if __name__ == "__main__":
    main()
