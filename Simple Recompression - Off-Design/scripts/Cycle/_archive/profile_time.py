"""Where does the time go? One uncontrolled cycle solve (wet bulb 15 C) under cProfile.
Prints (1) the share of each component from the model's own timers, (2) the cost of one cycle evaluation, (3) the functions with the
largest own time and the CoolProp call count. Console only. Run from the repository folder:
  python "Simple Recompression - Off-Design/scripts/Cycle/profile_time.py"     (optional: --wb 15)"""
import argparse
import cProfile
import pstats
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import design_point as dp
from cycle_offdesign import OffDesignCycle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wb", type=float, default=15.0)
    a = ap.parse_args()
    res, hs, x = dp.load_design()
    cyc = OffDesignCycle(dp, res, hs, x)
    cyc.solve()                                                   # warm-up (design point), not timed
    cyc.last_u, cyc.timers = cyc.u0.copy(), {}
    t0 = time.time()
    s = cyc.solve(T_wb=a.wb)
    dt = time.time() - t0
    n = s["n_eval_total"]
    print(f"\nWithout profiler: {n} cycle evaluations, {dt:.1f} s, {dt / n * 1e3:.0f} ms per evaluation\n")
    tm = s["timers"]
    tot = sum(tm.values())
    print("Share of each component (model timers, this solve)")
    for k, v in sorted(tm.items(), key=lambda kv: -kv[1]):
        print(f"  {k:18s} {v:7.1f} s  {v / tot * 100:5.1f} %  {v / n * 1e3:7.1f} ms per evaluation")
    cyc.last_u, cyc.timers = cyc.u0.copy(), {}
    pr = cProfile.Profile()
    pr.enable()
    cyc.solve(T_wb=a.wb)
    pr.disable()
    st = pstats.Stats(pr)
    st.sort_stats("tottime")
    print("\nFunctions with the largest own time (cProfile, slower than the run above)")
    st.print_stats(18)
    for (f, l, name), (cc, nc, tt, ct, _) in st.stats.items():
        if "PropsSI" in name:
            print(f"CoolProp PropsSI: {nc} calls, {tt:.1f} s own time ({tt / nc * 1e6:.0f} microseconds per call)")


if __name__ == "__main__":
    main()
