"""Which property lookups fall outside the spline grids (and therefore go to the slow CoolProp fallback)?
The profile shows about 19,000 CoolProp calls and a large own time in CO2Table.T of the recuperator table after the speed-up, which is
only possible if many (h, p) points lie outside the grid. This script wraps CO2Table.inside of the recuperator and cooler tables, solves one
uncontrolled cycle (wet bulb 15 C) and reports, per table, how many lookups were outside the grid, by which bound, and the range of the
offending enthalpies and pressures. Console only. Run from the repository folder:
  python "Simple Recompression - Off-Design/scripts/Cycle/check_outside_grid.py"     (optional: --wb 15)"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for sub in ("Cooler", "LTR & HTR"):
    sys.path.insert(0, str(SCRIPTS / sub))
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))

import numpy as np

import design_point as dp
import recuperator as rcp
import water_cooler as wc
from cycle_offdesign import OffDesignCycle


def wrap(cls, log):
    orig = cls.inside

    def inside(self, h, p):
        ok = orig(self, h, p)
        log["n"] += 1
        if not ok:
            log["out"].append((h, p, self.H[0], self.H[-1], self.P[0], self.P[-1]))
        return ok
    cls.inside = inside


def report(name, log):
    out = np.array(log["out"]) if log["out"] else np.zeros((0, 6))
    print(f"\n{name}: {log['n']} lookups, {len(out)} outside the grid ({len(out) / max(log['n'], 1) * 100:.1f} %)")
    if len(out):
        h, p, h0, h1, p0, p1 = out.T
        print(f"  grid: h {h0[0] / 1e3:.0f} to {h1[0] / 1e3:.0f} kJ/kg, p {p0[0] / 1e6:.2f} to {p1[0] / 1e6:.2f} MPa")
        print(f"  h below grid {int((h < h0).sum())}, h above grid {int((h > h1).sum())}, p below grid {int((p < p0).sum())}, p above grid {int((p > p1).sum())}")
        print(f"  outside points: h {h.min() / 1e3:.1f} to {h.max() / 1e3:.1f} kJ/kg, p {p.min() / 1e6:.3f} to {p.max() / 1e6:.3f} MPa")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wb", type=float, default=15.0)
    a = ap.parse_args()
    lr, lc = {"n": 0, "out": []}, {"n": 0, "out": []}
    wrap(rcp.CO2Table, lr)
    wrap(wc.CO2Table, lc)
    res, hs, x = dp.load_design()
    cyc = OffDesignCycle(dp, res, hs, x)
    lr["n"], lr["out"], lc["n"], lc["out"] = 0, [], 0, []            # count the solve only, not the construction
    cyc.solve(T_wb=a.wb)
    report("Recuperator table (also used by the heater)", lr)
    report("Cooler table", lc)


if __name__ == "__main__":
    main()
