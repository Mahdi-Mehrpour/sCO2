"""Can the slow CoolProp calls in the segment loops be replaced by spline tables? (profile: k and cp from PropsSI are about 60 % of the run time)
For the cooler table and the recuperator table (the existing cached grids in h and p) this script builds
  - a spline of the thermal conductivity k(h, p)
  - a spline of cp(h, p)
  - cp from the temperature spline, cp = 1 / (dT/dh) at constant p (analytic derivative of the T table)
and compares them with CoolProp at random points of the operating range (maximum, 99th percentile and mean relative error), then times
one CoolProp k + cp pair, one scalar spline evaluation and a direct call of the fitpack routine. Console only. Run from the repository folder:
  python "Simple Recompression - Off-Design/scripts/Cycle/check_fast_props.py"     (takes about a minute: it builds the k and cp tables)"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for sub in ("Cooler", "LTR & HTR"):
    sys.path.insert(0, str(SCRIPTS / sub))
sys.path.insert(0, str(SCRIPTS))

import numpy as np
from CoolProp.CoolProp import PropsSI
from scipy.interpolate import RectBivariateSpline

import design_point as dp
import recuperator as rcp
import water_cooler as wc


def extra_tables(tab):
    """Splines of k and cp on the grid of an existing CO2Table (nan points are filled with the neighbour at lower h)."""
    Z = {k: np.full((len(tab.H), len(tab.P)), np.nan) for k in ("L", "C")}
    for j, p in enumerate(tab.P):
        for i, h in enumerate(tab.H):
            for k in Z:
                try:
                    Z[k][i, j] = PropsSI(k, "H", h, "P", p, "CO2")
                except ValueError:
                    pass
    for k in Z:
        for i in range(1, len(tab.H)):
            bad = np.isnan(Z[k][i])
            Z[k][i][bad] = Z[k][i - 1][bad]
        Z[k][0][np.isnan(Z[k][0])] = Z[k][1][np.isnan(Z[k][0])]
    return {k: RectBivariateSpline(tab.H, tab.P, Z[k], kx=3, ky=3) for k in Z}


def compare(name, tab, h_rng, p_rng, n=2000):
    t0 = time.time()
    sp = extra_tables(tab)
    print(f"\n{name}: grid {len(tab.H)} x {len(tab.P)}, k and cp tables built in {time.time() - t0:.0f} s")
    rng = np.random.default_rng(1)
    h, p = rng.uniform(*h_rng, n), rng.uniform(*p_rng, n)
    ref = {k: [] for k in ("L", "C")}
    keep = []
    for i, (a, b) in enumerate(zip(h, p)):
        try:
            ref["L"].append(PropsSI("L", "H", a, "P", b, "CO2"))
            ref["C"].append(PropsSI("C", "H", a, "P", b, "CO2"))
            keep.append(i)
        except ValueError:
            pass
    h, p = h[keep], p[keep]
    k_ref, c_ref = np.array(ref["L"]), np.array(ref["C"])
    cand = {"k, spline of k": (sp["L"].ev(h, p), k_ref), "cp, spline of cp": (sp["C"].ev(h, p), c_ref),
            "cp, 1/(dT/dh) of the T table": (1.0 / tab.sp["T"].ev(h, p, dx=1), c_ref)}
    for label, (v, r) in cand.items():
        e = np.abs(v / r - 1.0) * 100
        print(f"  {label:30s} max {e.max():7.3f} %   99th pct {np.percentile(e, 99):6.3f} %   mean {e.mean():6.4f} %")
    # timing
    t0 = time.time()
    for a, b in zip(h[:400], p[:400]):
        PropsSI("L", "H", a, "P", b, "CO2")
        PropsSI("C", "H", a, "P", b, "CO2")
    t_cp = (time.time() - t0) / 400 * 1e6
    t0 = time.time()
    for a, b in zip(h[:1500], p[:1500]):
        float(tab.sp["T"].ev(a, b))
    t_sp = (time.time() - t0) / 1500 * 1e6
    try:
        from scipy.interpolate import _fitpack
        tx, ty, c = tab.sp["T"].tck
        kx, ky = tab.sp["T"].degrees
        t0 = time.time()
        for a, b in zip(h[:1500], p[:1500]):
            _fitpack.bispeu(tx, ty, c, kx, ky, np.array([a]), np.array([b]))
        t_bp = (time.time() - t0) / 1500 * 1e6
    except Exception as err:
        t_bp = float("nan")
        print("  direct fitpack call not available:", type(err).__name__, err)
    print(f"  time per call: CoolProp k + cp pair {t_cp:.0f} us; scalar spline ev {t_sp:.0f} us; direct fitpack {t_bp:.0f} us")


def main():
    cool = wc.CO2Table(dp.TABLES / "co2_cooler_table.npz")
    compare("Cooler table", cool, (260e3, 520e3), (7.6e6, 9.5e6))
    rec = rcp.CO2Table(dp.TABLES / "co2_recuperator_table.npz")
    compare("Recuperator table", rec, (300e3, 900e3), (7.6e6, 25.5e6))


if __name__ == "__main__":
    main()
