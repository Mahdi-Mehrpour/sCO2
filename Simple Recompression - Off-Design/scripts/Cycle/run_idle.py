"""First look at the IDLE (hot standby) state of the cycle: what the model gives when the turbine is isolated.

Idle model (parameters, all provisional and printed with the results):
  turbine      : isolated; the CO2 passes through an isenthalpic bypass valve from the heater outlet (p7) to the turbine outlet pressure (p8)
  m_frac       : CO2 flow as a fraction of the design flow (73.9 kg/s), set by the main compressor speed N_mc (bounds 0.6-1.0)
  p2           : HP pressure (sliding pressure), set by the valve opening; the valve flow coefficient Kv is reported
  gas          : gas temperature and flow at the idle point; the gas bypass limits T7 to T7_max
  cooler       : wet bulb 20 C, fan only (water at design flow), p1 at design
  recompressor : STOPPED by default (the shaft is decoupled with the turbine isolated; x = 0, the whole flow goes through the main compressor
                 and the LTR). --rc-on keeps it at design speed with x floating (first scan: the recompressor took 1.5-1.7 MW and left the
                 main compressor 40 % of the flow, in surge)
  T1           : held at --T1 (32 C, design) by the fan factor within 0.3-1.3; if the fan reaches its minimum T1 floats below the target
Every point is reached by continuation: the CO2 flow is reduced from the design value to the target at p2 = 25 MPa, then p2 is stepped down
through the list. A step that does not converge ends that chain. The chains (one per CO2 flow) run in parallel. Results: tables/cycle_idle_scan_rc_off.csv (or cycle_idle_scan.csv with --rc-on; rows are merged, runs accumulate)
and a printed table. Net power is negative: it is the electric power the idle state draws (compressor work + fan and pump).

Run from the repository folder:
  python "Simple Recompression - Off-Design/scripts/Cycle/run_idle.py"
  optional: --gas-T 400 --gas-flow 0.5 --m-frac 0.5,0.4,0.3,0.2 --p2 20,16,14,12 --T7-max 560 --T1 32 --wb 20 --workers 4 --rc-on"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd

K = 273.15
ROOT = HERE.parent.parent
P_DES = 25.0e6


def row(s, T_gas, flow, m_t, p2_t):
    """One result row (MW, MPa, deg C)."""
    r = {"gas T (C)": T_gas, "gas flow ratio": flow, "m_frac target": m_t, "p2 target (MPa)": p2_t / 1e6,
         "converged": s["converged"], "max residual": s["max_residual"], "at bound": ",".join(s.get("at_bound", []))}
    if not s["converged"]:
        return r
    v = s["valve"]
    r.update({"m (kg/s)": s["m"], "m/m_des": s["m"] / s["m_des"], "N_mc ratio": s["N_mc"], "x": s["x"], "fan factor": s["r_cool"], "p2 (MPa)": s["p2"] / 1e6,
              "p8 (MPa)": s["p8"] / 1e6, "T1 (C)": s["T1"] - K, "T7 (C)": s["T7"] - K, "T valve out (C)": v["T_out"] - K,
              "T stack (C)": s["T_stack"] - K, "gas bypass": s["bypass"], "Q gas (MW)": s["Q_gas"] / 1e6,
              "Q heater CO2 (MW)": s["Q_heater"] / 1e6, "W MC (MW)": s["W_mc"] / 1e6, "W RC (MW)": s["W_rc"] / 1e6,
              "fan+pump (kW)": s["W_aux"] / 1e3, "net after aux (MW)": s["W_net_after_aux"] / 1e6,
              "valve dp (MPa)": v["dp"] / 1e6, "valve Kv": v["Kv"], "MC phi*": s["mcp"]["phi_star"],
              "RC phi* (min)": min(a["phi_star"] for a in s["rcp"]["stage"])})
    r.update({k: bool(val) for k, val in s["flags"].items()})
    return r


def run_chain(m_t, p2_list, a):
    """One CO2 flow: continuation from a mild flow at the design pressure to the target flow, then p2 stepped down. Returns (rows, log)."""
    import design_point as dp
    from cycle_offdesign import OffDesignCycle
    res, hs, x = dp.load_design()
    cyc = OffDesignCycle(dp, res, hs, x)
    kw = dict(T_gas=a.gas_T + K, m_gas=a.gas_flow * cyc.m_gas_des, T_wb=a.wb, cool_mode="fan", hold_T1=a.T1 + K, hold_T7=a.T7_max + K,
              rc_off=not a.rc_on)
    rows, log, t0 = [], [], time.time()
    guess, N, byp, rc = cyc.u0, 1.0, 0.0, 1.0
    steps = [(m, P_DES) for m in np.linspace(0.8, m_t, 3)] + [(m_t, p * 1e6) for p in p2_list]
    for m_r, p2 in steps:
        s = cyc.solve(hold_m=m_r, hold_p2=p2, guess=guess, N_mc=N, bypass=byp, r_cool=rc, maxfev=300, **kw)
        s["m_des"] = cyc.m0
        ok = s["converged"]
        if abs(m_r - m_t) < 1e-9:                                      # record the target flow only (ladder points are not results)
            r = row(s, a.gas_T, a.gas_flow, m_t, p2)
            r["RC"] = "on" if a.rc_on else "off"
            rows.append(r)
            if ok:
                flags = ",".join(k for k in ("MC surge", "RC surge", "MC outside map", "RC outside map") if r.get(k))
                log.append(f"  m {m_t:.2f}  p2 {p2 / 1e6:5.1f} MPa: conv, N_mc {r['N_mc ratio']:.3f}, m {r['m (kg/s)']:.1f} kg/s, T1 {r['T1 (C)']:.1f}, "
                           f"fan {r['fan factor']:.2f}, net {r['net after aux (MW)']:+.2f} MW, at bound [{r['at bound']}], flags: {flags}")
            else:
                log.append(f"  m {m_t:.2f}  p2 {p2 / 1e6:5.1f} MPa: NOT converged (res {s['max_residual']:.1e})")
        if not ok:
            break
        guess, N, byp, rc = s["u"][:7], s["N_mc"], s["bypass"], s["r_cool"]
    log.append(f"chain m_frac {m_t:.2f} done in {time.time() - t0:.0f} s")
    return rows, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gas-T", type=float, default=400.0, help="gas temperature at the idle point (C)")
    ap.add_argument("--gas-flow", type=float, default=0.5, help="gas flow as a ratio of the design flow")
    ap.add_argument("--m-frac", default="0.5,0.4,0.3,0.2")
    ap.add_argument("--p2", default="20,16,14,12", help="HP pressures (MPa), stepped down in this order")
    ap.add_argument("--T7-max", type=float, default=560.0, help="limit of the heater outlet temperature (C), by the gas bypass")
    ap.add_argument("--T1", type=float, default=32.0, help="compressor inlet temperature held by the fan (C)")
    ap.add_argument("--wb", type=float, default=20.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rc-on", action="store_true", help="keep the recompressor running at design speed (first scan)")
    a = ap.parse_args()
    CSV = ROOT / "tables" / ("cycle_idle_scan.csv" if a.rc_on else "cycle_idle_scan_rc_off.csv")
    p2_list = [float(v) for v in a.p2.split(",")]
    m_list = [float(v) for v in a.m_frac.split(",")]
    rows = []
    with ProcessPoolExecutor(max_workers=min(a.workers, len(m_list))) as ex:
        for r, log in ex.map(run_chain, m_list, [p2_list] * len(m_list), [a] * len(m_list)):
            rows += r
            print("\n".join(log), flush=True)
    df = pd.DataFrame(rows)
    keys = ["gas T (C)", "gas flow ratio", "m_frac target", "p2 target (MPa)"]
    if CSV.exists():
        df = pd.concat([pd.read_csv(CSV), df]).drop_duplicates(subset=keys, keep="last")
    CSV.parent.mkdir(exist_ok=True)
    df.to_csv(CSV, index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    cols = [c for c in ("m_frac target", "p2 target (MPa)", "converged", "N_mc ratio", "fan factor", "p2 (MPa)", "T1 (C)", "T7 (C)", "gas bypass",
                        "Q heater CO2 (MW)", "W MC (MW)", "W RC (MW)", "fan+pump (kW)", "net after aux (MW)", "valve dp (MPa)", "MC phi*", "at bound") if c in df.columns]
    print(df[cols].round(3).to_string(index=False))
    print(f"table written: {CSV}")


if __name__ == "__main__":
    main()
