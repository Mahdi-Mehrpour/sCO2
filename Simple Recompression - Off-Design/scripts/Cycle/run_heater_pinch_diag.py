"""Why does the heater pinch (minimum gas-CO2 temperature difference) get small, and where is it?  Diagnostic only (about 1-2 min, no table written).
For a set of gas conditions with the controlled strategy (gas bypass holds T7 at 550 C) it prints: gas inlet temperature, bypass share, CO2 inlet (T6) and outlet (T7)
temperature of the heater, gas outlet temperature of the heater, the pinch and WHERE it is (segment number from the CO2 inlet end), heat capacity rates of the gas and the
CO2, heater effectiveness, NTU and the heat that a 5 K pinch would cost (C_gas x (5 K - pinch)).
Run from the scripts/Cycle folder:  python run_heater_pinch_diag.py"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np

import run_sweeps as rs
from run_sweeps import BYP, K

CASES = [("design", 684.54, 1.00),
         ("gas T 750, design flow", 750, 1.00), ("gas T 800, design flow", 800, 1.00), ("gas T 850, design flow", 850, 1.00),
         ("gas T 900, design flow", 900, 1.00), ("gas T 950, design flow", 950, 1.00),
         ("gas T 950, flow 1.19 (13 min)", 950, 1.19), ("gas T 930, flow 1.12 (23 min)", 930, 1.12),
         ("design gas T, flow 0.8", 684.54, 0.8), ("design gas T, flow 0.6", 684.54, 0.6), ("gas 733, flow 0.45 (7.5 min dip)", 733, 0.45)]


def main():
    cyc, strategies = rs._setup()
    ctrl, guess = strategies[BYP], cyc.u0
    print(f"{'case':34s} {'Tin':>5s} {'bypass':>6s} {'T6':>5s} {'T7':>5s} {'Tg out':>6s} {'pinch':>6s} {'at seg':>8s} {'C_gas':>6s} {'C_CO2':>6s} {'eff.':>5s} {'NTU':>5s} {'cost of 5 K':>11s}")
    for name, T, f in CASES:
        s = None
        for g in (guess, cyc.u0):
            try:
                s = cyc.solve(guess=g, T_gas=T + K, m_gas=f * cyc.m_gas_des, **ctrl)
            except Exception:
                s = None
                continue
            if s["converged"]:
                guess = s["u"][:7]
                break
        if s is None or not s["converged"]:
            print(f"{name:34s} not converged")
            continue
        hr, Tin = s["hr"], T
        dT = np.asarray(hr["T_gas"]) - np.asarray(hr["T_co2"])
        T6, T7, Tgo = s["st"][6]["T"] - K, s["T7"] - K, hr["T_gas_out"] - K
        Cg = hr["Q"] / max((Tin + K) - hr["T_gas_out"], 1e-9) / 1e3          # kW/K (heater gas only)
        Cc = hr["Q"] / max(s["T7"] - s["st"][6]["T"], 1e-9) / 1e3
        eff = (Tin - Tgo) / max(Tin - T6, 1e-9)
        ntu = hr["UA_total"] / 1e3 / Cg
        cost = max(0.0, 5.0 - hr["min_dT"]) * Cg / 1e3                       # MW
        print(f"{name:34s} {Tin:5.0f} {s['bypass'] * 100:5.1f}% {T6:5.0f} {T7:5.0f} {Tgo:6.0f} {hr['min_dT']:6.2f} {int(np.argmin(dT)):3d}/{len(dT) - 1:<4d} {Cg:6.1f} {Cc:6.1f} {eff:5.3f} {ntu:5.1f} {cost:8.3f} MW")
    print("\nat seg = index of the smallest gas-CO2 difference counted from the CO2 inlet (cold) end of the heater; 0 = the gas outlet end.")
    print("C_gas / C_CO2 in kW/K = mass flow x specific heat of the heater gas / of the CO2; eff. = (Tin - Tgas out) / (Tin - T6); NTU = UA / C_gas.")


if __name__ == "__main__":
    main()
