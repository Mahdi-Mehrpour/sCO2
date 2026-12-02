"""Integrated off-design model of the simple recompression cycle with the component models of the off-design study.

Layout and states (as in the design study): 1 main compressor (MC) inlet = cooler outlet; 2 MC outlet; 3 LTR cold outlet;
4 recompressor (RC) outlet; 5 mixer outlet = HTR cold inlet; 6 HTR cold outlet = heater inlet; 7 heater outlet = turbine inlet;
8 turbine outlet = HTR hot inlet; 9 HTR hot outlet = LTR hot inlet; 10 LTR hot outlet, where the flow splits into the RC branch
(x m) and the cooler branch ((1 - x) m, to state 1).

Components: radial turbine at constant speed (swallowing capacity), MC and RC from the Sandia map at given speed ratios,
segmented gas heater (gas inlet temperature and flow, bypass damper), segmented HTR and LTR, water-cooled PCHE with a wet cooling
tower (wet-bulb temperature, flow factor of the water and tower air at constant L/G).

Inputs (operating point): gas inlet temperature and flow, wet-bulb temperature, MC and RC speed ratios N / N_des, cooler flow factor,
gas bypass fraction, MC inlet pressure p1 (the inventory control variable).
Unknowns (7): CO2 flow m, recompression fraction x, turbine outlet pressure p8, LTR hot inlet pressure p9, and the enthalpies h8, h9,
h10. Equations: turbine swallowing capacity = m; RC outlet pressure = LTR cold outlet pressure (mixing); the loop closures of
h8 (turbine outlet), h9 (HTR hot outlet), p9 (HTR hot outlet), h10 (LTR hot outlet); and the low-pressure chain
p10 (LTR hot outlet) = p10 (cooler inlet), which fixes p8 through p1. Solved with scipy root (hybr) on scaled unknowns, starting from
the design point (or the previous solution)."""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import root

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for sub in ("Cooler", "LTR & HTR", "Gas Heater", "Compressor", "Turbine"):
    sys.path.insert(0, str(SCRIPTS / sub))
sys.path.insert(0, str(SCRIPTS))

import pandas as pd

import compressor as cmp_
import heater as ht
import recuperator as rcp
import turbine as trb
import water_cooler as wc
from cooling_tower import CoolingTower

K = 273.15
KEY = {"bypass": "bypass", "r_cool": "r_cool", "N_mc": "N_mc", "cbp": "cbp", "N_rc": "N_rc"}            # control name -> key of the operating-point dictionary
CTRL_SCALE = {"bypass": 0.1, "r_cool": 1.0, "N_mc": 1.0, "cbp": 0.1, "N_rc": 1.0}


class OffDesignCycle:
    def __init__(self, dp, res, hs, x, eta_mc=0.85, eta_rc=0.85, eta_t=0.90, turbine_law="nozzle"):
        """Fix all hardware from the design point. dp: the design_point module; res, hs, x: dp.load_design()."""
        self.dp, self.res, self.hs, self.x0 = dp, res, hs, x
        st, m0 = res["states"], hs["m_co2"]
        self.st_des, self.m0 = st, m0
        self.p1_des = st[1]["p"]
        self.T_gas_des, self.m_gas_des = dp.EAF["T_in"], dp.EAF["m_gas"]
        self.dp_frac = {"LTR": dp.DP["LTR"], "HTR": dp.DP["HTR"]}
        # turbine and compressors
        self.turbine = trb.RadialTurbine(st[7]["T"], st[7]["p"], st[8]["p"], m0, eta_t, turbine_law)
        self.mc = cmp_.CompressorStage.from_design(st[1]["T"], st[1]["p"], st[2]["p"], (1.0 - x) * m0, eta_mc)
        self.rc = cmp_.Recompressor(cmp_.state_hp(st[10]["h"], st[10]["p"]), st[4]["p"], x * m0, st[4]["h"])
        # gas heater
        tr = ht.GasTransport(dp.EAF["X"])
        sh = ht.load_shares(dp.TABLES / "heater_resistance_shares.csv")
        self.heater = None      # built below, after the CO2 property table of the recuperators
        # recuperators
        ref_r = pd.read_csv(SCRIPTS / "LTR & HTR" / "recuperator_reference_data.csv").set_index("parameter")["value"].astype(float)
        tab = rcp.CO2Table(dp.TABLES / "co2_recuperator_table.npz")
        self.heater = ht.SegmentedHeater(hs, st[6], st[7]["p"], m0, self.m_gas_des, sh, dp.GAS, transport=tr, table=tab)
        D = dp.recuperator_design(res, hs, x)
        self.recup = {}
        for name, (ho, co) in (("HTR", (9, 6)), ("LTR", (10, 3))):
            s = pd.read_csv(dp.TABLES / f"{name}_resistance_shares.csv")
            r = rcp.SegmentedRecuperator(s, D[name], st[ho], st[co], ref_r, tab)
            r.attach_reynolds(s)
            self.recup[name] = r
        # water-cooled cooler and wet tower
        ref_c = pd.read_csv(SCRIPTS / "Cooler" / "cooler_reference_data.csv").set_index("parameter")["value"].astype(float)
        Dc = dp.water_cooler_design(res, hs, x)
        shc = pd.read_csv(dp.TABLES / "cooler_resistance_shares.csv")
        self.cooler = wc.WaterCooler(shc, Dc, ref_c, table_path=dp.TABLES / "co2_cooler_table.npz")
        self.cooler.tower = CoolingTower(ref_c["T_wb_des"], self.cooler.T_w_in_des - K - ref_c["dT_loop"],
                                         self.cooler.T_w_out_des - K - ref_c["dT_loop"], self.cooler.m_w_des,
                                         ref_c["LG_des"], ref_c["n_merkel"])
        self.T_wb_des = float(ref_c["T_wb_des"])
        self.u0 = np.array([m0, x, st[8]["p"], st[9]["p"], st[8]["h"], st[9]["h"], st[10]["h"]])
        self.last_u = self.u0.copy()
        self._tw_out = None
        self.n_eval = 0
        self.timers = {}

    def _t(self, key, t_start):
        self.timers[key] = self.timers.get(key, 0.0) + time.perf_counter() - t_start

    # ------------------------------------------------------------------ residuals
    def _eval(self, u, c):
        m, x, p8, p9, h8, h9, h10 = u[:7]
        c = dict(c)
        for k, name in enumerate(c.get("active", ()), start=7):          # active controls are extra unknowns
            c[KEY[name]] = u[k]
        if not (0.02 < x < 0.9) or m <= 1.0:
            raise ValueError("unknown out of range")
        rc_off = c.get("rc_off", False)                                   # recompressor stopped (idle): all the flow goes through the main compressor
        if rc_off:
            x = 0.0
        mc_f, rc_f = (1.0 - x) * m, x * m
        f_b = c.get("cbp", 0.0)                                           # cooler bypass: fraction of the main compressor flow that skips the cooler
        if not (-1e-9 <= f_b < 0.97):
            raise ValueError("cooler bypass out of range")
        self.n_eval += 1
        # cooler: state 10 -> state 1
        _t = time.perf_counter()
        r_w = c["r_water"] if c.get("r_water") is not None else (1.0 if c["fan_only"] else c["r_cool"])      # water flow factor
        cool = self.cooler.solve_coupled(c["T_wb"], r_w * self.cooler.m_w_des, c["r_cool"] * self.cooler.m_air_des,
                                         h10, c["p1"], (1.0 - f_b) * mc_f, tol=1e-4, max_iter=25, T_w_out0=self._tw_out)
        self._tw_out = cool["T_w_out"]
        self._t("cooler + tower", _t)
        _t = time.perf_counter()
        # bypass stream: throttled from state 10 to p1 (isenthalpic valve), then mixed with the cooled stream at the compressor inlet
        st1 = cmp_.state_hp((1.0 - f_b) * cool["h1"] + f_b * h10, c["p1"])
        # main compressor
        mcp = self.mc.operate(st1, mc_f, c["N_mc"] * self.mc.N_des)
        st2 = mcp["state_out"]
        self._t("main compressor", _t)
        _t = time.perf_counter()
        # LTR
        ltr = self.recup["LTR"].solve({"h": h9, "p": p9}, {"h": st2["h"], "p": st2["p"]}, m, mc_f)
        st3, st10 = ltr["cold_out"], ltr["hot_out"]
        self._t("LTR", _t)
        _t = time.perf_counter()
        # recompressor
        s10 = cmp_.state_hp(st10["h"], st10["p"])
        if rc_off:
            rcp_ = {"w": 0.0, "power": 0.0, "surge": False, "outside": False, "stage": [{"phi_star": float("nan")}]}
            st4 = st3
        else:
            rcp_ = self.rc.operate(s10, rc_f, c["N_rc"] * self.rc.N_des)
            st4 = rcp_["state_out"]
        h5 = (1.0 - x) * st3["h"] + x * st4["h"]
        p5 = st3["p"]
        self._t("recompressor", _t)
        _t = time.perf_counter()
        # HTR
        htr = self.recup["HTR"].solve({"h": h8, "p": p8}, {"h": h5, "p": p5}, m, m)
        st6 = htr["cold_out"]
        self._t("HTR", _t)
        _t = time.perf_counter()
        # heater
        st6["T"] = cmp_.state_hp(st6["h"], st6["p"])["T"]
        hr = self.heater.solve(c["T_gas"], c["m_gas"], st6, m, c["bypass"])
        st7 = cmp_.state_Tp(hr["T7"], hr["p_out"])
        self._t("heater", _t)
        _t = time.perf_counter()
        # turbine
        idle = bool(c.get("idle"))                                        # idle (hot standby): turbine isolated, all flow through the bypass valve
        if idle:
            # isenthalpic throttling valve from the heater outlet (p7) to the turbine outlet pressure (p8); the turbine passes no flow and
            # delivers no work (its shaft is held by the generator, accounted for in the idle power as zero here)
            tb = {"m": 0.0, "w": 0.0, "power": 0.0, "eta": float("nan"), "nu": float("nan"), "nu_ok": True, "h_out": st7["h"]}
        else:
            tb = self.turbine.expand(st7["T"], st7["p"], p8)
        self._t("turbine", _t)
        res = np.array([((st2["p"] - c["hold_p2"]) / 1e5) if idle else (tb["m"] - m) / self.m0,      # idle: HP pressure set (sliding pressure) in place of the turbine capacity
                        (u[1] - self.x0) if rc_off else (st4["p"] - st3["p"]) / 1e4,       # rc_off: x is not used, pinned so that the system stays square
                        
                        (tb["h_out"] - h8) / 1e4,
                        (htr["hot_out"]["h"] - h9) / 1e4,
                        (htr["hot_out"]["p"] - p9) / 1e3,
                        (st10["h"] - h10) / 1e4,
                        (st10["p"] - cool["p_in"]) / 1e3])
        extra = []
        for name in c.get("active", ()):                                  # one extra equation per active control
            if name == "bypass":
                extra.append((hr["T7"] - c["hold_T7"]) / 10.0)
            elif name == "r_cool":
                extra.append((cool["T1"] - c["hold_T1"]) / 10.0)
            elif name == "N_mc":
                extra.append(((m - c["hold_m"]) / self.m0) if idle else (st2["p"] - c["hold_p2"]) / 1e5)     # idle: CO2 flow set by the main compressor speed
            elif name == "cbp":
                extra.append((st1["T"] - c["hold_T1"]) / 10.0)
            elif name == "N_rc":
                extra.append((x - c["hold_x"]) / 0.01)
        res = np.concatenate([res, extra])
        info = {"m": m, "x": x, "bypass": c["bypass"], "cbp": f_b, "r_cool": c["r_cool"], "N_mc": c["N_mc"], "N_rc": c["N_rc"], "cool": cool, "mcp": mcp, "rcp": rcp_, "ltr": ltr, "htr": htr, "hr": hr, "tb": tb, "idle": idle,
                "st": {1: st1, 2: st2, 3: st3, 4: st4, 5: {"h": h5, "p": p5}, 6: st6, 7: st7, 8: {"h": h8, "p": p8},
                       9: {"h": h9, "p": p9}, 10: st10}, "residual": res}
        return res, info

    def solve(self, T_gas=None, m_gas=None, T_wb=None, N_mc=1.0, N_rc=1.0, r_cool=1.0, bypass=0.0, p1=None,
              hold_T7=None, hold_T1=None, hold_p2=None, hold_x=None, r_bounds=(0.3, 1.3), bypass_bounds=(0.0, 0.9), N_bounds=(0.6, 1.0), N_rc_bounds=(0.6, 1.2),
              guess=None, tol=1e-8, maxfev=120, cool_mode="both", r_water=None, t1_control="fan", cbp0=None, cbp=0.0, hold_m=None, rc_off=False, idle=False, verbose=False):
        """Operating point. cool_mode 'both': r_cool scales water and tower air together; 'fan': r_cool scales the tower air flow (fan speed) only, water at design flow. r_water (optional) sets the cooling water flow as a ratio of design flow, whatever cool_mode is. t1_control (with hold_T1): 'fan' = fan speed (r_cool); 'bypass' = cooler bypass only (fan stays at r_cool; cbp0 = optional first guess of the bypass fraction, which skips the uncontrolled first solve); cbp = fixed cooler bypass fraction when it is not controlled; 'fan+bypass' = fan speed down to its lower bound r_bounds[0], then the cooler bypass (cbp = fraction of the main compressor flow that skips the cooler and is mixed back before the compressor). Speeds N_mc, N_rc are ratios of the design speed.
        IDLE with frozen settings: idle=True with hold_p2 (and rc_off) and N_mc, r_cool given as inputs (no hold_m, no hold_T1): only the loop is
          solved (7 unknowns, plus the gas bypass if T7 would exceed hold_T7); the valve holds p2, the CO2 flow and T1 float.
        IDLE (hot standby) by setpoints: hold_m (ratio of the design CO2 flow) together with hold_p2 (Pa) selects the idle state. The turbine is isolated
          and all the flow goes through an isenthalpic bypass valve from p7 to p8 (valve flow coefficient is reported); the main compressor
          speed N_mc is solved to give the CO2 flow hold_m*m_design, and the valve opening gives p2 = hold_p2 (sliding pressure). The
          rc_off=True stops the recompressor (x = 0: the whole flow goes through the main compressor and the LTR), otherwise it stays at design speed (N_rc) and x floats; hold_T7 (gas bypass) still limits T7. If N_mc reaches its bound it is fixed
          there and the CO2 flow floats (reported in at_bound).
        Controls (all optional, solved together with the cycle as extra unknowns, each within its bounds):
          hold_T7 (K)  : gas bypass, used only if T7 would otherwise exceed this value;
          hold_T1 (K)  : cooler flow factor (water and tower air at constant L/G);
          hold_p2 (Pa) : main compressor speed, used only if p2 would otherwise exceed this value;
          hold_x       : recompression fraction held at this value by the recompressor speed N_rc (free-speed recompressor, e.g. a separate drive);
                         without it N_rc is fixed (N_rc argument, 1.0 = the recompressor on the turbine shaft at design speed) and x floats.
        A control that reaches a bound is fixed at the bound (one at a time) and its target is then left to float.
        Returns a dictionary of results (converged flag, residuals, states, flows, powers, heat input, stack temperature, flags)."""
        c = {"T_gas": self.T_gas_des if T_gas is None else T_gas, "m_gas": self.m_gas_des if m_gas is None else m_gas,
             "T_wb": self.T_wb_des if T_wb is None else T_wb, "N_mc": N_mc, "N_rc": N_rc, "r_cool": r_cool,
             "bypass": bypass, "p1": self.p1_des if p1 is None else p1, "hold_T7": hold_T7, "hold_T1": hold_T1, "hold_p2": hold_p2, "hold_x": hold_x, "fan_only": cool_mode == "fan", "r_water": r_water, "cbp": cbp, "hold_m": None if hold_m is None else hold_m * self.m0, "rc_off": rc_off, "idle": bool(idle) or hold_m is not None}
        bounds = {"bypass": bypass_bounds, "r_cool": r_bounds, "N_mc": N_bounds, "cbp": (0.0, 0.95), "N_rc": N_rc_bounds}
        g = (self.last_u if guess is None else np.asarray(guess, float))[:7]
        t0 = time.time()
        self.n_eval = 0
        active, fixed = [], []
        idle = bool(idle) or hold_m is not None
        if hold_m is None and idle:                                                    # idle with FROZEN settings: N_mc and the fan factor are inputs, only the loop is solved
            if hold_p2 is None:
                raise ValueError("idle mode needs hold_p2 (the HP pressure)")
            sol = self._run(c, g, (), tol, verbose, maxfev)
        elif hold_m is not None:                                                         # idle: start directly with N_mc as an unknown (flow target)
            if hold_p2 is None:
                raise ValueError("idle mode needs hold_p2 (the HP pressure)")
            sol = self._run(c, g, ("N_mc",), tol, verbose, maxfev)
            if sol["converged"]:
                active.append("N_mc")
        elif hold_x is not None:                                                         # free-speed recompressor: start directly with N_rc as an unknown
            sol = self._run(c, g, ("N_rc",), tol, verbose, maxfev)
            if sol["converged"]:
                active.append("N_rc")
            else:
                sol = self._run(c, g, (), tol, verbose, maxfev)
        elif hold_T1 is not None and t1_control == "bypass" and cbp0 is not None:       # start directly with the bypass control active (no uncontrolled first solve)
            c["cbp"] = cbp0
            sol = self._run(c, g, ("cbp",), tol, verbose, maxfev)
            active.append("cbp")
        else:
            b0 = None
            if hold_T7 is not None and hold_T1 is None and bypass == 0.0:
                # estimate of the gas bypass needed to hold T7 (heater energy balance, design stack temperature 381 C assumed constant)
                Ts = 381.0 + K
                b0 = 1.0 - (self.m_gas_des / c["m_gas"]) * (self.T_gas_des - Ts) / max(c["T_gas"] - Ts, 1.0)
            if b0 is not None and b0 > 0.3:
                # clearly hot: start with the gas bypass active (an uncontrolled solve here can end in recompressor surge and fail)
                c["bypass"] = min(b0, 0.85)
                sol = self._run(c, g, ("bypass",), tol, verbose, maxfev)
                if sol["converged"]:
                    active.append("bypass")
                else:
                    c["bypass"] = bypass
                    sol = self._run(c, g, (), tol, verbose, maxfev)
            else:
                sol = self._run(c, g, (), tol, verbose, maxfev)
        if hold_T1 is not None and sol["converged"] and t1_control == "bypass" and not active:
            if sol["T1"] < hold_T1 - 0.01:                      # T1 below the target: bypass part of the flow around the cooler
                h_t = cmp_.state_Tp(hold_T1, c["p1"])["h"]
                h_c, h_10 = sol["st"][1]["h"], sol["st"][10]["h"]
                c["cbp"] = float(min(max((h_t - h_c) / (h_10 - h_c), 0.02), 0.9))       # first guess from the enthalpy balance of the mixing
                active.append("cbp")
        elif hold_T1 is not None and sol["converged"] and t1_control != "bypass":
            # Fan-only T1 control with no other control: r_cool is found by a 1-D secant on T1(r_cool), every point being the robust
            # cycle solve with r_cool fixed. (As an extra unknown of the coupled hybr solve it needs 3x the evaluations and stalled.)
            nest = (t1_control == "fan" and hold_T7 is None and hold_p2 is None and hold_x is None and not active)
            use_r = True
            if sol["T1"] > hold_T1 + 0.01:                      # T1 too high: is the largest cooler flow enough?
                probe = self._run(dict(c, r_cool=r_bounds[1]), sol["u"][:7], tuple(n for n in active if n == "N_rc" or (hold_m is not None and n == "N_mc")), tol, verbose, maxfev)
                if probe["converged"] and probe["T1"] > hold_T1:
                    c["r_cool"], sol = r_bounds[1], probe       # no: fix the flow at its limit, T1 floats
                    fixed.append("r_cool")
                    use_r = False
            if use_r:
                if nest:
                    sol, at_bound = self._hold_T1_by_flow(c, sol, hold_T1, r_bounds, tol, verbose, maxfev)
                    sol["controls"] = {"r_cool": sol["r_cool"]}
                    if at_bound:
                        fixed.append("r_cool")
                else:
                    active.append("r_cool")
        if hold_p2 is not None and not idle and sol["p2"] > hold_p2 + 1e3:
            active.append("N_mc")
        if hold_T7 is not None and sol["T7"] > hold_T7 + 0.05 and "bypass" not in active:
            active.append("bypass")
        while active and sol["converged"]:
            sol = self._run(c, sol["u"][:7], tuple(active), tol, verbose, maxfev)
            if not sol["converged"]:
                break
            viol = None
            for name in active:
                v, (lo, hi) = sol["controls"][name], bounds[name]
                if v < lo - 1e-9 or v > hi + 1e-9:
                    viol = (name, min(max(v, lo), hi))
                    break
            if viol is None:
                break
            c[KEY[viol[0]]] = viol[1]
            active.remove(viol[0])
            fixed.append(viol[0])
            if viol[0] == "r_cool" and t1_control == "fan+bypass" and viol[1] <= bounds["r_cool"][0] + 1e-9:
                h_t = cmp_.state_Tp(hold_T1, c["p1"])["h"]       # fan at its minimum and T1 still too low: continue with the cooler bypass
                probe = self._run(c, sol["u"][:7], (), tol, verbose, maxfev)
                if probe["converged"] and probe["T1"] < hold_T1 - 0.01:
                    sol = probe
                    h_c, h_10 = sol["st"][1]["h"], sol["st"][10]["h"]
                    c["cbp"] = float(min(max((h_t - h_c) / (h_10 - h_c), 0.02), 0.9))
                    active.append("cbp")
            if not active:
                sol = self._run(c, sol["u"][:7], (), tol, verbose, maxfev)
        sol["at_bound"] = fixed
        sol["n_eval_total"], sol["time_total"] = self.n_eval, time.time() - t0
        if sol["converged"]:
            self.last_u = sol["u"][:7]
        return sol

    def _hold_T1_by_flow(self, c, sol, hold_T1, r_bounds, tol, verbose, maxfev, t_tol=2e-3, max_step=0.2):
        """Flow factor r_cool that holds T1 = hold_T1: safeguarded secant on T1(r_cool). Each point is a cycle solve with r_cool fixed,
        started from the previous one. T1 falls with r_cool (about -8 to -9 K per unit). Starts from the solution sol (at c['r_cool']).
        Safeguards: a step is at most max_step; once the target is bracketed a step outside the bracket becomes a bisection; a cycle
        solve that fails (for example the compressor collapsing when T1 is pushed above the pseudo-critical temperature) is retried
        at half the step. Returns (solution, at_bound); at_bound is True if r_cool stopped at a bound with T1 still off target.
        converged is False if the target is not reached."""
        lo_b, hi_b = r_bounds
        clamp = lambda r: min(max(r, lo_b), hi_b)
        r_a, s_a = clamp(c["r_cool"]), sol
        f_a = sol["T1"] - hold_T1
        prev = None                                                   # (r, f) of the previous converged point (secant)
        r_L = r_H = None                                              # bracket: T1 above the target at r_L, below it at r_H
        for _ in range(30):
            if abs(f_a) < t_tol:
                return s_a, False
            if f_a > 0.0:
                r_L = r_a if r_L is None else max(r_L, r_a)
            else:
                r_H = r_a if r_H is None else min(r_H, r_a)
            if prev is not None and prev[1] != f_a:
                r_new = r_a - f_a * (r_a - prev[0]) / (f_a - prev[1])
            else:
                r_new = r_a + f_a / 8.0
            r_new = min(max(r_new, r_a - max_step), r_a + max_step)
            if r_L is not None and r_H is not None and not (r_L < r_new < r_H):
                r_new = 0.5 * (r_L + r_H)
            r_new = clamp(r_new)
            if r_new == r_a:                                          # wants to go beyond a bound
                return s_a, True
            for _try in range(6):                                     # failed solve: back off halfway to the last good point
                s_n = self._run(dict(c, r_cool=r_new), s_a["u"][:7], (), tol, verbose, maxfev)
                if s_n["converged"]:
                    break
                r_new = r_a + 0.5 * (r_new - r_a)
            else:
                return s_n, False
            prev = (r_a, f_a)
            r_a, s_a, f_a = r_new, s_n, s_n["T1"] - hold_T1
        s_a["converged"] = False
        return s_a, False

    def _run(self, c, g, active, tol, verbose, maxfev=120):
        """Solve the cycle with the given active controls as extra unknowns (start values: current values of the controls)."""
        c = dict(c, active=tuple(active))
        scales = np.concatenate([self.u0, [CTRL_SCALE[a] for a in active]])
        start = np.concatenate([np.asarray(g, float)[:7], [max(c[KEY[a]], 0.02) if a in ("bypass", "cbp") else c[KEY[a]] for a in active]])
        z0 = start / scales
        n = len(z0)

        def f(z):
            try:
                r, _ = self._eval(z * scales, c)
            except (ValueError, RuntimeError, ZeroDivisionError, OverflowError, TypeError):      # TypeError: a trial point can produce complex numbers in a property lookup
                return np.full(n, 1e3)
            if verbose:
                print(f"    eval {self.n_eval:3d}: max |residual| {np.abs(r).max():.2e}")
            return r
        eps = 1e-3 if active else 1e-4                          # forward-difference step: larger than the noise of the inner solvers
        sol = root(f, z0, method="hybr", tol=tol, options={"eps": eps, "maxfev": maxfev})
        r_last = np.abs(f(sol.x)).max()
        if 5e-4 < r_last < 5e-2:                                # close but not converged: one restart from the last point
            sol = root(f, sol.x, method="hybr", tol=tol, options={"eps": eps, "maxfev": maxfev})
        u = sol.x * scales
        r, info = self._eval(u, c)
        info["converged"] = bool(np.abs(r).max() < 5e-4)
        info["max_residual"] = float(np.abs(r).max())
        info["u"], info["n_eval"] = u, self.n_eval
        info["controls"] = {a: float(u[7 + k]) for k, a in enumerate(active)}
        info["timers"] = dict(self.timers)
        self._summarise(info, c)
        return info

    def _summarise(self, info, c):
        tb, hr, mcp, rcp_, cool = info["tb"], info["hr"], info["mcp"], info["rcp"], info["cool"]
        m, x = info["m"], info["x"]
        W_t, W_mc, W_rc = m * tb["w"], (1.0 - x) * m * mcp["w"], x * m * rcp_["w"]
        info["W_t"], info["W_mc"], info["W_rc"] = W_t, W_mc, W_rc
        info["W_net"] = W_t - W_mc - W_rc
        info["Q_heater"] = m * (info["st"][7]["h"] - info["st"][6]["h"])
        info["Q_gas"] = hr["Q"]
        info["eta_cycle"] = info["W_net"] / info["Q_heater"]
        info["W_aux"] = cool["P_aux"]
        info["W_net_after_aux"] = info["W_net"] - cool["P_aux"]
        info["T1"], info["T7"] = info["st"][1]["T"], info["st"][7]["T"]
        info["p2"], info["p7"], info["p8"] = info["st"][2]["p"], info["st"][7]["p"], info["st"][8]["p"]
        info["T_stack"] = hr["T_stack"]
        if info["idle"]:                                           # bypass valve: pressure drop, outlet temperature, flow coefficient m / sqrt(rho dp)
            s7, dpv = info["st"][7], info["p7"] - info["p8"]
            info["valve"] = {"dp": dpv, "T_out": cmp_.state_hp(s7["h"], info["p8"])["T"], "Kv": m / float(np.sqrt(s7["rho"] * dpv)) if dpv > 0 else float("nan")}
        info["flags"] = {"MC surge": mcp["surge"], "MC outside map": mcp["outside"], "RC surge": rcp_["surge"],
                         "RC outside map": rcp_["outside"], "pressure above limit": bool(info["p2"] > self.dp.P_MAX * 1.0005),
                         "LTR Re outside": info["ltr"]["n_outside_Re"], "HTR Re outside": info["htr"]["n_outside_Re"],
                         "cooler temperature cross": bool(cool["cross"])}
