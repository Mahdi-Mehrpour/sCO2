"""Off-design model of the gas heater (EAF off-gas -> CO2, counterflow) with a fixed UA.

Given the gas inlet temperature and flow, the CO2 inlet state and flow and the UA of the hardware, the duty Q is the
value for which the segment-wise UA equals the fixed UA. The segment method is the one of the cycle model
(sco2.heat_source_adv.couple_heater): the duty is split into n equal parts, the gas temperature follows from its
enthalpy table and the CO2 temperature from CO2 properties at the local enthalpy and pressure (pressure linear).
The turbine inlet temperature T7 (the CO2 outlet) is a result, not a specification.

Two models live here:
  solve(...)           lumped: one UA for the whole heater (kept for comparison and for design_point).
  SegmentedHeater      the steady off-design model: the 20 design segments are fixed blocks of fixed area; the UA of every
                       segment follows the gas and CO2 flows through the thermal-resistance shares of the design
                       (heater_resistance_shares.py); the CO2 pressure drop follows flow, density and friction factor; a gas
                       bypass damper is a control variable; the tube-wall temperature is a monitored result.
  DynamicHeater        the same hardware with thermal inertia: one lumped metal temperature per segment (tubes, fins and the
                       CO2 held in the tubes), gas and CO2 quasi-steady. Calibrated so that its steady state reproduces the
                       design point exactly. For transients (EAF cycle); the steady model stays the tool for the cycle sweeps.

Property sources: the gas temperatures and enthalpies come from the cycle model's gas table (gas.h, gas.T_of_h; Cantera).
The gas-side property correction uses a second source, an ideal-gas mixture of CoolProp fluids (GasTransport). Only its
ratio to the design value enters (k Pr^(1/3) mu^-0.681), so the small difference between the two sources in cp does not
affect the duty; it is noted here so that it is not mistaken for an error."""
import warnings

import numpy as np
import pandas as pd
from CoolProp.CoolProp import PropsSI
from scipy.optimize import brentq

FLUID = "CO2"


def ua_segments(dT, Q, f):
    """UA = sum of (duty of each segment / mean temperature difference of the segment), W/K."""
    dT = np.asarray(dT, float)
    if dT.min() <= 0.0:
        return float("inf")
    return float(np.sum(Q * np.diff(np.asarray(f, float)) / (0.5 * (dT[:-1] + dT[1:]))))


def ua_design(hs):
    """Design UA (W/K) from the heater coupling of the design point."""
    return ua_segments(np.asarray(hs["T_gas"]) - np.asarray(hs["T_co2"]), hs["Q"], hs["f"])


def profile(Q, gas, T_gas_in, m_gas, co2_in, m_co2, dp, n=20):
    """(f, gas T, CO2 T, UA, min dT) for the duty Q (W). f = 0 is the CO2 inlet / gas outlet end."""
    f = np.linspace(0.0, 1.0, n + 1)
    p_out = co2_in["p"] * (1.0 - dp)
    h_c = co2_in["h"] + f * Q / m_co2
    p_c = co2_in["p"] + f * (p_out - co2_in["p"])
    T_c = np.array([PropsSI("T", "H", h, "P", p, FLUID) for h, p in zip(h_c, p_c)])
    h_in = float(gas.h(T_gas_in))
    T_g = np.asarray(gas.T_of_h((h_in - Q / m_gas) + f * (Q / m_gas)), float)
    dT = T_g - T_c
    return f, T_g, T_c, ua_segments(dT, Q, f), float(dT.min())


def q_max(gas, T_gas_in, m_gas, co2_in, m_co2, dp):
    """Thermodynamic limit of the duty (W): gas cooled to the CO2 inlet temperature, or CO2 heated to the gas inlet temperature."""
    q_g = m_gas * (float(gas.h(T_gas_in)) - float(gas.h(co2_in["T"])))
    q_c = m_co2 * (PropsSI("H", "T", T_gas_in, "P", co2_in["p"] * (1.0 - dp), FLUID) - co2_in["h"])
    return min(q_g, q_c)


def solve(UA, gas, T_gas_in, m_gas, co2_in, m_co2, dp, n=20, rtol=1e-7):
    """Duty and outlet states of the heater with the fixed UA (W/K), by bisection on the duty."""
    qm = q_max(gas, T_gas_in, m_gas, co2_in, m_co2, dp)
    lo, hi = 0.0, qm
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        _, _, _, ua, dT = profile(mid, gas, T_gas_in, m_gas, co2_in, m_co2, dp, n)
        if dT <= 0.0 or ua > UA:
            hi = mid
        else:
            lo = mid
        if hi - lo < rtol * qm:
            break
    Q = lo
    f, T_g, T_c, ua, dT = profile(Q, gas, T_gas_in, m_gas, co2_in, m_co2, dp, n)
    return {"Q": Q, "q_max": qm, "eps": Q / qm, "UA": ua, "min_dT": dT, "T_gas_out": float(T_g[0]),
            "T_co2_out": float(T_c[-1]), "f": f, "T_gas": T_g, "T_co2": T_c}


# ----------------------------------------------------------------------------------------------------------------------
# Segmented off-design model
# ----------------------------------------------------------------------------------------------------------------------
GAS_NAME = {"N2": "Nitrogen", "CO2": "CarbonDioxide", "H2O": "Water", "O2": "Oxygen", "CO": "Nitrogen"}   # CO lumped into N2
P_ATM = 101325.0


def _lmtd(a, b):
    """Log-mean temperature difference of the end differences a and b."""
    return a if abs(a - b) <= 1e-9 * max(abs(a), abs(b)) else (b - a) / np.log(b / a)


class GasTransport:
    """Transport properties of the off-gas (ideal-gas mixture of pure CoolProp fluids at 1 atm, Wilke mixing for viscosity and
    conductivity; CO is lumped into N2 because CoolProp has no viscosity model for it). Also the property group that sets
    the gas-side heat transfer coefficient at fixed mass flux, h ~ k Pr^(1/3) mu^(-0.681) (Briggs & Young), tabulated on a
    temperature grid so that the heater solver does not call CoolProp for it."""

    def __init__(self, X, T_grid=None):
        self.x = {}
        for k, v in X.items():
            self.x[GAS_NAME[k]] = self.x.get(GAS_NAME[k], 0.0) + v
        self.MW = {k: PropsSI("M", k) for k in self.x}
        self.Mmix = sum(self.x[k] * self.MW[k] for k in self.x)
        self._T = np.linspace(300.0, 1500.0, 41) if T_grid is None else np.asarray(T_grid, float)
        self._G = np.array([self.group(T) for T in self._T])

    def props(self, T):
        xs, MW = self.x, self.MW
        cp = sum(xs[k] * MW[k] * PropsSI("Cp0mass", "T", T, "P", P_ATM, k) for k in xs) / self.Mmix
        mu = {k: PropsSI("V", "T", T, "P", P_ATM, k) for k in xs}
        kk = {k: PropsSI("L", "T", T, "P", P_ATM, k) for k in xs}

        def wilke(prop):
            tot = 0.0
            for i in xs:
                den = 0.0
                for j in xs:
                    phi = (1 + (mu[i] / mu[j]) ** 0.5 * (MW[j] / MW[i]) ** 0.25) ** 2 / (8 * (1 + MW[i] / MW[j])) ** 0.5
                    den += xs[j] * phi
                tot += xs[i] * prop[i] / den
            return tot
        return {"cp": cp, "mu": wilke(mu), "k": wilke(kk), "rho": P_ATM * self.Mmix / (8.314462 * T)}

    def group(self, T):
        p = self.props(T)
        return p["k"] * (p["cp"] * p["mu"] / p["k"]) ** (1.0 / 3.0) * p["mu"] ** (-0.681)

    def G(self, T):
        """Property group by interpolation on the grid."""
        return float(np.interp(T, self._T, self._G))


OPTIONAL_COLUMNS = {"L_tube (m)": "L", "M_metal (kg)": "M_metal", "V_co2 (m3)": "V_co2", "rho_c (kg/m3)": "rho_c",
                    "cp_c (J/kgK)": "cp_c", "f_darcy_c": "f_darcy", "b_friction": "b_fric", "cp_metal (J/kgK)": "cp_metal"}


def load_shares(path):
    """Resistance shares per segment from heater_resistance_shares.py: dict of arrays f_g, f_c, f_w (wall), f_foul, plus,
    if the file has them, tube length, metal mass, CO2 volume, density, cp, friction factor and its Re-slope per segment."""
    d = pd.read_csv(path)
    out = {k: d[k].to_numpy(float) for k in ("f_g", "f_c", "f_w", "f_foul")}
    for col, key in OPTIONAL_COLUMNS.items():
        if col in d:
            out[key] = d[col].to_numpy(float)
    return out


class SegmentedHeater:
    def __init__(self, hs, co2_in, p_out, m_co2, m_gas, shares, gas, transport=None, n_g=0.65, n_c=0.8, table=None):
        """Fix the hardware from the design point.
        hs: heater coupling of the design (T_gas, T_co2, f, Q); co2_in: CO2 inlet state (h, p); p_out: design CO2 outlet
        pressure (Pa); m_co2, m_gas: design flows (kg/s); shares: dict from load_shares(); gas: gas table (h, T_of_h);
        transport: GasTransport for the property correction of the gas-side coefficient (None = no correction);
        n_g, n_c: flow exponents of the gas-side and CO2-side coefficients.
        Every segment obeys Q = UA_i * LMTD (exact counterflow relation, no limit on the NTU of a segment). The design UA_i is
        defined with the same log-mean difference, so the design point is reproduced exactly; its sum differs by about 0.2 %
        from the cycle's arithmetic-mean UA (attribute UA_cycle_total)."""
        self.gas, self.tr, self.n_g, self.n_c = gas, transport, n_g, n_c
        self.tab = table                                                 # optional spline table of CO2 T and rho (faster than CoolProp)
        self.m_co2_des, self.m_gas_des = m_co2, m_gas
        f = np.asarray(hs["f"], float)
        self.N = len(f) - 1
        T_g, T_c = np.asarray(hs["T_gas"], float), np.asarray(hs["T_co2"], float)
        self.Q_des = hs["Q"]
        self.Q_i = hs["Q"] * np.diff(f)
        dT = T_g - T_c
        self.UA_cycle_total = ua_segments(dT, hs["Q"], f)                # cycle definition (arithmetic mean dT), for reference
        self.UA_des = self.Q_i / np.array([_lmtd(a, b) for a, b in zip(dT[:-1], dT[1:])])   # segment conductance, log-mean dT
        self.Tg_cold_des = T_g[:-1]
        h_b = co2_in["h"] + f * hs["Q"] / m_co2
        p_b = co2_in["p"] + f * (p_out - co2_in["p"])
        # design CO2 pressure drop split between segments as dp_i ~ f_i L_i / rho_i (same mass flux in every segment); without
        # these columns in the shares file the split falls back to 1/rho_i. The design pressure profile then follows from the
        # split, and the design densities are taken on that profile, so that the march reproduces the design pressures exactly.
        dp_tot = co2_in["p"] - p_out
        rho = np.array([PropsSI("D", "H", h, "P", p, FLUID) for h, p in zip(h_b[:-1], p_b[:-1])])   # first pass: linear profile
        w = shares["f_darcy"] * shares["L"] / rho if all(k in shares for k in ("L", "f_darcy")) else 1.0 / rho
        self.dp_des = dp_tot * w / w.sum()
        p_b = co2_in["p"] - np.concatenate(([0.0], np.cumsum(self.dp_des)))
        self.rho_des = np.array([PropsSI("D", "H", h, "P", p, FLUID) for h, p in zip(h_b[:-1], p_b[:-1])])
        # off-design: dp_i = dp_i,des (rho_des/rho) r_c^(2 - b_i), b_i the local slope of the friction factor (f ~ Re^-b)
        self.b_fric = shares.get("b_fric", np.zeros(self.N))
        self.h_b_des, self.p_b_des, self.Tg_b_des, self.Tc_b_des = h_b, p_b, T_g, T_c        # design boundary states
        self.fg, self.fc = shares["f_g"], shares["f_c"]
        self.fw, self.ff = shares["f_w"], shares["f_foul"]
        self.G_des = None if transport is None else np.array([transport.G(T) for T in self.Tg_cold_des])
        self.UA_total_des = float(self.UA_des.sum())

    def _march(self, Tg_out, m_g, co2_in, m_c):
        """March the segments from the cold end for a guessed gas outlet temperature. Returns the gas temperature found at the
        hot end and the segment results."""
        gas, N = self.gas, self.N
        r_g, r_c = m_g / self.m_gas_des, m_c / self.m_co2_des
        h_c, p, Tc, Tg = co2_in["h"], co2_in["p"], co2_in["T"], Tg_out
        hg = float(gas.h(Tg))
        out = {k: np.zeros(N + 1) for k in ("Tg", "Tc", "p")}
        out["Tg"][0], out["Tc"][0], out["p"][0] = Tg, Tc, p
        Qs, UAs, Tw, cross = np.zeros(N), np.zeros(N), np.zeros(N), False
        for i in range(N):
            rho = self.tab.rho(h_c, p) if self.tab is not None else PropsSI("D", "H", h_c, "P", p, FLUID)
            Fg = 1.0 if self.tr is None else self.G_des[i] / self.tr.G(Tg)
            rc_term = self.fc[i] * r_c ** (-self.n_c)
            s = self.fg[i] * r_g ** (-self.n_g) * Fg + rc_term + self.fw[i] + self.ff[i]
            UA = self.UA_des[i] / s
            p2 = p - self.dp_des[i] * (self.rho_des[i] / rho) * r_c ** (2.0 - self.b_fric[i])
            dT0 = Tg - Tc

            def hot(Q):
                return float(gas.T_of_h(hg + Q / m_g)), (self.tab.T(h_c + Q / m_c, p2) if self.tab is not None else PropsSI("T", "H", h_c + Q / m_c, "P", p2, FLUID))

            def g(Q):
                """Segment equation Q = UA * LMTD(Q) (exact for counterflow with constant cp inside the segment)."""
                try:
                    Tg2, Tc2 = hot(Q)
                except ValueError:                              # CO2 state out of the property range: Q far too large
                    return 1.0
                dTh = Tg2 - Tc2
                return Q if dTh <= 0.0 else Q - UA * _lmtd(dT0, dTh)
            Q = 0.0
            if dT0 > 0.0:
                hi = UA * dT0
                for _ in range(80):
                    if g(hi) > 0.0:
                        break
                    hi *= 2.0
                Q = brentq(g, 0.0, hi, xtol=1e-3, rtol=1e-12)
            Tg2, Tc2 = hot(Q)
            if Tg2 - Tc2 <= 0.0:
                cross = True
            Qs[i], UAs[i] = Q, UA
            Tw[i] = Tc2 + (Tg2 - Tc2) * (rc_term + self.fw[i]) / s       # outer wall of the tube at the hot end of the segment
            h_c, p, Tc, Tg, hg = h_c + Q / m_c, p2, Tc2, Tg2, hg + Q / m_g
            out["Tg"][i + 1], out["Tc"][i + 1], out["p"][i + 1] = Tg, Tc, p
        return Tg, {"Q_i": Qs, "UA_i": UAs, "T_wall": Tw, "cross": cross, **out}

    @staticmethod
    def _search(f, lo, hi, guess):
        """Root of the increasing function f on [lo, hi]: secant from the previous solution (K), brentq as the fallback."""
        if guess is not None and lo < guess < hi:
            try:
                f0 = f(guess)
                if abs(f0) < 1e-4:
                    return guess
                x1 = min(max(guess - f0, lo), hi)
                f1 = f(x1)
                for _ in range(8):
                    if abs(f1) < 1e-4:
                        return x1
                    if f1 == f0 or abs(f1) >= 1e5:
                        break
                    x2 = min(max(x1 - f1 * (x1 - guess) / (f1 - f0), lo), hi)
                    guess, f0, x1, f1 = x1, f1, x2, f(x2)
                if abs(f1) < 1e-4:
                    return x1
            except ValueError:
                pass
        if f(lo) >= 0.0:                                        # gas leaves at the CO2 inlet temperature: thermodynamic limit
            return lo
        return brentq(f, lo, hi, xtol=1e-9, rtol=1e-13)

    def reset(self):
        """Forget the warm start, so that the next solve does not depend on earlier calls."""
        self._Tg_out_last = None

    def solve(self, T_gas_in, m_gas, co2_in, m_co2, bypass=0.0, guess=None, warm_start=True):
        """Rating mode: duty, CO2 outlet temperature (T7), gas outlet and stack temperatures, pressure drop and wall
        temperature for the gas inlet temperature T_gas_in (K), gas flow m_gas (kg/s), CO2 inlet state (T, h, p) and flow.
        bypass: fraction of the gas flow that bypasses the heater and rejoins downstream (control variable).
        guess: starting value of the gas outlet temperature (K). If None and warm_start is True, the previous solution is
        used (faster in sweeps); warm_start=False or reset() gives a call that does not depend on call order. The result
        is the same either way within the solver tolerance (1e-4 K)."""
        gas = self.gas
        m_g = (1.0 - bypass) * m_gas
        lo, hi = co2_in["T"] + 1e-7, T_gas_in

        def f(Tgo):
            try:
                return self._march(Tgo, m_g, co2_in, m_co2)[0] - T_gas_in
            except ValueError:                                  # CO2 state out of the property range: the guess is far too high
                return 1e6
        if guess is None and warm_start:
            guess = getattr(self, "_Tg_out_last", None)
        Tg_out = self._search(f, lo, hi, guess)
        self._Tg_out_last = Tg_out
        _, m = self._march(Tg_out, m_g, co2_in, m_co2)
        Q = float(m["Q_i"].sum())
        h_stack = (1.0 - bypass) * float(gas.h(Tg_out)) + bypass * float(gas.h(T_gas_in))
        dT = m["Tg"] - m["Tc"]
        if m["cross"]:
            warnings.warn(f"Heater: temperature cross in a segment (gas {T_gas_in - 273.15:.1f} C, {m_g:.2f} kg/s; "
                          f"CO2 {m_co2:.2f} kg/s); the result sits at the thermodynamic limit", RuntimeWarning)
        return {"Q": Q, "T7": float(m["Tc"][-1]), "T_gas_out": float(Tg_out), "T_stack": float(gas.T_of_h(h_stack)),
                "min_dT": float(dT.min()), "p_out": float(m["p"][-1]), "dp": float(co2_in["p"] - m["p"][-1]),
                "T_wall_max": float(m["T_wall"].max()), "UA_total": float(m["UA_i"].sum()), "cross": m["cross"],
                "bypass": bypass, "Q_i": m["Q_i"], "UA_i": m["UA_i"], "T_gas": m["Tg"], "T_co2": m["Tc"], "T_wall": m["T_wall"],
                "p": m["p"]}

    def bypass_for_T7(self, T7_target, T_gas_in, m_gas, co2_in, m_co2, b_max=0.9):
        """Bypass fraction that brings T7 down to T7_target (0 if T7 is already at or below it)."""
        r0 = self.solve(T_gas_in, m_gas, co2_in, m_co2, 0.0)
        if r0["T7"] <= T7_target:
            return 0.0, r0
        if self.solve(T_gas_in, m_gas, co2_in, m_co2, b_max)["T7"] > T7_target:
            raise ValueError("T7 cannot be held even with the largest bypass")
        b = brentq(lambda b: self.solve(T_gas_in, m_gas, co2_in, m_co2, b)["T7"] - T7_target, 0.0, b_max, xtol=1e-7)
        return b, self.solve(T_gas_in, m_gas, co2_in, m_co2, b)


# ----------------------------------------------------------------------------------------------------------------------
# Dynamic model: thermal inertia of tubes and fins
# ----------------------------------------------------------------------------------------------------------------------
class DynamicHeater:
    """Heater with thermal inertia: the 20 segments of SegmentedHeater, each with one lumped metal temperature T_m,i.

    Physics per segment i (gas flows from segment N-1 down to 0, CO2 from 0 up to N-1):
        gas  -> metal : Q_g,i = m_g cp_g (T_g,in - T_m,i) (1 - exp(-UA_g,i / (m_g cp_g)))
        metal -> CO2  : Q_c,i = m_c cp_c (T_m,i - T_c,in) (1 - exp(-UA_c,i / (m_c cp_c)))
        C_i dT_m,i/dt = Q_g,i - Q_c,i
    The gas and the CO2 are quasi-steady (their own heat capacity and transit time, about 10 s for the CO2, are small next
    to the metal's), each sees the segment metal at one temperature, and cp is taken at the segment inlet; the outlet
    temperatures come from the gas table and from CO2 properties at the outlet enthalpy, as in the steady model.

    Conductances: the segment resistance is split with the design shares into a gas side (gas film + fouling + half the
    wall) and a CO2 side (CO2 film + half the wall). Off-design, the film terms scale with flow and gas properties exactly as
    in SegmentedHeater. A calibration factor k_i per segment (stored in self.k) is solved at the design point so that the
    steady state of this model reproduces every design segment duty, hence T7 and the stack temperature, exactly. Off-design
    steady states differ from SegmentedHeater by the difference between a uniform-metal segment and a pure counterflow
    segment, which is small with 20 segments (checked in check_heater.py, section F).

    Heat capacity C_i = metal mass (tubes + fins) x cp_metal + CO2 held in the tubes x cp (design values), from the
    shares file. The metal temperature is the mean of tube and fins; the hottest tube wall and the fin tips are not
    resolved inside a segment.

    Use:
        dyn = DynamicHeater(seg, shares)                    # seg: SegmentedHeater of the same design, shares: load_shares()
        Tm0 = dyn.Tm_design                                  # or dyn.steady(...)["Tm"]
        res = dyn.simulate(t_eval, inputs, Tm0)              # inputs(t) -> dict(T_gas_in, m_gas, co2_in, m_co2, bypass)
        Tm1, out = dyn.step(Tm0, dt, inputs_now)             # one step, for coupling to a quasi-steady cycle model"""

    def __init__(self, seg, shares):
        if not all(k in shares for k in ("M_metal", "V_co2", "rho_c", "cp_c", "cp_metal")):
            raise KeyError("The shares file has no metal mass / CO2 volume columns: rerun heater_resistance_shares.py")
        self.seg, self.N, self.gas, self.tr = seg, seg.N, seg.gas, seg.tr
        self.C = shares["M_metal"] * shares["cp_metal"] + shares["V_co2"] * shares["rho_c"] * shares["cp_c"]   # J/K
        T_g = seg.Tg_b_des
        # CO2 temperatures on the design pressure profile of the model (the march's own profile)
        T_c = np.array([PropsSI("T", "H", h, "P", p, FLUID) for h, p in zip(seg.h_b_des, seg.p_b_des)])
        self.G_in_des = None if self.tr is None else np.array([self.tr.G(T) for T in T_g[1:]])   # gas inlet (hot end) of each segment
        cpc_des = [PropsSI("C", "H", h, "P", p, FLUID) for h, p in zip(seg.h_b_des[:-1], seg.p_b_des[:-1])]
        # design calibration: k_i and T_m,i such that the gas and the CO2 both carry the design duty Q_i of the segment
        self.k, self.Tm_design = np.ones(self.N), np.zeros(self.N)
        m_g, m_c = seg.m_gas_des, seg.m_co2_des
        for i in range(self.N):
            Q, cpg, cpc = seg.Q_i[i], self._cp_gas(T_g[i + 1]), cpc_des[i]
            UAg0, UAc0 = self._ua_sides(i, 1.0, 1.0, T_g[i + 1], k=1.0)

            def resid(k):
                Tm = T_g[i + 1] - Q / (m_g * cpg * (1.0 - np.exp(-k * UAg0 / (m_g * cpg))))
                return m_c * cpc * (Tm - T_c[i]) * (1.0 - np.exp(-k * UAc0 / (m_c * cpc))) - Q, Tm
            k = brentq(lambda k: resid(k)[0], 0.3, 20.0, xtol=1e-12)
            self.k[i], self.Tm_design[i] = k, resid(k)[1]

    # ---- helpers ----
    def _cp_gas(self, T):
        return float(self.gas.h(T + 0.5) - self.gas.h(T - 0.5))

    def _ua_sides(self, i, r_g, r_c, Tg_in, k=None):
        """Gas-side and CO2-side conductances of segment i (W/K) for flow ratios r_g, r_c and gas inlet temperature Tg_in."""
        s = self.seg
        Fg = 1.0 if self.tr is None else self.G_in_des[i] / self.tr.G(Tg_in)
        Rg = s.fg[i] * r_g ** (-s.n_g) * Fg + s.ff[i] + 0.5 * s.fw[i]
        Rc = s.fc[i] * r_c ** (-s.n_c) + 0.5 * s.fw[i]
        kk = self.k[i] if k is None else k
        return kk * s.UA_des[i] / Rg, kk * s.UA_des[i] / Rc

    # ---- one evaluation of the segment balances for given metal temperatures ----
    def evaluate(self, Tm, T_gas_in, m_gas, co2_in, m_co2, bypass=0.0):
        """Heat flows and outlet states for metal temperatures Tm (K, array of N). Returns a dict with dTm/dt (K/s)."""
        seg, gas, N = self.seg, self.gas, self.N
        m_g = (1.0 - bypass) * m_gas
        r_g, r_c = m_g / seg.m_gas_des, m_co2 / seg.m_co2_des
        Qg, Qc = np.zeros(N), np.zeros(N)
        Tg = np.zeros(N + 1); Tc = np.zeros(N + 1); p = np.zeros(N + 1)
        UAg, UAc = np.zeros(N), np.zeros(N)
        # gas: hot end (segment N-1) to cold end
        Tg[N] = T_gas_in
        hg = float(gas.h(T_gas_in))
        for i in range(N - 1, -1, -1):
            Ug, Uc = self._ua_sides(i, r_g, r_c, Tg[i + 1])
            UAg[i], UAc[i] = Ug, Uc
            if m_g > 0.0:
                cpg = self._cp_gas(Tg[i + 1])
                Qg[i] = m_g * cpg * (Tg[i + 1] - Tm[i]) * (1.0 - np.exp(-Ug / (m_g * cpg)))
                hg -= Qg[i] / m_g
                Tg[i] = float(gas.T_of_h(hg))
            else:
                Tg[i] = Tg[i + 1]
        # CO2: cold end (segment 0) to hot end
        h_c, Tc[0], p[0] = co2_in["h"], co2_in["T"], co2_in["p"]
        tab = seg.tab
        for i in range(N):
            rho = tab.rho(h_c, p[i]) if tab is not None else PropsSI("D", "H", h_c, "P", p[i], FLUID)
            cpc = PropsSI("C", "H", h_c, "P", p[i], FLUID)
            Qc[i] = m_co2 * cpc * (Tm[i] - Tc[i]) * (1.0 - np.exp(-UAc[i] / (m_co2 * cpc)))
            p[i + 1] = p[i] - seg.dp_des[i] * (seg.rho_des[i] / rho) * r_c ** (2.0 - seg.b_fric[i])
            h_c += Qc[i] / m_co2
            Tc[i + 1] = tab.T(h_c, p[i + 1]) if tab is not None else PropsSI("T", "H", h_c, "P", p[i + 1], FLUID)
        h_stack = (1.0 - bypass) * hg + bypass * float(gas.h(T_gas_in))
        return {"dTm_dt": (Qg - Qc) / self.C, "Q_gas": float(Qg.sum()), "Q_co2": float(Qc.sum()), "Qg_i": Qg, "Qc_i": Qc,
                "T7": float(Tc[-1]), "T_gas_out": float(Tg[0]), "T_stack": float(gas.T_of_h(h_stack)), "p_out": float(p[-1]),
                "dp": float(co2_in["p"] - p[-1]), "Tm_max": float(np.max(Tm)), "T_gas": Tg, "T_co2": Tc, "Tm": np.asarray(Tm)}

    # ---- steady state of the dynamic model ----
    def steady(self, T_gas_in, m_gas, co2_in, m_co2, bypass=0.0, Tm0=None):
        """Metal temperatures with dTm/dt = 0 (Newton on the N heat balances)."""
        from scipy.optimize import fsolve
        x0 = self.Tm_design if Tm0 is None else np.asarray(Tm0, float)
        f = lambda Tm: self.evaluate(Tm, T_gas_in, m_gas, co2_in, m_co2, bypass)["dTm_dt"] * self.C / 1e3   # kW
        Tm, info, ier, msg = fsolve(f, x0, full_output=True, xtol=1e-10)
        if ier != 1:
            warnings.warn(f"DynamicHeater.steady: {msg}", RuntimeWarning)
        out = self.evaluate(Tm, T_gas_in, m_gas, co2_in, m_co2, bypass)
        out["Tm"] = Tm
        return out

    # ---- time integration ----
    def time_constants(self, r_g=1.0, r_c=1.0, T_gas_in=None):
        """Metal time constant of each segment, C_i / (UA_g,i + UA_c,i), s (at the design gas temperature profile if
        T_gas_in is None)."""
        T = self.seg.Tg_cold_des if T_gas_in is None else np.full(self.N, T_gas_in)
        return np.array([self.C[i] / sum(self._ua_sides(i, r_g, r_c, T[i])) for i in range(self.N)])

    def simulate(self, t_eval, inputs, Tm0=None, max_step=None, method="LSODA"):
        """Integrate from t_eval[0] to t_eval[-1]. inputs(t) returns dict(T_gas_in, m_gas, co2_in, m_co2[, bypass]).
        Returns a DataFrame with T7, duties, stack and gas outlet temperature, CO2 pressure drop, hottest metal
        temperature and the metal temperature of every segment (columns Tm_1 ... Tm_N, K; 1 = CO2 inlet end) at t_eval."""
        from scipy.integrate import solve_ivp
        t_eval = np.asarray(t_eval, float)
        x0 = self.Tm_design if Tm0 is None else np.asarray(Tm0, float)
        if max_step is None:
            max_step = 0.5 * float(self.time_constants().min())

        def rhs(t, Tm):
            u = inputs(t)
            return self.evaluate(Tm, u["T_gas_in"], u["m_gas"], u["co2_in"], u["m_co2"], u.get("bypass", 0.0))["dTm_dt"]
        sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), x0, t_eval=t_eval, method=method, max_step=max_step, rtol=1e-6, atol=1e-4)
        if not sol.success:
            warnings.warn(f"DynamicHeater.simulate: {sol.message}", RuntimeWarning)
        rows = []
        for j, t in enumerate(sol.t):
            u = inputs(t)
            o = self.evaluate(sol.y[:, j], u["T_gas_in"], u["m_gas"], u["co2_in"], u["m_co2"], u.get("bypass", 0.0))
            rows.append({"t (s)": t, "T7 (K)": o["T7"], "Q_gas (W)": o["Q_gas"], "Q_co2 (W)": o["Q_co2"],
                         "T_stack (K)": o["T_stack"], "T_gas_out (K)": o["T_gas_out"], "dp (Pa)": o["dp"], "Tm_max (K)": o["Tm_max"],
                         **{f"Tm_{i + 1} (K)": sol.y[i, j] for i in range(self.N)}})
        return pd.DataFrame(rows)

    def step(self, Tm, dt, u, method="LSODA"):
        """Advance the metal temperatures by dt (s) with constant inputs u (dict as in simulate). Returns (Tm_new, outputs).
        For coupling to a quasi-steady cycle model: solve the cycle with the heater outputs of Tm, then call step."""
        from scipy.integrate import solve_ivp
        f = lambda t, x: self.evaluate(x, u["T_gas_in"], u["m_gas"], u["co2_in"], u["m_co2"], u.get("bypass", 0.0))["dTm_dt"]
        sol = solve_ivp(f, (0.0, dt), np.asarray(Tm, float), method=method, rtol=1e-6, atol=1e-4)
        Tm1 = sol.y[:, -1]
        return Tm1, self.evaluate(Tm1, u["T_gas_in"], u["m_gas"], u["co2_in"], u["m_co2"], u.get("bypass", 0.0))
