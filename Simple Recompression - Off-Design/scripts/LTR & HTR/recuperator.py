"""Off-design model of a counterflow recuperator (HTR or LTR) with a fixed UA.

Given the inlet states, the two mass flows and the UA of the hardware, the duty q is the value for which the
segment-wise UA of the exchanger equals the fixed UA. The segment method is the one used in the cycle model
(sco2.cycle_adv._pinch_profile): the duty is split into n equal parts, CO2 properties are evaluated at every point
at the local enthalpy and pressure, and UA = sum of (segment duty / mean temperature difference). So the
effectiveness is not assumed: it follows from the flows and the CO2 properties, and the pinch is a result.

SegmentedRecuperator (below) is the model used for off-design work: the fixed hardware is the set of design segment conductances
and resistance shares (tables/HTR_resistance_shares.csv, LTR_resistance_shares.csv), and every segment conductance follows the
local flows and properties. The lumped fixed-UA functions are kept for comparison."""
from pathlib import Path

import numpy as np
from CoolProp.CoolProp import PropsSI
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq

from sco2.cycle_adv import _pinch_profile

FLUID = "CO2"


def _state(h, p):
    return {"h": h, "p": p, "T": PropsSI("T", "H", h, "P", p, FLUID)}


def q_max(hot_in, cold_in, m_hot, m_cold):
    """Thermodynamic limit of the duty (W): the smaller of the two sides cooled / heated to the other inlet temperature."""
    q_h = m_hot * (hot_in["h"] - PropsSI("H", "T", cold_in["T"], "P", hot_in["p"], FLUID))
    q_c = m_cold * (PropsSI("H", "T", hot_in["T"], "P", cold_in["p"], FLUID) - cold_in["h"])
    return min(q_h, q_c)


def ua_of_duty(q, hot_in, cold_in, m_hot, m_cold, dp_hot, dp_cold, n=30):
    """(UA in W/K, minimum temperature difference in K, profile) for a given duty q (W)."""
    prof = _pinch_profile(FLUID, hot_in, cold_in, q / m_hot, m_cold / m_hot, dp_hot, dp_cold, n)
    return prof["UA"] * m_hot, prof["min_dT"], prof


def solve(UA, hot_in, cold_in, m_hot, m_cold, dp_hot, dp_cold, n=30, rtol=1e-7):
    """Duty and outlet states of a recuperator with the fixed UA (W/K).

    UA(q) rises from 0 to infinity as q approaches the pinch limit, so the duty is found by bisection.
    Returns a dictionary with q (W), the effectiveness q / q_max, the minimum temperature difference, the outlet
    states and the profile."""
    qm = q_max(hot_in, cold_in, m_hot, m_cold)
    lo, hi = 0.0, qm
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        ua, dT, _ = ua_of_duty(mid, hot_in, cold_in, m_hot, m_cold, dp_hot, dp_cold, n)
        if dT <= 0.0 or ua > UA:
            hi = mid
        else:
            lo = mid
        if hi - lo < rtol * qm:
            break
    q = lo
    ua, dT, prof = ua_of_duty(q, hot_in, cold_in, m_hot, m_cold, dp_hot, dp_cold, n)
    hot_out = _state(hot_in["h"] - q / m_hot, hot_in["p"] * (1.0 - dp_hot))
    cold_out = _state(cold_in["h"] + q / m_cold, cold_in["p"] * (1.0 - dp_cold))
    return {"q": q, "eps": q / qm, "q_max": qm, "UA": ua, "min_dT": dT, "hot_out": hot_out, "cold_out": cold_out,
            "profile": prof}


# ---------------------------------------------------------------------------------------------------------------------
# Segmented off-design model
# ---------------------------------------------------------------------------------------------------------------------
class CO2Table:
    """Cubic-spline tables of T, rho and mu of CO2 on an (h, p) grid (built once from CoolProp, cached in an .npz file).
    Thermal conductivity k: spline of k(h, p) on the same grid (cached in <table>_k.npz). Specific heat: cp = 1 / (dT/dh) at constant p,
    the analytic derivative of the T spline (a spline of cp itself fails at the pseudo-critical peak; this one agrees with CoolProp to
    0.02 % at the 99th percentile). FAST = False restores the CoolProp calls (set it before the cycle is built; used for comparisons)."""
    H = np.arange(250e3, 1200.1e3, 2e3)                  # up to 1200 kJ/kg: hot turbine outlet at high gas temperature
    P = np.arange(7.0e6, 30.01e6, 0.5e6)                 # up to 30 MPa: p2 reaches 27.5 MPa at a cold wet bulb without control
    NAMES = ("T", "D", "V")
    FAST = True

    def __init__(self, cache=None):
        Z = None
        if cache is not None and Path(cache).exists():
            z = np.load(cache)
            if z["H"].shape == self.H.shape and z["P"].shape == self.P.shape:
                Z = {k: z[k] for k in self.NAMES}
        if Z is None:
            Z = {k: np.full((len(self.H), len(self.P)), np.nan) for k in self.NAMES}
            for j, p in enumerate(self.P):
                for i, h in enumerate(self.H):
                    try:
                        for k in self.NAMES:
                            Z[k][i, j] = PropsSI(k, "H", h, "P", p, FLUID)
                    except ValueError:
                        pass
            for k in self.NAMES:                        # points outside the property range: copy the neighbour at lower h
                for i in range(1, len(self.H)):
                    bad = np.isnan(Z[k][i])
                    Z[k][i][bad] = Z[k][i - 1][bad]
                Z[k][0][np.isnan(Z[k][0])] = 0.0
            if cache is not None:
                np.savez(cache, H=self.H, P=self.P, **Z)
        self.sp = {k: RectBivariateSpline(self.H, self.P, Z[k], kx=3, ky=3) for k in self.NAMES}
        self._build_k(cache)

    def _build_k(self, cache):
        """Spline of the thermal conductivity k(h, p), cached next to the main table."""
        kc = None if cache is None else Path(cache).with_name(Path(cache).stem + "_k.npz")
        L = None
        if kc is not None and kc.exists():
            z = np.load(kc)
            if z["H"].shape == self.H.shape and z["P"].shape == self.P.shape:
                L = z["L"]
        if L is None:
            L = np.full((len(self.H), len(self.P)), np.nan)
            for j, p in enumerate(self.P):
                for i, h in enumerate(self.H):
                    try:
                        L[i, j] = PropsSI("L", "H", h, "P", p, FLUID)
                    except ValueError:
                        pass
            for i in range(1, len(self.H)):                 # points outside the property range: copy the neighbour at lower h
                bad = np.isnan(L[i])
                L[i][bad] = L[i - 1][bad]
            L[0][np.isnan(L[0])] = 0.0
            if kc is not None:
                np.savez(kc, H=self.H, P=self.P, L=L)
        self.sp_k = RectBivariateSpline(self.H, self.P, L, kx=3, ky=3)

    def inside(self, h, p):
        return self.H[0] <= h <= self.H[-1] and self.P[0] <= p <= self.P[-1]

    def T(self, h, p):
        if not self.inside(h, p):
            return PropsSI("T", "H", h, "P", p, FLUID)
        return float(self.sp["T"].ev(h, p))

    def rho(self, h, p):
        if not self.inside(h, p):
            return PropsSI("D", "H", h, "P", p, FLUID)
        return float(self.sp["D"].ev(h, p))

    def props(self, h, p):
        g = lambda q: PropsSI(q, "H", h, "P", p, FLUID)
        if not self.inside(h, p):
            return {"rho": g("D"), "mu": g("V"), "k": g("L"), "cp": g("C")}
        if not self.FAST:
            return {"rho": float(self.sp["D"].ev(h, p)), "mu": float(self.sp["V"].ev(h, p)), "k": g("L"), "cp": g("C")}
        dTdh = float(self.sp["T"].ev(h, p, dx=1))
        return {"rho": float(self.sp["D"].ev(h, p)), "mu": float(self.sp["V"].ev(h, p)), "k": float(self.sp_k.ev(h, p)),
                "cp": 1.0 / dTdh if dTdh > 1e-9 else g("C")}

    def accuracy(self, n=300, seed=1, p_lo=7.6e6):
        rng = np.random.default_rng(seed)
        err = {k: 0.0 for k in self.NAMES}
        for h, p in zip(rng.uniform(300e3, 900e3, n), rng.uniform(p_lo, 26e6, n)):
            try:
                ref = {k: PropsSI(k, "H", h, "P", p, FLUID) for k in self.NAMES}
            except ValueError:
                continue
            err["T"] = max(err["T"], abs(self.T(h, p) - ref["T"]))
            t = self.props(h, p)
            err["D"] = max(err["D"], abs(t["rho"] / ref["D"] - 1.0))
            err["V"] = max(err["V"], abs(t["mu"] / ref["V"] - 1.0))
        return err


def _lmtd(a, b):
    if a <= 0.0 or b <= 0.0:
        return 0.0
    return a if abs(a - b) < 1e-9 * max(a, b) else (b - a) / np.log(b / a)


_LOWRE_DEFAULTS = {"low_Re_model": 1.0, "Re_lam": 2200.0, "lam_Pr_ref": 0.66, "lam_Pr_exp": 0.58,
                   "R_bend": 0.0, "lz_Dh_min": 9.70, "lz_Dh_max": 19.39}


def _dlt_geometry(ref):
    """Zigzag angle (rad), lZ/Dh and R/Dh for the de la Torre correlations. lZ = axial length of one straight leg
    (pitch_long, Nikitin Fig. 3: 4.50 mm); lZ/Dh is clamped to the correlation range 9.70-19.39 (Heatric/Nikitin: 3.9)."""
    g = lambda k: float(ref[k]) if k in ref.index else _LOWRE_DEFAULTS[k]
    d = float(ref["d_ch"])
    Dh = np.pi * d / (np.pi + 2.0)                           # semicircular channel
    alpha = np.radians(float(ref["zz_angle_deg"]))
    lz = min(max(float(ref["pitch_long"]) / Dh, g("lz_Dh_min")), g("lz_Dh_max"))
    return alpha, lz, g("R_bend") / Dh


def _dlt_raw(Re, Pr, ref):
    """de la Torre, Francois & Lin (2021) Int. J. Therm. Sci. 160, 106645: (Nu, apparent Fanning f) of a zigzag channel.
    Laminar Eqs. (25), (27) up to Re_lam = 2200, Eqs. (26), (28) above (fitted to Re 3200, used here up to 3500).
        (25) Nu = 5.54 + 2.2655e-6 a^0.2263 (50.954 - lZ/Dh)(47.234 - R/Dh) Re - 0.3119 / (a + 0.06419)
        (27) f Re = 0.01731 (a + 0.3185) / 1.0321^((0.6343 lZ/Dh - 8.414)^2) (0.5908 + 1/(R/Dh + 1.2849)) Re
                    + 0.72425 (29.525 - a^-0.9007)
        (26) Nu = 6.63e-6 (a + 2.9223)(170.627 - lZ/Dh) Re + 0.13046 a^0.1893 (49.097 - R/Dh)
        (28) f = 2.4169e-8 (a^2 - 1.36 a - 0.5939)(92.513 - lZ/Dh) Re
                 + 1.5267e-5 (a^2 - 2.314 a - 1.406)((lZ/Dh)^2 - 26.902 lZ/Dh - 42.563)(3.043 + 1/(R/Dh + 0.9821))
    a in rad (5-45 deg), 9.70 <= lZ/Dh <= 19.39, 0 <= R/Dh <= 6.31, helium Pr = 0.66: the Re term of Nu is scaled by
    (Pr / 0.66)^0.58 (Kim & No, 0.66 < Pr < 13.4; de la Torre Table A1). f: Delta p = 4 f (L_R / Dh) rho u^2 / 2, L_R = path length."""
    g = lambda k: float(ref[k]) if k in ref.index else _LOWRE_DEFAULTS[k]
    a, lz, r = _dlt_geometry(ref)
    prc = (Pr / g("lam_Pr_ref")) ** g("lam_Pr_exp")
    if Re <= g("Re_lam"):
        nu = 5.54 + 2.2655e-6 * a ** 0.2263 * (50.954 - lz) * (47.234 - r) * Re * prc - 0.3119 / (a + 0.06419)
        fRe = (0.01731 * (a + 0.3185) / 1.0321 ** ((0.6343 * lz - 8.414) ** 2) * (0.5908 + 1.0 / (r + 1.2849)) * Re
               + 0.72425 * (29.525 - a ** -0.9007))
        return nu, fRe / Re
    nu = 6.63e-6 * (a + 2.9223) * (170.627 - lz) * Re * prc + 0.13046 * a ** 0.1893 * (49.097 - r)
    f = (2.4169e-8 * (a * a - 1.36 * a - 0.5939) * (92.513 - lz) * Re
         + 1.5267e-5 * (a * a - 2.314 * a - 1.406) * (lz * lz - 26.902 * lz - 42.563) * (3.043 + 1.0 / (r + 0.9821)))
    return nu, f


def zigzag_nu_f(Re, Pr, ref):
    """Nusselt number and FANNING friction factor of a semicircular zigzag PCHE channel, and the branch used.

    Re >= Re_min (3500): Ngo et al. (2007)  Nu = 0.1696 Re^0.629 Pr^0.317,  f = 0.1924 Re^-0.091  (CO2 data).
    Re < Re_min, low_Re_model = 1 (default): shape of de la Torre et al. (2021), level anchored to Ngo at Re_min:
        Nu = Nu_dlT(Re, Pr) * Nu_Ngo(Re_min, Pr) / Nu_dlT(Re_min, Pr),   f likewise.
      The off-design model uses only Nu / Nu_des and f / f_des, so the absolute level drops out; anchoring removes the
      jump at Re_min (de la Torre's level is 20-35 % below Ngo in Nu and about 3.7 times below in f: Ngo's channel has
      sharper 52 deg bends and Ngo's f is referred to the core length, de la Torre's to the path length).
    low_Re_model = 0: Ngo extrapolated below Re_min (bracket).
    regime: 0 = Ngo, 1 = de la Torre shape above Re_lam (2200), 2 = de la Torre laminar shape."""
    g = lambda k: float(ref[k]) if k in ref.index else _LOWRE_DEFAULTS[k]
    Re = max(float(Re), 1.0)
    re_lo = float(ref["Re_min"])
    ngo = lambda R_: (float(ref["Nu_c"]) * R_ ** float(ref["Nu_a"]) * Pr ** float(ref["Nu_b"]), float(ref["f_c"]) * R_ ** float(ref["f_d"]))
    regime = 0 if Re >= re_lo else (2 if Re <= g("Re_lam") else 1)
    if regime == 0 or g("low_Re_model") == 0:
        nu, f = ngo(Re)
        return nu, f, regime
    nu, f = _dlt_raw(Re, Pr, ref)
    nu0, f0 = _dlt_raw(re_lo, Pr, ref)
    nn, fn = ngo(re_lo)
    return nu * nn / nu0, f * fn / f0, regime


class SegmentedRecuperator:
    def __init__(self, shares, design, hot_out_des, cold_out_des, ref, table):
        """shares: DataFrame of <name>_resistance_shares.csv; design: design_point.recuperator_design()[name]; hot_out_des,
        cold_out_des: design outlet states (h, p); ref: reference-data Series (a = Nu_a, b = Nu_b, f_d, limits); table: CO2Table.
        Per segment (i = 0 is the cold end: hot outlet, cold inlet):  1/UA_i = (1/UA_i,des) [ f_hot R_hot + f_cold R_cold + f_wall ]
        with R = h_des / h and h / h_des = [Nu(Re, Pr) / Nu(Re_des, Pr_des)] (k / k_des), Re = Re_des (m / m_des)(mu_des / mu);
        Nu from zigzag_nu_f (Ngo above Re 3500, de la Torre et al. 2021 below). In the Ngo range this is exactly
        (Re / Re_des)^a (Pr / Pr_des)^b. Local properties are taken at the cold-end boundary of the segment on each side, design
        values at the same place. Every segment obeys Q = UA_i LMTD_i (exact counterflow; the duty of each segment is solved).
        Pressure drop: the design drop of each side is split between the segments in proportion to f L G^2 / rho (segment length
        and density from the shares table); off-design  dp_i = dp_i,des (f / f_des) (rho_des / rho) (m / m_des)^2."""
        self.tab, self.N, self.ref = table, len(shares), ref
        self.a, self.b, self.fd = float(ref["Nu_a"]), float(ref["Nu_b"]), float(ref["f_d"])
        self.Re_lim, self.Pr_lim = (float(ref["Re_min"]), float(ref["Re_max"])), (float(ref["Pr_min"]), float(ref["Pr_max"]))
        s = shares
        self._Re_des_h = s["Re_hot"].to_numpy(float)
        self._Re_des_c = s["Re_cold"].to_numpy(float)
        self.UA_des = s["UA_i (W/K)"].to_numpy(float)
        self.fh, self.fc, self.fw = (s["f_hot"].to_numpy(float), s["f_cold"].to_numpy(float), s["f_wall"].to_numpy(float))
        self.Q_des = float(s["Q_i (W)"].sum())
        self.m_h_des, self.m_c_des = design["m_hot"], design["m_cold"]
        hi, ci = design["hot_in"], design["cold_in"]
        f = np.concatenate([s["f_from"].to_numpy(float), [1.0]])
        h_h = hot_out_des["h"] + f * (hi["h"] - hot_out_des["h"])
        p_h = hot_out_des["p"] + f * (hi["p"] - hot_out_des["p"])
        h_c = ci["h"] + f * (cold_out_des["h"] - ci["h"])
        p_c = ci["p"] + f * (cold_out_des["p"] - ci["p"])
        self.hot_des = [table.props(h_h[i], p_h[i]) for i in range(self.N)]
        self.cold_des = [table.props(h_c[i], p_c[i]) for i in range(self.N)]
        # design Nu and f of every segment side (boundary properties, design Re from the table)
        Pr_of = lambda d: d["cp"] * d["mu"] / d["k"]
        self._nu_des_h = np.array([zigzag_nu_f(self._Re_des_h[i], Pr_of(self.hot_des[i]), ref)[0] for i in range(self.N)])
        self._nu_des_c = np.array([zigzag_nu_f(self._Re_des_c[i], Pr_of(self.cold_des[i]), ref)[0] for i in range(self.N)])
        self._f_des_h = np.array([zigzag_nu_f(self._Re_des_h[i], 1.0, ref)[1] for i in range(self.N)])
        self._f_des_c = np.array([zigzag_nu_f(self._Re_des_c[i], 1.0, ref)[1] for i in range(self.N)])
        # design pressure drop split by f L G^2 / rho (equal split if the table has no segment lengths)
        dp_h_tot, dp_c_tot = hi["p"] - hot_out_des["p"], ci["p"] - cold_out_des["p"]
        if {"L_seg (m)", "rho_hot", "rho_cold"} <= set(s.columns):
            L = s["L_seg (m)"].to_numpy(float)
            wh = self._f_des_h * L / s["rho_hot"].to_numpy(float)
            wc = self._f_des_c * L / s["rho_cold"].to_numpy(float)
            self.dp_h_des, self.dp_c_des = dp_h_tot * wh / wh.sum(), dp_c_tot * wc / wc.sum()
        else:
            self.dp_h_des, self.dp_c_des = np.full(self.N, dp_h_tot / self.N), np.full(self.N, dp_c_tot / self.N)
        self.p_h_in_des, self.p_c_in_des = hi["p"], ci["p"]
        self.UA_total_des = float(self.UA_des.sum())
        self.name = None

    def _ratio(self, m, m_des, pr, des, Re_des, nu_des):
        """h / h_des of one segment side, with the local Re, Pr and the regime of the correlation (0 Ngo, 1 blend, 2 laminar)."""
        Re = Re_des * (m / m_des) * des["mu"] / pr["mu"]
        Pr = pr["cp"] * pr["mu"] / pr["k"]
        nu, _, reg = zigzag_nu_f(Re, Pr, self.ref)
        return nu / nu_des * (pr["k"] / des["k"]), Re, Pr, reg

    def _march(self, h_ho, m_h, m_c, h_hot_in, cold_in, p_h, p_c):
        N = self.N
        h_h, h_c = h_ho, cold_in["h"]
        Th, Tc = self.tab.T(h_h, p_h[0]), self.tab.T(h_c, p_c[0])
        o = {k: np.zeros(N + 1) for k in ("Th", "Tc", "hh", "hc")}
        o["Th"][0], o["Tc"][0], o["hh"][0], o["hc"][0] = Th, Tc, h_h, h_c
        Q_i, UA_i, Re_h, Re_c, Pr_h, Pr_c = (np.zeros(N) for _ in range(6))
        rho_h, rho_c, mu_h, mu_c = (np.zeros(N) for _ in range(4))
        reg_h, reg_c = np.zeros(N, int), np.zeros(N, int)
        cross = False
        for i in range(N):
            ph, pc = self.tab.props(h_h, p_h[i]), self.tab.props(h_c, p_c[i])
            Rh, Re_h[i], Pr_h[i], reg_h[i] = self._ratio(m_h, self.m_h_des, ph, self.hot_des[i], self._Re_des_h[i], self._nu_des_h[i])
            Rc, Re_c[i], Pr_c[i], reg_c[i] = self._ratio(m_c, self.m_c_des, pc, self.cold_des[i], self._Re_des_c[i], self._nu_des_c[i])
            UA = self.UA_des[i] / (self.fh[i] / Rh + self.fc[i] / Rc + self.fw[i])
            dT0 = Th - Tc
            ph2, pc2 = p_h[i + 1], p_c[i + 1]

            def ends(Q):
                return self.tab.T(h_h + Q / m_h, ph2), self.tab.T(h_c + Q / m_c, pc2)

            def g(Q):
                try:
                    Th2, Tc2 = ends(Q)
                except ValueError:
                    return 1.0
                dTh = Th2 - Tc2
                return Q if dTh <= 0.0 else Q - UA * _lmtd(dT0, dTh)
            Q = 0.0
            if dT0 > 0.0:
                hi = UA * dT0
                for _ in range(80):
                    if g(hi) > 0.0:
                        break
                    hi *= 2.0
                Q = brentq(g, 0.0, hi, xtol=1.0, rtol=1e-9)
            Th2, Tc2 = ends(Q)
            cross = cross or (Th2 - Tc2 <= 0.0)
            Q_i[i], UA_i[i] = Q, UA
            rho_h[i], rho_c[i], mu_h[i], mu_c[i] = ph["rho"], pc["rho"], ph["mu"], pc["mu"]
            h_h, h_c, Th, Tc = h_h + Q / m_h, h_c + Q / m_c, Th2, Tc2
            o["Th"][i + 1], o["Tc"][i + 1], o["hh"][i + 1], o["hc"][i + 1] = Th, Tc, h_h, h_c
        return h_h, {"Q_i": Q_i, "UA_i": UA_i, "Re_h": Re_h, "Re_c": Re_c, "Pr_h": Pr_h, "Pr_c": Pr_c, "rho_h": rho_h,
                     "rho_c": rho_c, "mu_h": mu_h, "mu_c": mu_c, "reg_h": reg_h, "reg_c": reg_c, "cross": cross, **o}

    def attach_reynolds(self, shares):
        """Kept for compatibility: the design Reynolds numbers are now read in the constructor."""
        self._Re_des_h = shares["Re_hot"].to_numpy(float)
        self._Re_des_c = shares["Re_cold"].to_numpy(float)

    def _dp_profiles(self, m_h, m_c, hot_in_p, cold_in_p, m=None):
        """Pressure at the N + 1 segment boundaries. dp_i = dp_i,des (f / f_des) (rho_des / rho) (m / m_des)^2."""
        N, fz = self.N, lambda Re: zigzag_nu_f(Re, 1.0, self.ref)[1]
        rh, rc_ = m_h / self.m_h_des, m_c / self.m_c_des
        if m is None:                                          # first guess: design properties, scaled by the flow only
            dh = np.array([self.dp_h_des[i] * fz(self._Re_des_h[i] * rh) / self._f_des_h[i] * rh ** 2 for i in range(N)])
            dc = np.array([self.dp_c_des[i] * fz(self._Re_des_c[i] * rc_) / self._f_des_c[i] * rc_ ** 2 for i in range(N)])
        else:
            dh = np.array([self.dp_h_des[i] * fz(m["Re_h"][i]) / self._f_des_h[i] * (self.hot_des[i]["rho"] / m["rho_h"][i]) * rh ** 2
                           for i in range(N)])
            dc = np.array([self.dp_c_des[i] * fz(m["Re_c"][i]) / self._f_des_c[i] * (self.cold_des[i]["rho"] / m["rho_c"][i]) * rc_ ** 2
                           for i in range(N)])
        p_h = np.concatenate([[0.0], np.zeros(N)])
        p_h[N] = hot_in_p
        for i in range(N - 1, -1, -1):
            p_h[i] = p_h[i + 1] - dh[i]
        p_c = np.zeros(N + 1)
        p_c[0] = cold_in_p
        for i in range(N):
            p_c[i + 1] = p_c[i] - dc[i]
        return p_h, p_c

    def _find_h_ho(self, F, lo, hi, guess):
        """Root of F(h_hot_out) = 0: secant from the previous solution (about 4 marches), full brentq bracket as a fallback."""
        if guess is not None and lo < guess < hi:
            try:
                f0 = F(guess)
                if abs(f0) < 0.05:
                    return guess
                x1 = min(max(guess - f0, lo), hi)
                f1 = F(x1)
                for _ in range(8):
                    if abs(f1) < 0.05:
                        return x1
                    if f1 == f0:
                        break
                    x2 = x1 - f1 * (x1 - guess) / (f1 - f0)
                    x2 = min(max(x2, lo), hi)
                    guess, f0, x1, f1 = x1, f1, x2, F(x2)
                if abs(f1) < 0.05:
                    return x1
            except ValueError:
                pass
        return lo if F(lo) >= 0.0 else brentq(F, lo, hi, xtol=0.05, rtol=1e-10)

    def solve(self, hot_in, cold_in, m_hot, m_cold, passes=4, p_tol=30.0):
        """Rating mode. hot_in, cold_in: dicts with h, p (T optional); flows in kg/s. Returns duty q, effectiveness, outlet states,
        minimum dT, total UA, Reynolds and Prandtl ranges and the number of segments outside the correlation range.
        The pressure profiles are iterated (pass by pass) until the outlet pressures change by less than p_tol (Pa); the hot-outlet
        enthalpy is found by a secant search started from the previous solution."""
        cold_in = dict(cold_in)
        cold_in["T"] = self.tab.T(cold_in["h"], cold_in["p"])
        p_h, p_c = self._dp_profiles(m_hot, m_cold, hot_in["p"], cold_in["p"])
        h_ho = getattr(self, "_h_ho_last", None)
        for _ in range(passes):
            lo = PropsSI("H", "T", cold_in["T"] + 1e-6, "P", p_h[0], FLUID)

            def F(h):
                try:
                    return self._march(h, m_hot, m_cold, hot_in["h"], cold_in, p_h, p_c)[0] - hot_in["h"]
                except ValueError:
                    return 1e9
            h_ho = self._find_h_ho(F, lo, hot_in["h"], h_ho)
            _, m = self._march(h_ho, m_hot, m_cold, hot_in["h"], cold_in, p_h, p_c)
            p_h_new, p_c_new = self._dp_profiles(m_hot, m_cold, hot_in["p"], cold_in["p"], m)
            change = max(abs(p_h_new[0] - p_h[0]), abs(p_c_new[-1] - p_c[-1]))
            p_h, p_c = p_h_new, p_c_new
            if change < p_tol:
                break
        self._h_ho_last = h_ho
        q = float(m["Q_i"].sum())
        qm = q_max({"h": hot_in["h"], "p": p_h[-1], "T": self.tab.T(hot_in["h"], p_h[-1])}, cold_in, m_hot, m_cold)
        dT = m["Th"] - m["Tc"]
        out = lambda v, lim: (v < lim[0]) | (v > lim[1])
        re_h, re_c = out(m["Re_h"], self.Re_lim), out(m["Re_c"], self.Re_lim)
        pr_h, pr_c = out(m["Pr_h"], self.Pr_lim), out(m["Pr_c"], self.Pr_lim)
        out_re, out_pr = int(re_h.sum() + re_c.sum()), int(pr_h.sum() + pr_c.sum())
        out_any = int((re_h | pr_h).sum() + (re_c | pr_c).sum())
        n_low = int((m["reg_h"] > 0).sum() + (m["reg_c"] > 0).sum())       # segment sides on the blend or laminar branch
        n_lam = int((m["reg_h"] == 2).sum() + (m["reg_c"] == 2).sum())      # segment sides fully laminar
        return {"q": q, "eps": q / qm, "q_max": qm, "UA": float(m["UA_i"].sum()), "min_dT": float(dT.min()), "cross": m["cross"],
                "hot_out": {"h": float(m["hh"][0]), "p": float(p_h[0]), "T": float(m["Th"][0])},
                "cold_out": {"h": float(m["hc"][-1]), "p": float(p_c[-1]), "T": float(m["Tc"][-1])},
                "dp_hot": float(hot_in["p"] - p_h[0]), "dp_cold": float(cold_in["p"] - p_c[-1]),
                "Re_hot_min": float(m["Re_h"].min()), "Re_cold_min": float(m["Re_c"].min()),
                "Re_hot_max": float(m["Re_h"].max()), "Re_cold_max": float(m["Re_c"].max()),
                "Pr_hot_max": float(m["Pr_h"].max()), "Pr_cold_max": float(m["Pr_c"].max()),
                "Pr_hot_min": float(m["Pr_h"].min()), "Pr_cold_min": float(m["Pr_c"].min()),
                "n_outside_Re": out_re, "n_outside_Pr": out_pr, "n_outside": out_any, "n_low_Re": n_low, "n_laminar": n_lam,
                "Q_i": m["Q_i"], "UA_i": m["UA_i"], "T_hot": m["Th"], "T_cold": m["Tc"], "Re_hot": m["Re_h"], "Re_cold": m["Re_c"]}
