"""Off-design model of the centrifugal compressors (Dyreby 2014, Sandia compressor correlations).

One stage is described by two dimensionless numbers and a speed correction:
    flow coefficient   phi = m / (rho_in * U * D**2)            U = (D / 2) * omega  (tip speed)
    head coefficient   psi = dh_s / U**2                        dh_s: isentropic enthalpy rise to the outlet pressure
    speed correction   phi* = phi * (N / N_des)**0.2
    psi*(phi*), eta*(phi*)  fourth-order polynomials fitted to the Sandia data
    psi     = psi* / (N_des / N)**((20 phi*)**3)
    eta     = eta_des * 1.47528 * eta* / (N_des / N)**((20 phi*)**5)      (= eta_des at phi_des and N = N_des)
The design point fixes the hardware: phi_des = 0.02971 gives psi_des = 0.4588, so the design head fixes U and the design
flow fixes D; the design speed follows from U and D. The speed N is an input of the operating point, so a constant-speed
shaft and a variable-speed drive are the same model with a different N.
The recompressor is two such stages in series on one shaft (same speed, different diameters). Shaft power only: motor,
variable-speed-drive and bearing losses are not included.

Operating limits (flags returned by map_point / operate):
  surge       phi below the peak of the pressure characteristic at that speed (d psi / d phi = 0, about 0.75 phi_des):
              left of the peak the characteristic rises with flow, the classic unstable side. More conservative than the
              Sandia limit phi* < 0.02 (kept as 'surge_sandia'), which lies left of the peak.
  surge_margin  phi / phi_peak - 1 (flow margin at constant speed); 'low_margin' when it is below SURGE_MARGIN (10 %).
  choke       phi above the flow where eta / eta_des falls to CHOKE_ETA_RATIO (0.85), about 1.37 phi_des. A practical
              high-flow limit: the polynomials run on to psi* = 0 (phi* about 0.05), but a real stage chokes earlier.
  overload    psi* <= 0 (end of the map). The result is not physical: valid = False, head 0, efficiency clamped.
  outside     speed ratio outside the range of the data (0.6 to 1.2).
  valid       False for overload or an efficiency below ETA_MIN; such points must not be used.
Inlet (impeller eye) check: the static pressure in the eye, from the axial velocity with an assumed eye geometry, and the
local minimum on the blade suction side (blade loading coefficient LAMBDA_W on the relative velocity at the eye tip), are
compared with the critical pressure. Below it, the isentrope from the inlet state is tested for the two-phase region:
'two_phase_risk'. The eye geometry is an assumption (EYE_RATIO, HUB_RATIO): it is not part of the Sandia map."""
from functools import lru_cache

import numpy as np
from CoolProp.CoolProp import PropsSI
from scipy.optimize import brentq, minimize_scalar

FLUID = "CO2"
PHI_DES = 0.02971                       # design flow coefficient (efficiency maximum of the Sandia map)
PHI_SURGE = 0.02                        # Sandia surge limit on phi* (Dyreby; less conservative than the peak of psi)
N_RANGE = (0.6, 1.2)                    # speed ratios N / N_des covered by the Sandia data
SURGE_MARGIN = 0.10                     # required flow margin to the surge line (fraction)
CHOKE_ETA_RATIO = 0.85                  # practical high-flow limit: eta / eta_des falls to this value
ETA_MIN = 0.05                          # efficiency floor: points below it are not valid
EYE_RATIO = 0.55                        # impeller eye (inducer tip) diameter / rotor diameter   (assumption)
HUB_RATIO = 0.30                        # hub diameter / eye diameter                            (assumption)
LAMBDA_W = 0.15                         # blade loading coefficient for the suction-side pressure dip, on 1/2 rho W^2
P_CRIT = PropsSI("Pcrit", FLUID)


def state_Tp(T, p):
    return {"T": T, "p": p, "h": PropsSI("H", "T", T, "P", p, FLUID), "s": PropsSI("S", "T", T, "P", p, FLUID),
            "rho": PropsSI("D", "T", T, "P", p, FLUID)}


def state_hp(h, p):
    return {"T": PropsSI("T", "H", h, "P", p, FLUID), "p": p, "h": h, "s": PropsSI("S", "H", h, "P", p, FLUID),
            "rho": PropsSI("D", "H", h, "P", p, FLUID)}


def psi_star(f):
    return (((-498626.0 * f + 53224.0) * f - 2505.0) * f + 54.6) * f + 0.04049


def eta_star(f):
    return (((-1.638e6 * f + 182725.0) * f - 8089.0) * f + 168.6) * f - 0.7069


PSI_DES = float(psi_star(PHI_DES))


def _psi(phi, r):
    fs = phi * r ** 0.2
    return psi_star(fs) / (1.0 / r) ** ((20.0 * fs) ** 3)


def _eta_ratio(phi, r):
    fs = phi * r ** 0.2
    return 1.47528 * eta_star(fs) / (1.0 / r) ** ((20.0 * fs) ** 5)


@lru_cache(maxsize=4096)
def _limits_cached(r6):
    r = r6 / 1e6
    peak = minimize_scalar(lambda p: -_psi(p, r), bounds=(0.010, 0.040), method="bounded", options={"xatol": 1e-9}).x
    try:
        choke = brentq(lambda p: _eta_ratio(p, r) - CHOKE_ETA_RATIO, PHI_DES, 0.06, xtol=1e-10)
    except ValueError:
        choke = 0.05
    return float(peak), float(choke)


def phi_limits(r):
    """(phi at the peak of psi = surge line, phi at the practical choke limit) for the speed ratio r. Both are flow
    coefficients phi (not phi*); they vary little with speed (peak 0.0221-0.0231, choke about 0.0408 for r = 0.6-1.2)."""
    return _limits_cached(int(round(r * 1e6)))


def map_point(phi, r):
    """Head coefficient psi and efficiency ratio eta / eta_des for the flow coefficient phi and the speed ratio r = N / N_des,
    with phi*, the surge line and margin, and the flags (see the module docstring)."""
    fs = phi * r ** 0.2
    ps = psi_star(fs)
    psi = ps / (1.0 / r) ** ((20.0 * fs) ** 3)
    er = 1.47528 * eta_star(fs) / (1.0 / r) ** ((20.0 * fs) ** 5)
    phi_pk, phi_ch = phi_limits(r)
    sm = phi / phi_pk - 1.0
    return {"psi": float(psi), "eta_ratio": float(er), "phi_star": float(fs), "phi_surge": phi_pk, "phi_choke": phi_ch,
            "surge_margin": float(sm), "surge": bool(phi < phi_pk), "low_margin": bool(sm < SURGE_MARGIN),
            "surge_sandia": bool(fs < PHI_SURGE), "choke": bool(phi > phi_ch), "overload": bool(ps <= 0.0),
            "outside": bool(r < N_RANGE[0] or r > N_RANGE[1])}


def eye_check(st_in, m, D, U, eye_ratio=EYE_RATIO, hub_ratio=HUB_RATIO, lam_w=LAMBDA_W):
    """Static pressure in the impeller eye and on the blade suction side, for the inlet state (total), mass flow, rotor
    diameter D and tip speed U. Isentropic acceleration from the inlet state. Returns pressures, velocities and the flag
    two_phase_risk (local static pressure below the critical pressure with the isentrope inside the two-phase region)."""
    D_eye = eye_ratio * D
    A_eye = np.pi / 4.0 * D_eye ** 2 * (1.0 - hub_ratio ** 2)
    c = m / (st_in["rho"] * A_eye)                                    # axial velocity in the eye (no pre-swirl)
    U_eye = U * eye_ratio
    W = np.hypot(c, U_eye)                                            # relative velocity at the eye tip

    def p_static(dh):
        try:
            return PropsSI("P", "H", st_in["h"] - dh, "S", st_in["s"], FLUID)
        except ValueError:
            return np.nan
    p_eye = p_static(0.5 * c ** 2)
    rho_eye = PropsSI("D", "H", st_in["h"] - 0.5 * c ** 2, "S", st_in["s"], FLUID) if np.isfinite(p_eye) else st_in["rho"]
    p_min = p_eye - lam_w * 0.5 * rho_eye * W ** 2
    risk = False
    if not np.isfinite(p_min):                                        # property call failed near the dome: treat as a risk
        risk = True
    elif p_min < P_CRIT:
        try:
            q = PropsSI("Q", "P", max(p_min, 1e5), "S", st_in["s"], FLUID)
            risk = bool(0.0 <= q <= 1.0)
        except ValueError:
            risk = True
    return {"c_eye": float(c), "W_eye": float(W), "p_eye": float(p_eye), "p_min": float(p_min),
            "margin_p_eye": float(p_eye - P_CRIT), "margin_p_min": float(p_min - P_CRIT), "two_phase_risk": risk}


class CompressorStage:
    def __init__(self, D, N_des, eta_des):
        """Hardware: rotor diameter D (m), design speed N_des (rpm), design isentropic efficiency."""
        self.D, self.N_des, self.eta_des = D, N_des, eta_des

    @classmethod
    def from_design(cls, T_in, p_in, p_out, m, eta):
        """Size one stage for the design point: inlet T (K) and p (Pa), outlet p (Pa), mass flow (kg/s), efficiency."""
        s = state_Tp(T_in, p_in)
        dh_s = PropsSI("H", "P", p_out, "S", s["s"], FLUID) - s["h"]
        U = np.sqrt(dh_s / PSI_DES)
        D = np.sqrt(m / (PHI_DES * s["rho"] * U))
        return cls(D, 2.0 * U / D * 60.0 / (2.0 * np.pi), eta)

    @property
    def U_des(self):
        return 0.5 * self.D * self.N_des * 2.0 * np.pi / 60.0

    def operate(self, st_in, m, N, eye=True):
        """Operating point for the inlet state st_in (dict with h, p, s, rho), mass flow m (kg/s) and speed N (rpm):
        flow and head coefficients, efficiency, outlet pressure, work, outlet state, the map flags and (eye=True) the
        impeller-eye check. Points with valid = False (overload, efficiency below ETA_MIN) carry a zero head and a clamped
        efficiency so that solvers get finite numbers; they must not be used as results."""
        r = N / self.N_des
        U = 0.5 * self.D * N * 2.0 * np.pi / 60.0
        phi = m / (st_in["rho"] * U * self.D ** 2)
        mp = map_point(phi, r)
        eta_raw = self.eta_des * mp["eta_ratio"]
        valid = (not mp["overload"]) and eta_raw >= ETA_MIN
        eta = max(eta_raw, ETA_MIN)
        dh_s = max(mp["psi"], 0.0) * U ** 2 if valid else 0.0
        p_out = PropsSI("P", "H", st_in["h"] + dh_s, "S", st_in["s"], FLUID) if dh_s > 0.0 else st_in["p"]
        w = dh_s / eta
        out = state_hp(st_in["h"] + w, p_out)
        res = {"phi": phi, "psi": mp["psi"], "phi_star": mp["phi_star"], "eta": eta, "eta_raw": eta_raw, "U": U,
               "dh_s": dh_s, "w": w, "power": m * w, "p_out": p_out, "T_out": out["T"], "h_out": out["h"], "state_out": out,
               "surge": mp["surge"], "surge_margin": mp["surge_margin"], "low_margin": mp["low_margin"],
               "surge_sandia": mp["surge_sandia"], "choke": mp["choke"], "overload": mp["overload"], "outside": mp["outside"],
               "valid": valid, "N": N, "N_ratio": r}
        if eye:
            res.update(eye_check(st_in, m, self.D, U))
        return res

    def speed_for(self, st_in, m, p_out, r_lo=0.4, r_hi=1.5):
        """Speed (rpm) at which the stage delivers the outlet pressure p_out for the inlet state and mass flow m. The outlet
        pressure rises with speed, so the root is found by bisection; the map flags of the result say whether it is usable."""
        f = lambda N: self.operate(st_in, m, N, eye=False)["p_out"] - p_out
        a, b = r_lo * self.N_des, r_hi * self.N_des
        if f(a) > 0.0 or f(b) < 0.0:
            raise ValueError("outlet pressure not reachable within the speed range searched")
        return brentq(f, a, b, xtol=1e-3, rtol=1e-10)


class Recompressor:
    """Two stages in series on one shaft: same speed, different diameters. The interstage pressure follows from the
    design point; at part load it is found by the stages themselves (stage 2 takes the outlet state of stage 1)."""

    def __init__(self, st_in, p_out, m, h_out):
        """Size for the design point: inlet state, outlet pressure, mass flow and the design outlet enthalpy (J/kg).
        The stage efficiency is chosen so that the two stages together reach h_out (the single-stage design efficiency
        of the cycle model cannot be used per stage: the second stage compresses a state warmed by the first)."""
        self.m_des, self.p_out_des = m, p_out

        def design(eta_s):
            def stage2_p(p_mid):
                dh1 = PropsSI("H", "P", p_mid, "S", st_in["s"], FLUID) - st_in["h"]
                U1 = np.sqrt(dh1 / PSI_DES)
                D1 = np.sqrt(m / (PHI_DES * st_in["rho"] * U1))
                w_ang = 2.0 * U1 / D1
                mid = state_hp(st_in["h"] + dh1 / eta_s, p_mid)
                D2 = (2.0 * m / (PHI_DES * mid["rho"] * w_ang)) ** (1.0 / 3.0)
                U2 = 0.5 * w_ang * D2
                dh2 = PSI_DES * U2 ** 2
                p2 = PropsSI("P", "H", mid["h"] + dh2, "S", mid["s"], FLUID)
                return p2, D1, D2, w_ang, mid, dh2
            p_mid = brentq(lambda p: stage2_p(p)[0] - p_out, st_in["p"] * 1.001, p_out * 0.999, rtol=1e-12)
            p2, D1, D2, w_ang, mid, dh2 = stage2_p(p_mid)
            return p_mid, D1, D2, w_ang, mid["h"] + dh2 / eta_s

        eta_s = brentq(lambda e: design(e)[4] - h_out, 0.6, 0.98, xtol=1e-12)
        p_mid, D1, D2, w_ang, _ = design(eta_s)
        N_des = w_ang * 60.0 / (2.0 * np.pi)
        self.stages = [CompressorStage(D1, N_des, eta_s), CompressorStage(D2, N_des, eta_s)]
        self.N_des, self.eta_stage, self.p_mid_des = N_des, eta_s, p_mid

    def operate(self, st_in, m, N, eye=True):
        """Both stages in series. 'eta' is the overall isentropic efficiency, (h_s(p_out, s_in) - h_in) / w, the definition of
        the cycle model; 'eta_stage_sum' is the old (sum of stage heads) / work, which exceeds it because of reheat.
        Surge margin and flags: the worse of the two stages; the eye check applies to stage 1 (the inlet)."""
        a = self.stages[0].operate(st_in, m, N, eye=eye)
        b = self.stages[1].operate(a["state_out"], m, N, eye=False)
        w = a["w"] + b["w"]
        valid = a["valid"] and b["valid"]
        if valid and w > 0.0:
            dh_s_tot = PropsSI("H", "P", b["p_out"], "S", st_in["s"], FLUID) - st_in["h"]
            eta = dh_s_tot / w
        else:
            dh_s_tot, eta = 0.0, ETA_MIN
        out = {"p_mid": a["p_out"], "p_out": b["p_out"], "T_out": b["T_out"], "h_out": b["h_out"], "state_out": b["state_out"],
               "w": w, "power": a["power"] + b["power"], "eta": eta, "dh_s": dh_s_tot,
               "eta_stage_sum": (a["dh_s"] + b["dh_s"]) / max(w, 1e-9), "phi": (a["phi"], b["phi"]),
               "surge": a["surge"] or b["surge"], "surge_margin": min(a["surge_margin"], b["surge_margin"]),
               "low_margin": a["low_margin"] or b["low_margin"], "surge_sandia": a["surge_sandia"] or b["surge_sandia"],
               "choke": a["choke"] or b["choke"], "overload": a["overload"] or b["overload"],
               "outside": a["outside"] or b["outside"], "valid": valid, "N": N, "N_ratio": N / self.N_des, "stage": (a, b)}
        for k in ("c_eye", "W_eye", "p_eye", "p_min", "margin_p_eye", "margin_p_min", "two_phase_risk"):
            if k in a:
                out[k] = a[k]
        return out

    def speed_for(self, st_in, m, p_out, r_lo=0.4, r_hi=1.5):
        f = lambda N: self.operate(st_in, m, N, eye=False)["p_out"] - p_out
        a, b = r_lo * self.N_des, r_hi * self.N_des
        if f(a) > 0.0 or f(b) < 0.0:
            raise ValueError("outlet pressure not reachable within the speed range searched")
        return brentq(f, a, b, xtol=1e-3, rtol=1e-10)
