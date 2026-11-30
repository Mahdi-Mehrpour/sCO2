"""Pseudo-critical (Widom) line of CO2 and the position of the compressor inlet on it.

The pseudo-critical temperature T_pc(p) is the temperature at which the isobaric specific heat capacity cp
of CO2 has its maximum, for each pressure above the critical pressure. The compressor inlet of the cycle
(state 1, T1 = 32 C, p1 = 7.7 MPa) is kept close to it because CO2 is dense and liquid-like there, so the
compressor work is small.

Run from the repository folder:
  python scripts/run_widom_line.py               main compressor inlet, state 1 (T1 = 32 C, p1 = 7.7 MPa)
  python scripts/run_widom_line.py --state 2     main compressor outlet, state 2 (69 C, 25 MPa)
  python scripts/run_widom_line.py --p 8.3       state 1 at another pressure (MPa), same T1 = 32 C; any --state 1 run only
  python scripts/run_widom_line.py --state 10    recompressor inlet, state 10 (79 C, 7.78 MPa; the cooler inlet)
Output (folder Simple-Recompression):  simple_widom_line.png / _state2.png / _state10.png / _p8.3MPa.png and the matching .csv

Left: pressure-temperature map with the saturation line, the critical point, the pseudo-critical line, the
compressor inlet and the cooler path (state 10 -> state 1). Right: cp and density against temperature at p1,
with the cp peak and the compressor inlet marked."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from CoolProp.CoolProp import PropsSI

plt.rcParams.update({"font.family": "serif",           # Times New Roman for all figure text
                     "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.unicode_minus": False})
K = 273.15
FLUID = "CO2"
BLUE, ORANGE, AQUA, GREY, RED = "#2a78d6", "#eb6834", "#1baf7a", "#888888", "#e34948"

# design point of the simple recompression cycle (state table, x = 0.270)
T1_C, P1 = 32.0, 7.7e6                    # state 1: compressor inlet
T2_C, P2 = 69.4, 25.0e6                   # state 2: main compressor outlet
T10_C, P10 = 79.4, 7.778e6                # state 10: LTR hot outlet = cooler inlet
STATE = sys.argv[sys.argv.index("--state") + 1] if "--state" in sys.argv else "1"
if STATE not in ("1", "2", "10"):
    raise SystemExit("--state must be 1, 2 or 10")
SUF = {"1": "", "2": "_state2", "10": "_state10"}[STATE]
if "--p" in sys.argv:                                     # state 1 at a different pressure (MPa)
    if STATE != "1":
        raise SystemExit("--p can only be used for state 1")
    P1 = float(sys.argv[sys.argv.index("--p") + 1]) * 1e6
    SUF = f"_p{P1 / 1e6:g}MPa"
OUT = Path("Simple-Recompression")
OUT.mkdir(parents=True, exist_ok=True)

TC, PC = PropsSI("Tcrit", FLUID), PropsSI("pcrit", FLUID)


def cp(T, p):
    return PropsSI("C", "T", T, "P", p, FLUID)


def t_pseudo(p):
    """Temperature (K) of the maximum of cp at pressure p (Pa), p > pcrit: coarse grid, then a fine grid."""
    T = np.arange(TC - 8.0, TC + 95.0, 0.1)
    c = np.array([cp(t, p) for t in T])
    k = int(np.argmax(c))
    Tf = np.arange(T[max(k - 1, 0)], T[min(k + 1, len(T) - 1)], 0.005)
    cf = np.array([cp(t, p) for t in Tf])
    return float(Tf[int(np.argmax(cf))]), float(cf.max())


# --- pseudo-critical line, saturation line --------------------------------------------------------------
P_TOP = 26.0e6 if STATE == "2" else 12.0e6
p_line = np.concatenate([[PC * 1.0015, PC * 1.003, PC * 1.006], np.linspace(7.45e6, P_TOP, 60)])
tpc, cpmax = zip(*[t_pseudo(p) for p in p_line])
tpc, cpmax = np.array(tpc), np.array(cpmax)
T_sat = np.linspace(TC - 20.0, TC - 0.02, 60)
p_sat = np.array([PropsSI("P", "T", t, "Q", 0, FLUID) for t in T_sat])

# --- position of the selected state ------------------------------------------------------------------------
if STATE == "1":
    TS_C, PS, NAME, SHORT = T1_C, P1, "compressor inlet, state 1", "state 1"
elif STATE == "2":
    TS_C, PS, NAME, SHORT = T2_C, P2, "main compressor outlet, state 2", "state 2"
else:
    TS_C, PS, NAME, SHORT = T10_C, P10, "recompressor inlet, state 10", "state 10"
TS = TS_C + K
tpcs, cpmaxs = t_pseudo(PS)
cps, rhos = cp(TS, PS), PropsSI("D", "T", TS, "P", PS, FLUID)
rho_pc = PropsSI("D", "T", tpcs, "P", PS, FLUID)
print(f"Critical point: {TC - K:.2f} C, {PC / 1e6:.3f} MPa")
print(f"{NAME.capitalize()}: {TS_C:.1f} C, {PS / 1e6:.3f} MPa -> {TS - TC:.2f} K above the critical temperature, "
      f"{(PS - PC) / 1e6:.3f} MPa ({(PS / PC - 1) * 100:.1f} %) above the critical pressure")
side = "below" if TS < tpcs else "above"
print(f"Pseudo-critical temperature at {PS / 1e6:.3f} MPa: {tpcs - K:.2f} C (cp peak {cpmaxs / 1e3:.1f} kJ/kg.K); "
      f"{SHORT} is {abs(tpcs - TS):.2f} K {side} it")
print(f"At {SHORT}: cp = {cps / 1e3:.2f} kJ/kg.K ({cps / cpmaxs * 100:.0f} % of the peak), density {rhos:.0f} kg/m3 "
      f"(at the cp peak: {rho_pc:.0f} kg/m3)")

pd.DataFrame({"p (MPa)": p_line / 1e6, "Pseudo-critical temperature (C)": tpc - K,
              "cp at the peak (kJ/kg.K)": cpmax / 1e3}).round(4).to_csv(
    OUT / f"simple_widom_line{SUF}.csv", index=False, encoding="utf-8-sig")

# --- figure ---------------------------------------------------------------------------------------------------
fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.0, 5.0))
ax.plot(T_sat - K, p_sat / 1e6, color="black", lw=1.4, label="saturation line")
ax.plot(tpc - K, p_line / 1e6, color=ORANGE, lw=2.2, label="pseudo-critical (Widom) line: maximum of cp")
ax.plot(TC - K, PC / 1e6, marker="*", ms=14, color="black", ls="none", label=f"critical point ({TC - K:.2f} C, {PC / 1e6:.2f} MPa)")
X_MAX = {"1": 62.0, "2": 95.0, "10": 90.0}[STATE]
if STATE == "1":                                          # state 10 is off the plot: draw the cooler arrow from the edge
    ax.annotate("", xy=(T1_C, P1 / 1e6), xytext=(X_MAX - 1.0, P1 / 1e6 + 0.07), arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.6))
    ax.annotate(f"cooler: state 10 ({T10_C:.0f} C) to state 1", (0.5 * (T1_C + X_MAX), P1 / 1e6 + 0.04), xytext=(0, 8),
                textcoords="offset points", fontsize=9, color=BLUE, ha="center")
elif STATE == "2":                                        # the main compressor: state 1 -> state 2
    ax.annotate("", xy=(T2_C, P2 / 1e6), xytext=(T1_C, P1 / 1e6), arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.6))
    ax.plot([T1_C], [P1 / 1e6], marker="o", ms=7, mfc="white", mec=BLUE, ls="none", zorder=4, label="state 1 (compressor inlet)")
    ax.annotate("main compressor: state 1 to state 2", (0.5 * (T1_C + T2_C), 0.5 * (P1 + P2) / 1e6), xytext=(8, -4),
                textcoords="offset points", fontsize=9, color=BLUE, ha="left", va="top")
else:                                                     # both states on the plot
    ax.annotate("", xy=(T1_C, P1 / 1e6), xytext=(T10_C, P10 / 1e6), arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.6))
    ax.plot([T1_C], [P1 / 1e6], marker="o", ms=7, mfc="white", mec=BLUE, ls="none", zorder=4, label="state 1 (compressor inlet)")
    ax.annotate("cooler: state 10 to state 1", (0.5 * (T1_C + T10_C), 0.5 * (P1 + P10) / 1e6), xytext=(0, 8),
                textcoords="offset points", fontsize=9, color=BLUE, ha="center")
ax.plot([TS_C], [PS / 1e6], marker="o", ms=10, color=BLUE, mec="black", ls="none", zorder=5,
        label=f"{NAME} ({TS_C:.0f} C, {PS / 1e6:.2f} MPa)")
ax.annotate(f"{SHORT} is {TS - TC:.1f} K above Tcrit\nand {(PS - PC) / 1e6:.2f} MPa above pcrit",
            (TS_C, PS / 1e6), xytext={"1": (22, -44), "2": (-40, -46), "10": (-30, -50)}[STATE], textcoords="offset points",
            fontsize=9, ha="left" if STATE == "1" else "right", arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
ax.axhline(PS / 1e6, color=GREY, lw=0.8, ls=":")
ax.set_xlim(TC - K - 7, X_MAX)
ax.set_ylim(PropsSI("P", "T", TC - 7.0, "Q", 0, FLUID) / 1e6 * 0.97, 27.0 if STATE == "2" else 11.0)
ax.set_xlabel("Temperature (C)")
ax.set_ylabel("Pressure (MPa)")
ax.grid(True, color="#dddddd", lw=0.6)
ax.legend(frameon=False, fontsize=8.5, loc="lower right" if STATE == "2" else "upper left")
ax.text(0.60 if STATE != "2" else 0.70, 0.80 if STATE != "2" else 0.38, "liquid-like side: left of the line\ngas-like side: right of the line", transform=ax.transAxes,
        fontsize=9, color=GREY, ha="left", va="top")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)

Tg = np.arange(30.0 + K if STATE == "1" else TC - 8.0, 40.0 + K if STATE == "1" else TC + 95.0, 0.1)   # state 1: 30 to 40 C
c_p = np.array([cp(t, PS) for t in Tg]) / 1e3
r_p = np.array([PropsSI("D", "T", t, "P", PS, FLUID) for t in Tg])
bx2 = bx.twinx()
bx.plot(Tg - K, c_p, color=ORANGE, lw=2, label=f"cp at {PS / 1e6:.2f} MPa (left axis)")
bx2.plot(Tg - K, r_p, color=AQUA, lw=1.8, ls="--", label=f"density at {PS / 1e6:.2f} MPa (right axis)")
bx.axvline(tpcs - K, color=ORANGE, lw=0.9, ls=":")
vc = bx.axvline(TC - K, color="black", lw=1.3, ls="--", label=f"critical temperature ({TC - K:.2f} C)")
bx.axvline(TS_C, color=BLUE, lw=1.4, ls="--")
bx.plot([TS_C], [cps / 1e3], marker="o", ms=9, color=BLUE, mec="black", ls="none", zorder=5)
bx.annotate(f"{SHORT}: {TS_C:.0f} C, {PS / 1e6:.2f} MPa\ncp = {cps / cpmaxs * 100:.0f} % of the peak,\ndensity {rhos:.0f} kg/m3",
            (TS_C, cps / 1e3), xytext={"1": (0.56, 0.47), "2": (0.50, 0.14), "10": (0.61, 0.45)}[STATE], textcoords="axes fraction",
            fontsize=9, ha="left", va="center", bbox=dict(fc="white", ec="none", alpha=0.9, pad=2),
            arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
bx.annotate(f"cp peak at {tpcs - K:.1f} C", (tpcs - K, cpmaxs / 1e3), xytext=(-8 if STATE == "2" else 10, -2),
            textcoords="offset points", fontsize=9, color=ORANGE, va="top", ha="right" if STATE == "2" else "left")
if STATE == "1":                                          # headroom above the cp peak for the legend
    bx.set_ylim(bx.get_ylim()[0], float(c_p.max()) * 1.32)
    bx.set_xlim(30.0, 40.0)
bx.set_xlabel("Temperature (C)")
bx.set_ylabel("Specific heat capacity cp (kJ/kg.K)")
bx2.set_ylabel("Density (kg/m3)")
bx.grid(True, color="#dddddd", lw=0.6)
bx.legend(handles=bx.get_lines()[:1] + bx2.get_lines() + [vc], frameon=False, fontsize=8.5, loc="upper right")
for a in (bx, bx2):
    a.spines["top"].set_visible(False)
fig.suptitle(f"CO2: pseudo-critical (Widom) line and the {NAME} of the cycle", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / f"simple_widom_line{SUF}.png", dpi=170)
plt.close(fig)
print(f"Saved in '{OUT}': simple_widom_line{SUF}.png, simple_widom_line{SUF}.csv")
