"""Checks of the off-design gas-heater model (20 fixed segments, UA per segment from the resistance shares).

A  Design: the segmented model must return the design duty, stack temperature, T7, minimum dT and CO2 pressure drop.
B  Gas flow x factor (gas temperature, CO2 inlet and CO2 flow kept): segmented model clean and fouled, against the lumped model
   with a fixed UA and with a UA that follows the gas flow (90 % gas-side resistance, the earlier placeholder).
C  Gas inlet temperature, flows kept: T7 without and with the bypass damper that holds T7 at its design value; bypass fraction
   and the tube-wall temperature at the hot end.
D  CO2 flow x factor at the design gas: T7, CO2 pressure drop, segmented against the lumped fixed-UA model.
E  Property correction of the gas-side coefficient (k Pr^(1/3) mu^-0.681): its effect on T7 at low gas flow and at hot and cold gas.
F  Dynamic model (thermal inertia of tubes, fins and CO2 hold-up): design reproduction, its steady state against the steady
   model off-design, segment time constants, and the response of T7 to steps in gas temperature and gas flow.
Temperature crosses in the steady model are reported as warnings.
Output: tables/heater_checks.csv, tables/heater_dynamic_steps.csv, figures/heater_checks.png, figures/heater_dynamic.png.
Run from the repository folder:  python "Simple Recompression - Off-Design/scripts/Gas Heater/check_heater.py" """
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                                  # scripts/: design_point.py, ua_scaling.py

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import design_point as dp
import heater as ht
from ua_scaling import ua_ratio

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.unicode_minus": False})
BLUE, ORANGE, AQUA, GREY, DARK = "#2a78d6", "#eb6834", "#1baf7a", "#888888", "#0f3f7d"
K = dp.K
warnings.simplefilter("always", RuntimeWarning)                       # show every temperature-cross warning
RSHARE_GAS_OLD = 0.9                                                  # earlier placeholder of the lumped model
T7_DES = dp.T7

res, hs, x = dp.load_design()
H = dp.heater_design(res, hs)
st6, st7 = res["states"][6], res["states"][7]
m_c, m_g, T_in = H["m_co2"], H["m_gas"], H["T_gas_in"]
tr = ht.GasTransport(dp.EAF["X"])
sh_clean = ht.load_shares(dp.TABLES / "heater_resistance_shares.csv")
sh_foul = ht.load_shares(dp.TABLES / "heater_resistance_shares_fouled.csv")
mk = lambda sh, t=tr: ht.SegmentedHeater(hs, st6, st7["p"], m_c, m_g, sh, dp.GAS, transport=t)
seg, segF, segN = mk(sh_clean), mk(sh_foul), mk(sh_clean, None)
print(f"Design point: CO2 {m_c:.2f} kg/s, gas {m_g:.2f} kg/s at {T_in - K:.2f} C, UA {seg.UA_cycle_total / 1e6:.4f} MW/K (cycle definition), {seg.UA_total_des / 1e6:.4f} MW/K with the log-mean segments of the model, {seg.N} segments")
rows = []


def old(UAscale, rg=1.0, rc=1.0, Tg=T_in):
    UA = H["UA"] * (ua_ratio(rg, rc, rshare_hot=1.0 - RSHARE_GAS_OLD) if UAscale else 1.0)
    return ht.solve(UA, dp.GAS, Tg, m_g * rg, st6, m_c * rc, H["dp"])


print("\nA. Design check")
for tag, m in (("clean", seg), ("fouled", segF), ("clean, no property correction", segN)):
    r = m.solve(T_in, m_g, st6, m_c)
    print(f"  {tag}: duty {r['Q'] / 1e6:.4f} MW (design {H['Q'] / 1e6:.4f}), stack {r['T_stack'] - K:.3f} C ({H['T_gas_out'] - K:.3f}), "
          f"T7 {r['T7'] - K:.3f} C ({H['T7'] - K:.3f}), min dT {r['min_dT']:.3f} K ({H['min_dT']:.3f}), "
          f"dp {r['dp'] / 1e3:.1f} kPa ({(st6['p'] - st7['p']) / 1e3:.1f}), wall {r['T_wall_max'] - K:.1f} C")
r0 = seg.solve(T_in, m_g, st6, m_c)
rows.append({"case": "A design", "Q (MW)": r0["Q"] / 1e6, "T7 (C)": r0["T7"] - K, "T stack (C)": r0["T_stack"] - K, "min dT (K)": r0["min_dT"]})

print("\nB. Gas flow x factor (gas temperature, CO2 flow fixed)")
bf = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2)
B = []
for f in bf:
    a, b = seg.solve(T_in, m_g * f, st6, m_c), segF.solve(T_in, m_g * f, st6, m_c)
    c, d = old(False, f), old(True, f)
    B.append({"case": "B gas flow", "factor": f, "clean T7 (C)": a["T7"] - K, "clean min dT (K)": a["min_dT"], "clean Q (MW)": a["Q"] / 1e6,
              "fouled T7 (C)": b["T7"] - K, "fouled min dT (K)": b["min_dT"], "fouled Q (MW)": b["Q"] / 1e6,
              "lumped fixed UA T7 (C)": c["T_co2_out"] - K, "lumped fixed UA min dT (K)": c["min_dT"],
              "lumped scaled UA T7 (C)": d["T_co2_out"] - K, "lumped scaled UA min dT (K)": d["min_dT"],
              "clean stack (C)": a["T_stack"] - K, "clean UA (MW/K)": a["UA_total"] / 1e6})
    print(f"  gas {f:.1f}: clean T7 {a['T7'] - K:5.1f} C, dT {a['min_dT']:5.1f} K, Q {a['Q'] / 1e6:5.2f} MW | fouled T7 {b['T7'] - K:5.1f} C, "
          f"dT {b['min_dT']:5.1f} K | lumped fixed {c['T_co2_out'] - K:5.1f} C ({c['min_dT']:4.1f} K), scaled {d['T_co2_out'] - K:5.1f} C ({d['min_dT']:4.1f} K) "
          f"| UA {a['UA_total'] / seg.UA_total_des:.3f} of design")
rows += B
Bd = pd.DataFrame(B)

print("\nC. Gas inlet temperature (flows kept): T7 free and with the bypass damper holding T7 at design")
C = []
for Tc_ in (535, 585, 635, 685, 735, 785, 835, 885, 935):
    Tg = Tc_ + K
    a = seg.solve(Tg, m_g, st6, m_c)
    try:
        bp, rb = seg.bypass_for_T7(T7_DES, Tg, m_g, st6, m_c)
    except ValueError as err:
        print(f"    bypass at {Tc_} C failed: {err}")
        bp, rb = np.nan, a
    C.append({"case": "C gas T", "T gas (C)": Tc_, "T7 (C)": a["T7"] - K, "Q (MW)": a["Q"] / 1e6, "T stack (C)": a["T_stack"] - K,
              "min dT (K)": a["min_dT"], "wall max (C)": a["T_wall_max"] - K, "bypass for T7 design": bp, "T7 with bypass (C)": rb["T7"] - K,
              "Q with bypass (MW)": rb["Q"] / 1e6, "stack with bypass (C)": rb["T_stack"] - K, "wall with bypass (C)": rb["T_wall_max"] - K})
    print(f"  gas {Tc_} C: T7 {a['T7'] - K:5.1f} C, Q {a['Q'] / 1e6:5.2f} MW, stack {a['T_stack'] - K:5.1f} C, wall {a['T_wall_max'] - K:5.1f} C | "
          f"bypass {bp * 100:5.1f} % -> Q {rb['Q'] / 1e6:5.2f} MW, stack {rb['T_stack'] - K:5.1f} C, wall {rb['T_wall_max'] - K:5.1f} C")
rows += C
Cd = pd.DataFrame(C)

print("\nD. CO2 flow x factor (design gas)")
D = []
for f in (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2):
    a, c = seg.solve(T_in, m_g, st6, m_c * f), old(False, 1.0, f)
    D.append({"case": "D CO2 flow", "factor": f, "T7 (C)": a["T7"] - K, "Q (MW)": a["Q"] / 1e6, "dp (kPa)": a["dp"] / 1e3, "min dT (K)": a["min_dT"],
              "lumped T7 (C)": c["T_co2_out"] - K, "UA (MW/K)": a["UA_total"] / 1e6})
    print(f"  CO2 {f:.1f}: T7 {a['T7'] - K:5.1f} C (lumped {c['T_co2_out'] - K:5.1f}), Q {a['Q'] / 1e6:5.2f} MW, dp {a['dp'] / 1e3:6.1f} kPa "
          f"({a['dp'] / st6['p'] * 100:.2f} % of inlet), dT {a['min_dT']:5.1f} K")
rows += D
Dd = pd.DataFrame(D)

print("\nE. Effect of the property correction of the gas-side coefficient on T7 (K)")
for Tc_, f in ((585, 1.0), (685, 0.6), (885, 1.0), (885, 0.6)):
    a, b = seg.solve(Tc_ + K, m_g * f, st6, m_c), segN.solve(Tc_ + K, m_g * f, st6, m_c)
    print(f"  gas {Tc_} C, flow {f:.1f}: with {a['T7'] - K:.2f} C, without {b['T7'] - K:.2f} C, difference {a['T7'] - b['T7']:+.2f} K, "
          f"UA ratio {a['UA_total'] / b['UA_total']:.3f}")
    rows.append({"case": "E property correction", "T gas (C)": Tc_, "factor": f, "T7 with (C)": a["T7"] - K, "T7 without (C)": b["T7"] - K})

print("\nF. Dynamic model (thermal inertia)")
dyn = ht.DynamicHeater(seg, sh_clean)
o = dyn.evaluate(dyn.Tm_design, T_in, m_g, st6, m_c)
tau = dyn.time_constants()
print(f"  heat capacity {dyn.C.sum() / 1e6:.1f} MJ/K (metal and CO2 hold-up), calibration factor k {dyn.k.min():.3f}-{dyn.k.max():.3f}, "
      f"segment time constants {tau.min():.1f}-{tau.max():.1f} s")
print(f"  design: T7 {o['T7'] - K:.3f} C ({H['T7'] - K:.3f}), stack {o['T_stack'] - K:.3f} C, Q gas/CO2 {o['Q_gas'] / 1e6:.4f}/"
      f"{o['Q_co2'] / 1e6:.4f} MW, max |dTm/dt| {abs(o['dTm_dt']).max():.2e} K/s")
rows.append({"case": "F dynamic design", "T7 (C)": o["T7"] - K, "Q (MW)": o["Q_co2"] / 1e6, "T stack (C)": o["T_stack"] - K})
for Tc_, f in ((585, 1.0), (685, 0.6), (685, 1.2), (885, 1.0)):
    a = seg.solve(Tc_ + K, m_g * f, st6, m_c, warm_start=False)
    b = dyn.steady(Tc_ + K, m_g * f, st6, m_c)
    print(f"  steady state, gas {Tc_} C x{f:.1f}: steady model T7 {a['T7'] - K:.2f} C, dynamic model {b['T7'] - K:.2f} C "
          f"(difference {b['T7'] - a['T7']:+.2f} K), Q {a['Q'] / 1e6:.3f} / {b['Q_co2'] / 1e6:.3f} MW")
    rows.append({"case": "F dynamic steady", "T gas (C)": Tc_, "factor": f, "T7 steady model (C)": a["T7"] - K,
                 "T7 dynamic model (C)": b["T7"] - K})
t = np.arange(0.0, 900.1, 10.0)
steps = {"gas +200 K": lambda tt: {"T_gas_in": T_in + (200.0 if tt >= 60 else 0.0), "m_gas": m_g, "co2_in": st6, "m_co2": m_c},
         "gas -150 K": lambda tt: {"T_gas_in": T_in - (150.0 if tt >= 60 else 0.0), "m_gas": m_g, "co2_in": st6, "m_co2": m_c},
         "gas flow x0.5": lambda tt: {"T_gas_in": T_in, "m_gas": m_g * (0.5 if tt >= 60 else 1.0), "co2_in": st6, "m_co2": m_c}}
F = {}
for name, u in steps.items():
    df = dyn.simulate(t, u)
    u1 = u(t[-1])
    T7_end = dyn.steady(u1["T_gas_in"], u1["m_gas"], st6, m_c)["T7"]
    dT = T7_end - o["T7"]
    after = df[df["t (s)"] >= 60]
    t63 = after.loc[(after["T7 (K)"] - o["T7"]) / dT >= 0.632, "t (s)"]
    t95 = after.loc[(after["T7 (K)"] - o["T7"]) / dT >= 0.95, "t (s)"]
    t63 = (t63.iloc[0] - 60) if len(t63) else np.nan
    t95 = (t95.iloc[0] - 60) if len(t95) else np.nan
    print(f"  step {name}: T7 {o['T7'] - K:.1f} -> {T7_end - K:.1f} C; 63 % after {t63:.0f} s, 95 % after {t95:.0f} s; "
          f"hottest metal {df['Tm_max (K)'].max() - K:.1f} C")
    rows.append({"case": "F dynamic step", "step": name, "T7 end (C)": T7_end - K, "t63 (s)": t63, "t95 (s)": t95})
    F[name] = df.assign(step=name, T7_quasi_steady=np.where(df["t (s)"] >= 60, T7_end, o["T7"]))
dF = pd.concat(F.values())
dF.to_csv(dp.TABLES / "heater_dynamic_steps.csv", index=False)
fig2, ax2 = plt.subplots(1, 3, figsize=(16, 4.8))
for a_, (name, df) in zip(ax2, F.items()):
    a_.plot(df["t (s)"], df["T7 (K)"] - K, "-", color=BLUE, label="dynamic (thermal inertia)")
    a_.plot(df["t (s)"], df["T7_quasi_steady"] - K, "--", color=GREY, label="quasi-steady")
    a_.plot(df["t (s)"], df["Tm_max (K)"] - K, "-", color=ORANGE, label="hottest segment metal")
    a_.set_xlabel("time (s)"); a_.set_ylabel("temperature (°C)"); a_.set_title(f"Step at 60 s: {name}")
    a_.grid(alpha=0.3); a_.legend(frameon=False, fontsize=9)
fig2.tight_layout()
fig2.savefig(dp.FIGURES / "heater_dynamic.png", dpi=200)

pd.DataFrame(rows).to_csv(dp.TABLES / "heater_checks.csv", index=False)

fig, ax = plt.subplots(2, 4, figsize=(22, 9.5))
a_ = ax[0, 0]
a_.plot(Bd["factor"], Bd["clean T7 (C)"], "o-", color=BLUE, label="segmented, clean")
a_.plot(Bd["factor"], Bd["fouled T7 (C)"], "o--", color=DARK, label="segmented, fouled")
a_.plot(Bd["factor"], Bd["lumped fixed UA T7 (C)"], "s:", color=GREY, label="lumped, fixed UA")
a_.plot(Bd["factor"], Bd["lumped scaled UA T7 (C)"], "^:", color=ORANGE, label="lumped, UA follows gas (90 %)")
a_.set_xlabel("gas flow / design"); a_.set_ylabel("T7 (°C)"); a_.set_title("(a) T7 against gas flow"); a_.legend(frameon=False, fontsize=9); a_.grid(alpha=0.3)
a_ = ax[0, 1]
a_.plot(Bd["factor"], Bd["clean min dT (K)"], "o-", color=BLUE, label="segmented, clean")
a_.plot(Bd["factor"], Bd["fouled min dT (K)"], "o--", color=DARK, label="segmented, fouled")
a_.plot(Bd["factor"], Bd["lumped fixed UA min dT (K)"], "s:", color=GREY, label="lumped, fixed UA")
a_.plot(Bd["factor"], Bd["lumped scaled UA min dT (K)"], "^:", color=ORANGE, label="lumped, UA follows gas (90 %)")
a_.set_xlabel("gas flow / design"); a_.set_ylabel("minimum temperature difference (K)"); a_.set_title("(b) The 20 K pinch becomes a result")
a_.legend(frameon=False, fontsize=9); a_.grid(alpha=0.3)
a_ = ax[0, 2]
a_.plot(Cd["T gas (C)"], Cd["T7 (C)"], "o-", color=BLUE, label="no bypass")
a_.plot(Cd["T gas (C)"], Cd["T7 with bypass (C)"], "o-", color=ORANGE, label="bypass holds T7")
a_.axhline(T7_DES - K, color=GREY, lw=0.8, ls="--")
a_.set_xlabel("gas inlet temperature (°C)"); a_.set_ylabel("T7 (°C)"); a_.set_title("(c) T7 against gas temperature")
a_.legend(frameon=False, fontsize=9); a_.grid(alpha=0.3)
a_ = ax[1, 0]
a_.plot(Cd["T gas (C)"], Cd["bypass for T7 design"] * 100, "o-", color=ORANGE)
a_.set_xlabel("gas inlet temperature (°C)"); a_.set_ylabel("gas bypass needed to hold T7 (%)"); a_.set_title("(d) Bypass damper opening"); a_.grid(alpha=0.3)
a_ = ax[1, 1]
a_.plot(Cd["T gas (C)"], Cd["wall max (C)"], "o-", color=BLUE, label="no bypass")
a_.plot(Cd["T gas (C)"], Cd["wall with bypass (C)"], "o-", color=ORANGE, label="bypass holds T7")
a_.set_xlabel("gas inlet temperature (°C)"); a_.set_ylabel("hottest tube wall (°C)"); a_.set_title("(e) Tube-wall temperature at the hot end")
a_.legend(frameon=False, fontsize=9); a_.grid(alpha=0.3)
a_ = ax[0, 3]
a_.plot(Dd["factor"], Dd["T7 (C)"], "o-", color=BLUE, label="segmented")
a_.plot(Dd["factor"], Dd["lumped T7 (C)"], "s:", color=GREY, label="lumped, fixed UA")
a_.set_xlabel("CO$_2$ flow / design"); a_.set_ylabel("T7 (°C)"); a_.set_title("(f) T7 against CO$_2$ flow")
a_.legend(frameon=False, fontsize=9); a_.grid(alpha=0.3)
a_ = ax[1, 2]
a_.plot(Dd["factor"], Dd["dp (kPa)"], "o-", color=ORANGE)
a_.set_xlabel("CO$_2$ flow / design"); a_.set_ylabel("CO$_2$ pressure drop (kPa)"); a_.set_title("(g) CO$_2$-side pressure drop"); a_.grid(alpha=0.3)
a_ = ax[1, 3]
a_.plot(Bd["factor"], Bd["clean UA (MW/K)"], "o-", color=BLUE)
a_.axhline(seg.UA_total_des / 1e6, color=GREY, lw=0.8, ls="--")
a_.set_xlabel("gas flow / design"); a_.set_ylabel("heater UA (MW/K)"); a_.set_title("(h) UA follows the gas flow (dashed: design)"); a_.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(dp.FIGURES / "heater_checks.png", dpi=200)
print(f"\nSaved: {dp.TABLES / 'heater_checks.csv'}, {dp.TABLES / 'heater_dynamic_steps.csv'}, {dp.FIGURES / 'heater_checks.png'} "
      f"and {dp.FIGURES / 'heater_dynamic.png'}")
