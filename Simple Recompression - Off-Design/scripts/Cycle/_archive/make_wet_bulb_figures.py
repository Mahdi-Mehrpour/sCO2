"""Final wet-bulb figures and tables from the stored run results (no solving, runs in seconds).

Three figures and three tables, each with its own name:
  wet_bulb_cold        wet-bulb 5-20 C : fan speed holds T1 = 32 C, compared with no control
  wet_bulb_warm        wet-bulb 20-30 C: inventory (p1) holds p2 = 25 MPa with the cooler at normal capacity, compared with
                         - no control (p1 = 7.7 MPa, cooler at normal capacity, T1 floats)
                         - ideal reference (T1 held at 32 C, p1 unchanged: the design values, i.e. what unlimited cooling would give)
  wet_bulb_full_range  wet-bulb 5-30 C : the whole range with both controllers
Inputs (written by run_sweeps.py and run_inventory.py):
  tables/cycle_sweep_wet_bulb.csv                          strategies 'fixed' (no control) and 'fan only (T1 held)'
  tables/cycle_inventory_holdm_warm_fan1_holdp2.csv        inventory controller, cooler at normal capacity
Outputs: tables/wet_bulb_{cold,warm,full_range}.csv and figures/wet_bulb_{cold,warm,full_range}.png
Run from the repository folder:
  python "Simple Recompression - Off-Design/scripts/Cycle/make_wet_bulb_figures.py" """
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import design_point as dp

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.unicode_minus": False})
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#888888"
FAN, NOCTL = "fan only (T1 held)", "fixed"
ALIAS = {"T7+T1+p2 held (fan)": FAN}
P1_DES = 7.7
COLS = ["T_wb (C)", "controller", "p1 (MPa)", "T1 (C)", "T7 (C)", "m (kg/s)", "p2 (MPa)", "x_rc", "fan air flow / design",
        "W_aux (kW)", "W_net after aux (MW)", "eta (%)"]


def load():
    s = pd.read_csv(dp.TABLES / "cycle_sweep_wet_bulb.csv")
    s["strategy"] = s["strategy"].replace(ALIAS)
    s = s[s["converged"].astype(bool)]
    rows = []
    for _, r in s.iterrows():
        if r["strategy"] == NOCTL:
            ctrl, fan = "no control", 1.0
        elif r["strategy"] == FAN:
            ctrl, fan = "fan speed", r["r_cool"]
        else:
            continue
        rows.append({"T_wb (C)": r["x"], "controller": ctrl, "p1 (MPa)": P1_DES, "T1 (C)": r["T1 (C)"], "T7 (C)": r["T7 (C)"], "m (kg/s)": r["m (kg/s)"],
                     "p2 (MPa)": r["p2 (MPa)"], "x_rc": r["x_rc"], "fan air flow / design": fan, "W_aux (kW)": r["W_aux (kW)"],
                     "W_net after aux (MW)": r["W_net after aux (MW)"], "eta (%)": r["eta (%)"]})
    path = dp.TABLES / "cycle_inventory_holdm_warm_fan1_holdp2.csv"
    inv = pd.read_csv(path)
    inv = inv[inv["case"] == "inventory control"] if "case" in inv else inv
    for _, r in inv[inv["converged"].astype(bool)].iterrows():
        rows.append({"T_wb (C)": r["T_wb (C)"], "controller": "inventory", "p1 (MPa)": r["p1 (MPa)"], "T1 (C)": r["T1 (C)"], "T7 (C)": r["T7 (C)"],
                     "m (kg/s)": r["m (kg/s)"], "p2 (MPa)": r["p2 (MPa)"], "x_rc": r["x_rc"], "fan air flow / design": 1.0, "W_aux (kW)": r["W_aux (kW)"],
                     "W_net after aux (MW)": r["W_net after aux (MW)"], "eta (%)": r["eta (%)"]})
    df = pd.DataFrame(rows, columns=COLS).sort_values(["controller", "T_wb (C)"]).reset_index(drop=True)
    des = df[(df["controller"] == "fan speed") & (df["T_wb (C)"] == 20)]
    if des.empty:
        sys.exit("Design point (wet-bulb 20, fan only) missing in tables/cycle_sweep_wet_bulb.csv: run run_sweeps.py first.")
    return df, des.iloc[0]


def panels_axes(fig_title, n=8):
    fig, ax = plt.subplots(2, 4, figsize=(21, 9.2))
    fig.suptitle(fig_title, fontsize=11)
    return fig, ax.ravel()


def style(a, xlabel, title, xlim, design=None):
    a.set_xlabel(xlabel); a.set_title(title, fontsize=10); a.grid(alpha=0.3); a.set_xlim(*xlim)
    if design is not None:
        a.axvline(design, color=GREY, lw=0.8, ls="--")
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)


def draw(name, title, df, des, lo, hi, curves, panels, split_note=None):
    fig, ax = panels_axes(title)
    ideal = {"p1 (MPa)": P1_DES, "T1 (C)": 32.0, "T7 (C)": des["T7 (C)"], "m (kg/s)": des["m (kg/s)"], "p2 (MPa)": des["p2 (MPa)"], "x_rc": des["x_rc"],
             "fan air flow / design": 1.0, "W_aux (kW)": des["W_aux (kW)"], "W_net after aux (MW)": des["W_net after aux (MW)"], "eta (%)": des["eta (%)"]}
    for a, (col, lab) in zip(ax, panels):
        for key, label, color, mk, ls in curves:
            if key == "ideal":
                a.plot([lo, hi], [ideal[col]] * 2, color=color, ls=ls, lw=1.6, label=label)
                continue
            d = df[(df["controller"].isin(key)) & (df["T_wb (C)"] >= lo) & (df["T_wb (C)"] <= hi)].sort_values("T_wb (C)")
            d = d.drop_duplicates("T_wb (C)", keep="last")
            a.plot(d["T_wb (C)"], d[col], color=color, marker=mk, ms=5, lw=1.8, ls=ls, label=label)
        style(a, "Wet-bulb temperature (°C)", lab, (lo - 0.5, hi + 0.5), design=20 if lo < 20 < hi or hi == 20 or lo == 20 else None)
    ax[0].legend(frameon=False, fontsize=8)
    if split_note:
        for a in ax[:4]:
            a.text(0.02, 0.92, split_note[0], transform=a.transAxes, fontsize=8, color=GREY)
            a.text(0.98, 0.92, split_note[1], transform=a.transAxes, fontsize=8, color=GREY, ha="right")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(dp.FIGURES / f"{name}.png", dpi=170)
    plt.close(fig)


PAN_COLD = [("W_net after aux (MW)", "Net power after auxiliaries (MW)"), ("eta (%)", "Cycle efficiency (%)"), ("T1 (C)", "Compressor inlet T1 (°C)"),
            ("T7 (C)", "Turbine inlet T7 (°C)"), ("m (kg/s)", "CO$_2$ flow (kg/s)"), ("p2 (MPa)", "Main compressor outlet p2 (MPa)"),
            ("fan air flow / design", "Tower fan air flow / design (≈ speed)"), ("W_aux (kW)", "Auxiliary power, pump + fan (kW)")]
PAN_WARM = [("W_net after aux (MW)", "Net power after auxiliaries (MW)"), ("eta (%)", "Cycle efficiency (%)"), ("T1 (C)", "Compressor inlet T1 (°C)"),
            ("T7 (C)", "Turbine inlet T7 (°C)"), ("m (kg/s)", "CO$_2$ flow (kg/s)"), ("p2 (MPa)", "Main compressor outlet p2 (MPa)"),
            ("p1 (MPa)", "Compressor inlet pressure p1 (MPa)"), ("x_rc", "Recompression fraction x")]
PAN_FULL = [("W_net after aux (MW)", "Net power after auxiliaries (MW)"), ("eta (%)", "Cycle efficiency (%)"), ("T1 (C)", "Compressor inlet T1 (°C)"),
            ("T7 (C)", "Turbine inlet T7 (°C)"), ("m (kg/s)", "CO$_2$ flow (kg/s)"), ("p2 (MPa)", "Main compressor outlet p2 (MPa)"),
            ("p1 (MPa)", "Compressor inlet pressure p1 (MPa)"), ("fan air flow / design", "Tower fan air flow / design (≈ speed)")]


def main():
    df, des = load()
    nc = ("no control", "no control: nothing adjusted, cooler at normal capacity", GREY, "o", ":")
    ideal = ("ideal", "ideal reference: T1 held at 32 °C, p1 unchanged (= design)", GREEN, None, "--")
    # cold: no control and fan speed
    cold = df[(df["T_wb (C)"] <= 20) & df["controller"].isin(["no control", "fan speed"])]
    draw("wet_bulb_cold", "Wet-bulb 5–20 °C: tower fan speed holds the compressor inlet temperature T1 = 32 °C (dashed vertical line = design)",
         df, des, 5, 20, [(("no control",), nc[1], GREY, "o", ":"), (("fan speed",), "fan speed controls T1", BLUE, "D", "-")], PAN_COLD)
    cold.sort_values(["controller", "T_wb (C)"]).round(5).to_csv(dp.TABLES / "wet_bulb_cold.csv", index=False, encoding="utf-8-sig")
    # warm: no control, ideal, inventory (design row joins the inventory curve)
    des_row = des.copy(); des_row["controller"] = "inventory"
    dfw = pd.concat([df, des_row.to_frame().T], ignore_index=True)
    for c in COLS[2:]:
        dfw[c] = pd.to_numeric(dfw[c])
    dfw["T_wb (C)"] = pd.to_numeric(dfw["T_wb (C)"])
    draw("wet_bulb_warm", "Wet-bulb 20–30 °C: inventory controller holds p2 = 25 MPa by raising the compressor inlet pressure p1 (cooler at normal capacity)",
         dfw, des, 20, 30, [(("no control",), "no control: p1 = 7.7 MPa, T1 floats", GREY, "o", ":"), ideal,
                            (("inventory",), "inventory controller: p1 raised to keep p2 = 25 MPa", BLUE, "D", "-")], PAN_WARM)
    warm = dfw[(dfw["T_wb (C)"] >= 20) & dfw["controller"].isin(["no control", "inventory"])]
    warm.sort_values(["controller", "T_wb (C)"]).round(5).to_csv(dp.TABLES / "wet_bulb_warm.csv", index=False, encoding="utf-8-sig")
    # full range: controlled line = fan speed (5-20) + inventory (20-30)
    full = pd.concat([dfw[(dfw["controller"] == "fan speed") & (dfw["T_wb (C)"] <= 20)], dfw[(dfw["controller"] == "inventory") & (dfw["T_wb (C)"] >= 20)]])
    full = full.assign(controller="controlled").drop_duplicates("T_wb (C)", keep="last")
    dff = pd.concat([dfw[dfw["controller"] == "no control"], full], ignore_index=True)
    draw("wet_bulb_full_range", "Wet-bulb 5–30 °C, whole range: fan speed below the design wet-bulb, inventory control above it (dashed vertical line = design)",
         dff, des, 5, 30, [(("no control",), "no control: nothing adjusted", GREY, "o", ":"), ideal,
                           (("controlled",), "controlled: fan speed (cold) + inventory (warm)", BLUE, "D", "-")], PAN_FULL,
         split_note=("fan speed controls T1", "inventory controls p2"))
    dff.sort_values(["controller", "T_wb (C)"]).round(5).to_csv(dp.TABLES / "wet_bulb_full_range.csv", index=False, encoding="utf-8-sig")
    print("Saved tables:  wet_bulb_cold.csv, wet_bulb_warm.csv, wet_bulb_full_range.csv  in", dp.TABLES)
    print("Saved figures: wet_bulb_cold.png, wet_bulb_warm.png, wet_bulb_full_range.png in", dp.FIGURES)
    print("\nNet power after auxiliaries (MW) / efficiency (%):")
    print(dff.pivot_table(index="T_wb (C)", columns="controller", values=["W_net after aux (MW)", "eta (%)"]).round(2).to_string())


if __name__ == "__main__":
    main()
