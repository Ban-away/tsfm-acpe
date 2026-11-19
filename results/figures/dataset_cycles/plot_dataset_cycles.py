from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy.io import loadmat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(r"D:\weixw\Documents\deepseek-harness\default-workspace")
DATA = Path(r"D:\Development\paper\data\main")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "lines.linewidth": 1.1,
    "axes.grid": True,
    "grid.alpha": 0.25,
})
BLUE, ORANGE, GREEN, RED, PURPLE, GRAY = "#2166ac", "#d6604d", "#1b9e77", "#7b3294", "#7570b3", "#666666"


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def main():
    # N-CMAPSS DS02: one complete run-to-failure unit.
    with h5py.File(DATA / "N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5", "r") as f:
        unit = 2
        a = f["A_dev"][...]
        w = f["W_dev"][...]
        xs = f["X_s_dev"][...]
        y = f["Y_dev"][...].squeeze()
        idx = np.where(a[:, 0] == unit)[0]
        cycles = a[idx, 1]
        tra = w[idx, 2]
        t48 = xs[idx, 2]
        rul = y[idx]
    fig, axes = plt.subplots(3, 2, figsize=(14, 11), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(cycles, tra, color=BLUE)
    style(ax, "N-CMAPSS DS02 | Unit 2: throttle trajectory", "Flight cycle", "TRA")
    ax = axes[0, 1]
    ax.plot(cycles, t48, color=ORANGE, label="T48")
    ax.set_ylabel("T48")
    ax2 = ax.twinx()
    ax2.plot(cycles, rul, color=GRAY, linestyle="--", label="RUL")
    ax2.set_ylabel("RUL")
    style(ax, "N-CMAPSS DS02 | Full degradation: T48 and RUL", "Flight cycle", "T48")
    ax.legend([f"T48={t48[0]:.1f}", f"T48_end={t48[-1]:.1f}"], loc="best")
    ax2.legend([f"RUL_end={rul[-1]:.0f}"], loc="lower left")

    # AeroEngine: one complete normal flight.
    aero_path = DATA / "AeroEngine_GasPath_Diagnosis/Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines/Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines/EngineA/FlightTrajectoryForTraining/Noise0/TrainNonFault-15.txt"
    aero = pd.read_csv(aero_path, header=None, sep=",", skipinitialspace=True).to_numpy(dtype=float)
    t = aero[:, 0] / 60.0
    ax = axes[1, 0]
    ax.plot(t, aero[:, 1], color=BLUE, label="Low spool speed 1")
    ax.plot(t, aero[:, 2], color=GRAY, linestyle="--", label="Low spool speed 2")
    ax.legend(loc="best")
    style(ax, "AeroEngine | TrainNonFault-15: spool response", "Time (min)", "Speed")
    ax = axes[1, 1]
    ax.plot(t, aero[:, 17], color=ORANGE, label="LPT T1")
    ax.plot(t, aero[:, 18], color=GRAY, linestyle="--", label="LPT T2 (model)")
    ax.legend(loc="best")
    style(ax, "AeroEngine | Complete flight: LPT outlet temperature", "Time (min)", "Temperature (K)")

    # UCI-MGT: one complete control-response experiment.
    mgt = pd.read_csv(DATA / "UCI_MGT_EE_微燃机电能预测/test/ex_4.csv")
    tm = mgt.time.to_numpy() / 3600.0
    ax = axes[2, 0]
    ax.plot(tm, mgt.input_voltage, color=BLUE)
    style(ax, "UCI-MGT | ex_4: control voltage", "Time (h)", "Input voltage (V)")
    ax = axes[2, 1]
    ax.plot(tm, mgt.el_power, color=ORANGE)
    style(ax, "UCI-MGT | ex_4: electrical power response", "Time (h)", "Electrical power (W)")
    fig.suptitle("Core datasets for regime-response and degradation modeling: complete trajectories", fontsize=14, fontweight="bold")
    fig.savefig(OUT / "dataset_cycles_overview_1.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # FDI DS03: one complete single-sensor drift trajectory.
    fdi = pd.read_csv(DATA / "turbofan-sensor-fdi-bench/DS03/raw_csv/test/drift_NH__engine_20272024.csv")
    cyc = fdi.flight_cycle.to_numpy()
    onset = int(fdi.loc[fdi.fault_on == 1, "flight_cycle"].min())
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.5), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(cyc, fdi.NH_obs, color=ORANGE, label="NH_obs")
    ax.plot(cyc, fdi.NH_truth, color=GRAY, linestyle="--", label="NH_truth")
    ax.axvline(onset, color=RED, linestyle=":", label=f"Fault onset={onset}")
    ax.legend(loc="best")
    style(ax, "FDI DS03 | Engine 20272024: NH drift fault", "Flight cycle", "NH")
    ax = axes[0, 1]
    ax.plot(cyc, fdi.XM, color=BLUE, label="XM")
    ax.plot(cyc, fdi.EPR, color=GREEN, label="EPR")
    ax.axvline(onset, color=RED, linestyle=":")
    ax.legend(loc="best")
    style(ax, "FDI DS03 | Operating conditions", "Flight cycle", "Condition value")

    # GT-SysID: one complete long transient.
    gt = loadmat(DATA / "geared-turbofan-sysid/687200104111158_out.mat", squeeze_me=True, struct_as_record=False)
    gt_time = np.asarray(gt["time"]).squeeze() / 60.0
    ax = axes[1, 0]
    ax.plot(gt_time, np.asarray(gt["PLA"]).squeeze(), color=BLUE)
    style(ax, "GT-SysID | Full transient: power lever angle", "Time (min)", "PLA")
    ax = axes[1, 1]
    ax.plot(gt_time, np.asarray(gt["N1"]).squeeze(), color=ORANGE, label="N1")
    ax.plot(gt_time, np.asarray(gt["N2"]).squeeze(), color=GREEN, label="N2")
    ax.plot(gt_time, np.asarray(gt["T45"]).squeeze(), color=PURPLE, label="T45")
    ax.legend(loc="best")
    style(ax, "GT-SysID | Full transient: N1 / N2 / T45", "Time (min)", "Response")
    fig.suptitle("Complete sensor-fault and dynamic-response trajectories", fontsize=14, fontweight="bold")
    fig.savefig(OUT / "dataset_cycles_overview_2.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(OUT / "dataset_cycles_overview_1.png")
    print(OUT / "dataset_cycles_overview_2.png")


if __name__ == "__main__":
    main()
