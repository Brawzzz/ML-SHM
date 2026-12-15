"""
Response of the transducers at every excitation frequency of an OGW subset -- helps to choose the frequency
(criterion 1 of Zhang et al. 2021 : "the signal response of transducers should be as high as possible").

Only HEALTHY measurements are used (OGW-1 : *_baseline_* folders | OGW-2 : udam/). For each frequency and each
actuator-sensor pair of the chosen transducers, in the analysis window [t_start, t_start + t_len] :

    amplitude    : RMS of the received signal
    peak         : maximum of the envelope (Hilbert transform)
    noise        : repeatability noise = RMS(difference of two consecutive healthy measurements) / sqrt(2)
                   -> what the TVDI really "sees" as noise (electronic noise + small drifts)
    SNR (dB)     : 20 log10(amplitude / noise)
    segments     : number of TVDI segments in the window (Hann window of n_cycles / f0, hop of half a window)
    wavelengths  : lambda = v / f for S0 and A0 if --v-s0 / --v-a0 are given (phase velocities in mm/µs)

Outputs (in --out) : response_per_pair.csv, response_per_frequency.csv, frequency_response.png

Usage
----------
    python scripts/frequency_response.py --data-root ./datasets/OGW --subset OGW-1
    python scripts/frequency_response.py --data-root ./datasets/OGW --subset OGW-2 --temp-range 20 23
    python scripts/frequency_response.py --data-root ./datasets/OGW --subset OGW-1 --transducers 1 2 3 4 5 6 7 8 9 10 11 12 \\
           --t-len-us 600 --v-s0 5.5 --v-a0 1.5

Note : with OGW-2 at every temperature, two consecutive measurements differ by 0.5 °C, so the "noise" also
contains the temperature drift -- restrict --temp-range for a pure repeatability noise.
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import os
import re
import glob
import argparse

import h5py
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.signal import hilbert


#============================================================================================================================#
#--------------------------------------------------------- FUNCTION ---------------------------------------------------------#
#============================================================================================================================#
def healthy_dirs(subset_dir: str) -> list[str]:

    """
    Healthy measurement folders, chronological -- nested layout (udam/<timestamp>) or flat (<timestamp>_baseline_<k>)
    """

    #---------------------------------------------
    nested = os.path.join(subset_dir, "udam")

    if os.path.isdir(nested):
        dirs = glob.glob(os.path.join(nested, "*"))
    else:
        dirs = [d for d in glob.glob(os.path.join(subset_dir, "*")) if re.search(r"_baseline", os.path.basename(d))]

    dirs = sorted(d for d in dirs if os.path.isdir(d))

    if not dirs:
        raise FileNotFoundError(f"no healthy measurement folder (udam/ or *_baseline_*) in {subset_dir}")

    return dirs

#================================================================================#
def frequencies(dirs: list[str]) -> list[int]:

    """
    Excitation frequencies (kHz) found in the files of the first folders
    """

    #---------------------------------------------
    found = set()

    for d in dirs[:5]:
        for f in glob.glob(os.path.join(d, "*.h5")):
            m = re.search(r"f(\d+)kHz", os.path.basename(f))
            if m:
                found.add(int(m.group(1)))

    return sorted(found)

#================================================================================#
def read(path: str, pairs: list[tuple]) -> tuple[np.ndarray, float, float, float]:

    """
    Signals of the wanted pairs (1-based transducer ids), sampling frequency, number of cycles, temperature
    """

    #---------------------------------------------
    with h5py.File(path, "r") as f:

        catch  = f["pitchcatch/catch"][:]
        chans  = [tuple(int(v) + 1 for v in c) for c in f["command/pitchcatch/channels"][:]]
        fs     = float(np.ravel(f["command/pitchcatch/sampling_frequency"][()])[0])
        cycles = float(np.ravel(f["command/pitchcatch/signal_cycles"][()])[0]) if "command/pitchcatch/signal_cycles" in f else 5.0
        temp   = float(np.mean(f["Temperature/values"][()])) if "Temperature/values" in f else np.nan

    rows = []
    for (a, s) in pairs:

        if (a, s) in chans:
            rows.append(catch[chans.index((a, s))])
        elif (s, a) in chans:
            rows.append(catch[chans.index((s, a))])
        else:
            raise KeyError(f"pair T{a}-T{s} not in {path}")

    return (np.stack(rows).astype(np.float64), fs, cycles, temp)

#================================================================================#
def analyse(subset_dir   : str,
            transducers  : list[int],
            t_start_us   : float,
            t_len_us     : float,
            max_meas     : int,
            temp_range   : tuple = None,
            v_s0         : float = None,
            v_a0         : float = None) -> tuple[pd.DataFrame, pd.DataFrame]:

    """
    Response of every pair at every frequency -> (per pair, per frequency) DataFrames
    """

    #---------------------------------------------
    dirs  = healthy_dirs(subset_dir)
    freqs = frequencies(dirs)
    pairs = [(a, s) for (i, a) in enumerate(transducers) for s in transducers[i + 1:]]

    print(f" -> {len(dirs)} healthy folders | frequencies : {freqs} kHz | {len(pairs)} pairs")

    rows = []
    for f_khz in freqs:

        files = [os.path.join(d, f"pc_f{f_khz}kHz.h5") for d in dirs]
        files = [f for f in files if os.path.exists(f)] or \
                [g for d in dirs for g in glob.glob(os.path.join(d, f"*f{f_khz}kHz*.h5"))]

        #-------------------- signals of the healthy measurements in the temperature range
        sigs = []
        for path in files:

            (x, fs, cycles, temp) = read(path, pairs)

            if temp_range is not None and not (temp_range[0] <= temp <= temp_range[1]):
                continue

            sigs.append(x)
            if len(sigs) >= max_meas:
                break

        if len(sigs) < 2:
            print(f"    {f_khz:>3} kHz : fewer than 2 healthy measurements, skipped")
            continue

        #-------------------- analysis window : skip the electrical cross-talk (excitation duration)
        S      = np.stack(sigs)                                                # (n, P, N)
        burst  = cycles / (f_khz * 1e3) * 1e6                                  # µs
        t0     = max(t_start_us, burst)
        i0     = int(round(t0 * 1e-6 * fs))
        i1     = min(S.shape[-1], i0 + int(round(t_len_us * 1e-6 * fs)))
        W      = S[..., i0:i1]
        W      = W - W.mean(axis=-1, keepdims=True)

        amp    = np.sqrt((W ** 2).mean(axis=-1)).mean(axis=0)                 # (P,)
        peak   = np.abs(hilbert(W, axis=-1)).max(axis=-1).mean(axis=0)        # (P,)
        noise  = np.sqrt((np.diff(W, axis=0) ** 2).mean(axis=(0, 2))) / np.sqrt(2)
        snr    = 20 * np.log10(amp / np.maximum(noise, 1e-30))

        win_us   = cycles / (f_khz * 1e3) * 1e6
        segments = int(np.floor(((i1 - i0) / fs * 1e6 - win_us) / (win_us / 2))) + 1

        for (k, (a, s)) in enumerate(pairs):
            rows.append({"freq_khz"    : f_khz,
                         "pair"        : f"T{a}-T{s}",
                         "amplitude"   : amp[k],
                         "peak"        : peak[k],
                         "noise"       : noise[k],
                         "snr_db"      : snr[k],
                         "window_us"   : f"{t0:.0f}-{t0 + (i1 - i0) / fs * 1e6:.0f}",
                         "segments"    : segments,
                         "n_meas"      : len(sigs)})

        print(f"    {f_khz:>3} kHz : {len(sigs)} measurements | median SNR = {np.median(snr):5.1f} dB | "
              f"{segments} TVDI segments")

    per_pair = pd.DataFrame(rows)

    #-------------------- summary per frequency
    per_freq = (per_pair.groupby("freq_khz")
                        .agg(amplitude_median = ("amplitude", "median"),
                             peak_median      = ("peak", "median"),
                             snr_db_median    = ("snr_db", "median"),
                             snr_db_min       = ("snr_db", "min"),
                             segments         = ("segments", "first"),
                             n_meas           = ("n_meas", "first"))
                        .reset_index())

    per_freq["amplitude_rel"] = per_freq["amplitude_median"] / per_freq["amplitude_median"].max()

    if v_s0:
        per_freq["lambda_S0_mm"] = v_s0 * 1e3 / per_freq["freq_khz"]          # (mm/µs * 1e3 = mm/ms) / kHz = mm
    if v_a0:
        per_freq["lambda_A0_mm"] = v_a0 * 1e3 / per_freq["freq_khz"]

    return (per_pair, per_freq)

#================================================================================#
def plot(per_pair: pd.DataFrame, per_freq: pd.DataFrame, title: str, path: str) -> None:

    """
    Relative amplitude and SNR vs frequency (median over pairs + every pair in light)
    """

    #---------------------------------------------
    (fig, axes) = plt.subplots(1, 2, figsize=(12, 4.5))

    max_amp = per_freq["amplitude_median"].max()

    for (pair, g) in per_pair.groupby("pair"):
        axes[0].plot(g["freq_khz"], g["amplitude"] / max_amp, color="0.75", lw=0.8)
        axes[1].plot(g["freq_khz"], g["snr_db"], color="0.75", lw=0.8)

    axes[0].plot(per_freq["freq_khz"], per_freq["amplitude_rel"], "o-", color="#1f77b4", lw=2, label="median over pairs")
    axes[1].plot(per_freq["freq_khz"], per_freq["snr_db_median"], "o-", color="#1f77b4", lw=2, label="median over pairs")
    axes[1].plot(per_freq["freq_khz"], per_freq["snr_db_min"], "s--", color="#d62728", lw=1.2, label="worst pair")

    axes[0].set_title("Received amplitude (RMS, relative)")
    axes[1].set_title("Repeatability SNR")
    axes[0].set_ylabel("relative amplitude"); axes[1].set_ylabel("SNR (dB)")

    for ax in axes:
        ax.set_xlabel("excitation frequency (kHz)")
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)

#============================================================================================================================#
#---------------------------------------------------------- MAIN ------------------------------------------------------------#
#============================================================================================================================#
if __name__ == "__main__":

    ap = argparse.ArgumentParser(description="transducer response vs excitation frequency (healthy OGW measurements)")

    ap.add_argument("--data-root",   required=True, help="folder that contains the subsets, e.g. ./datasets/OGW")
    ap.add_argument("--subset",      default="OGW-1")
    ap.add_argument("--transducers", type=int, nargs="+", default=[2, 5, 8, 11])
    ap.add_argument("--t-start-us",  type=float, default=5.0,   help="start of the window (raised to the burst duration)")
    ap.add_argument("--t-len-us",    type=float, default=400.0, help="length of the analysis window")
    ap.add_argument("--max-meas",    type=int,   default=40,    help="healthy measurements used per frequency")
    ap.add_argument("--temp-range",  type=float, nargs=2, default=None, metavar=("T_MIN", "T_MAX"))
    ap.add_argument("--v-s0",        type=float, default=None, help="S0 phase velocity (mm/µs) for the wavelengths")
    ap.add_argument("--v-a0",        type=float, default=None, help="A0 phase velocity (mm/µs) for the wavelengths")
    ap.add_argument("--out",         default="./results/frequency_response")

    a = ap.parse_args()

    #---------------------------------------------
    os.makedirs(a.out, exist_ok=True)

    (per_pair, per_freq) = analyse(subset_dir  = os.path.join(a.data_root, a.subset),
                                   transducers = a.transducers,
                                   t_start_us  = a.t_start_us,
                                   t_len_us    = a.t_len_us,
                                   max_meas    = a.max_meas,
                                   temp_range  = a.temp_range,
                                   v_s0        = a.v_s0,
                                   v_a0        = a.v_a0)

    per_pair.to_csv(os.path.join(a.out, "response_per_pair.csv"), index=False)
    per_freq.to_csv(os.path.join(a.out, "response_per_frequency.csv"), index=False)

    plot(per_pair, per_freq,
         title = f"{a.subset} | transducers {a.transducers} | window {a.t_len_us:g} µs",
         path  = os.path.join(a.out, "frequency_response.png"))

    print("\n" + per_freq.round(3).to_string(index=False))
    print(f"\n -> results saved in {a.out}")