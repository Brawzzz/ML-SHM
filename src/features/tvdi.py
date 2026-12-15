"""
Time-Varying Damage Index -- Zhang, Li & Ye 2021 (MSSP 147, 107107), Eq. 1-4.

    1. crop_and_decimate() : keep [t_start, t_start + t_len] and decimate (anti-aliasing filter)
    2. STFT with a Hann window of width T = n_cycles / f0 and a hop T / 2 (Eq. 3)
    3. energy of each segment in the band [band[0] * f0, band[1] * f0]
    4. TVDI = E_test / E_baseline per segment (Eq. 4) -- optionally log10
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import numpy as np

from scipy.signal import decimate


#============================================================================================================================#
#--------------------------------------------------------- CONSTANT ---------------------------------------------------------#
#============================================================================================================================#
DI_TYPES = ("energy", "pearson", "nobaseline")
EPS      = 1e-12


#============================================================================================================================#
#--------------------------------------------------------- FUNCTION ---------------------------------------------------------#
#============================================================================================================================#
def crop_and_decimate(X          : np.ndarray,
                      fs         : float,
                      t_start_us : float,
                      t_len_us   : float,
                      decim      : int = 1) -> tuple[np.ndarray, float]:

    """
    Args
    ----------
    X          : (np.ndarray) signals -- shape (..., N)
    fs         : (float) sampling frequency in Hz
    t_start_us : (float) start of the kept window in µs
    t_len_us   : (float) length of the kept window in µs
    decim      : (int) decimation factor (1 = none)

    Returns
    ----------
    (X_out, fs_out) : (tuple) cropped (and decimated) zero-mean signals | new sampling frequency
    """

    #---------------------------------------------
    i0 = int(round(t_start_us * 1e-6 * fs))
    n  = int(round(t_len_us   * 1e-6 * fs))

    if X.shape[-1] < i0 + n:
        raise ValueError(f"signals too short ({X.shape[-1]} samples) for t_start + t_len = {t_start_us + t_len_us} µs")

    X = X[..., i0 : i0 + n].astype(np.float64)
    X = X - X.mean(axis=-1, keepdims=True)

    if decim > 1:
        X  = decimate(X, decim, axis=-1, zero_phase=True)
        fs = fs / decim

    return (X.astype(np.float32), fs)

#================================================================================#
def stft_segments(X: np.ndarray, fs: float, f0: float, n_cycles: int) -> np.ndarray:

    """
    Hann-windowed segments of width T = n_cycles / f0 and hop T / 2 -- (..., N) -> (..., M, w)
    """

    #---------------------------------------------
    w_len  = max(8, int(round(n_cycles / f0 * fs)))
    hop    = w_len // 2
    starts = np.arange(0, X.shape[-1] - w_len + 1, hop)
    win    = np.hanning(w_len).astype(np.float32)

    return np.stack([X[..., s : s + w_len] * win for s in starts], axis=-2)

#================================================================================#
def band_energy(X: np.ndarray, fs: float, f0: float, n_cycles: int, band: tuple) -> np.ndarray:

    """
    Spectral energy of each segment in [band[0] * f0, band[1] * f0] -- (..., N) -> (..., M)
    """

    #---------------------------------------------
    seg   = stft_segments(X, fs, f0, n_cycles)
    nfft  = int(2 ** np.ceil(np.log2(4 * seg.shape[-1])))          # zero-padding : finer frequency grid
    freqs = np.fft.rfftfreq(nfft, 1 / fs)
    keep  = (freqs >= band[0] * f0) & (freqs <= band[1] * f0)

    S = np.fft.rfft(seg, n=nfft, axis=-1)

    return (np.abs(S[..., keep]) ** 2).sum(axis=-1)

#================================================================================#
def tvdi(test     : np.ndarray,
         base     : np.ndarray,
         fs       : float,
         f0       : float,
         n_cycles : int   = 5,
         band     : tuple = (0.5, 1.5),
         di_type  : str   = "energy",
         log      : bool  = True) -> np.ndarray:

    """
    Time-varying damage index of a measurement vs its baseline -- (P, N), (P, N) -> (P, M)

    di_type
    ----------
    "energy"     : E_test / E_base per segment (article)
    "pearson"    : 1 - correlation coefficient per segment (ablation of the article)
    "nobaseline" : E_test normalized by its maximum (ablation of the article, Eq. 14)

    log : log10 of the index -- the raw energy ratio spans ~1 to > 1e4 (segments where the baseline is
          almost silent), which prevents the CNN from learning
    """

    #---------------------------------------------
    if di_type == "energy":
        d = band_energy(test, fs, f0, n_cycles, band) / (band_energy(base, fs, f0, n_cycles, band) + EPS)

    elif di_type == "nobaseline":
        d = band_energy(test, fs, f0, n_cycles, band)
        d = d / (d.max(axis=-1, keepdims=True) + EPS)

    elif di_type == "pearson":
        a = stft_segments(test, fs, f0, n_cycles)
        b = stft_segments(base, fs, f0, n_cycles)
        a = a - a.mean(-1, keepdims=True)
        b = b - b.mean(-1, keepdims=True)
        d = 1.0 - (a * b).sum(-1) / (np.sqrt((a ** 2).sum(-1) * (b ** 2).sum(-1)) + EPS)

    else:
        raise ValueError(f"di_type must be one of {DI_TYPES} : {di_type}")

    if log:
        d = np.log10(d + 1e-6)

    return d.astype(np.float32)
