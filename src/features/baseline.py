"""
Selection of the healthy reference signal (baseline) of a measurement, with temperature compensation.

    OBS : Optimal Baseline Selection -- mean of the k healthy signals of the bank closest to the measurement
          (closest in signal space -- MSE -- or in temperature)
    BSS : Baseline Signal Stretch (Croxford et al. 2010) -- the selected baseline is stretched in time
          to best match the measurement (velocity change with the temperature)
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import numpy as np


#============================================================================================================================#
#--------------------------------------------------------- CONSTANT ---------------------------------------------------------#
#============================================================================================================================#
MODES   = ("obs", "obs+bss", "mean")
METRICS = ("mse", "temperature")


#============================================================================================================================#
#---------------------------------------------------------- CLASS -----------------------------------------------------------#
#============================================================================================================================#
class BaselineBank:

    """
    Bank of healthy signals and baseline selection

    Attributes
    ----------
    X      : (np.ndarray) healthy signals -- shape (B, P, N)
    T      : (np.ndarray) temperature of each healthy signal -- shape (B,) -- NaN if unknown
    mode   : (str) "obs" | "obs+bss" | "mean" (mean of the whole bank, no compensation)
    k      : (int) number of closest healthy signals averaged (OBS)
    metric : (str) "mse" (signal space) | "temperature"
    max_stretch : (float) maximum relative stretch tested by BSS -- e.g. 0.01 = +-1 %
    """

    #================================================================================#
    def __init__(self, X, T=None, mode: str = "obs", k: int = 3, metric: str = "mse", max_stretch: float = 0.01):

        #---------------------------------------------
        if mode not in MODES:
            raise ValueError(f"baseline mode must be one of {MODES} : {mode}")

        if metric not in METRICS:
            raise ValueError(f"baseline metric must be one of {METRICS} : {metric}")

        self.X           = np.asarray(X, dtype=np.float32)
        self.T           = np.full(len(self.X), np.nan) if T is None else np.asarray(T, dtype=float)
        self.mode        = mode
        self.k           = int(k)
        self.metric      = metric
        self.max_stretch = float(max_stretch)

        if len(self.X) == 0:
            raise ValueError("empty baseline bank : no healthy training signal")

        if (metric == "temperature") and np.isnan(self.T).all():
            raise ValueError("baseline metric 'temperature' needs the temperature of the healthy signals")

    #================================================================================#
    def select(self, x: np.ndarray, temperature: float = np.nan) -> np.ndarray:

        """
        Baseline of the measurement x -- shape (P, N) -> (P, N)
        """

        #---------------------------------------------
        if self.mode == "mean":
            base = self.X.mean(axis=0)

        else:
            if self.metric == "temperature":
                score = np.abs(self.T - temperature)
            else:
                score = ((self.X - x[None]) ** 2).mean(axis=(1, 2))

            idx  = np.argsort(score)[: self.k]
            base = self.X[idx].mean(axis=0)

        #--------------------
        if self.mode == "obs+bss":

            grid = np.linspace(1 - self.max_stretch, 1 + self.max_stretch, 21)
            best = min(grid, key=lambda a: ((stretch(base, a) - x) ** 2).mean())
            base = stretch(base, best)

        return base

#============================================================================================================================#
#--------------------------------------------------------- FUNCTION ---------------------------------------------------------#
#============================================================================================================================#
def stretch(x: np.ndarray, a: float) -> np.ndarray:

    """
    Time stretch x(t) -> x(t / a) along the last axis (linear interpolation)
    """

    #---------------------------------------------
    n = x.shape[-1]
    t = np.arange(n)

    rows = [np.interp(t / a, t, row) for row in x.reshape(-1, n)]

    return np.stack(rows).reshape(x.shape).astype(x.dtype)
