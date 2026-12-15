#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import numpy as np
import pandas as pd

from dataclasses import dataclass, field

from .Geometry import Geometry


#============================================================================================================================#
#----------------------------------------------------------- CLASS ----------------------------------------------------------#
#============================================================================================================================#
@dataclass
class GWDataset :

    """
    This class decribe datasets that contains guided-waves measurements

    Attributes:
    ----------
    name      : dataset name (e.g. "OGW")

    X         : signals -- shape (n_signals, n_channels, signal_length) -- float32
                one channel = one actuator-receiver path
    y         : labels -- shape (n_signals,) -- 0 = healthy | 1 = damaged

    groups    : acquisition block of each signal, shape (n_signals,) -- int
                Signals of the same block are strongly correlated (same file / consecutive cycles)
                and are always kept in the same split.
                Block ids are ordered chronologically (block 0 = oldest).

    meta      : one row per signal with dataset-specific information (temperature, damage tag ...)

    positions : damage position of each signal in mm -- shape (n_signals, 2) -- NaN for healthy signals
                (or when unknown) -- needed by localization methods only
    geometry  : (Geometry) plate size, transducer coordinates and (actuator, sensor) pair of each channel
                -- None when unknown
    fs        : (float) sampling frequency in Hz -- None when unknown
    """

    #---------------------------------------------
    name      : str

    X         : np.ndarray
    y         : np.ndarray

    groups    : np.ndarray
    meta      : pd.DataFrame = field(default_factory=pd.DataFrame)

    positions : np.ndarray = None
    geometry  : Geometry   = None
    fs        : float      = None

    #================================================================================#
    def __post_init__(self):

        """
        verification of data validity : shape, dimensions

        execute automaticly after the instanciation of a GWDataset object
        """
        #---------------------------------------------
        self.X      = np.asarray(self.X, dtype=np.float32)
        self.y      = np.asarray(self.y, dtype=np.int64)
        self.groups = np.asarray(self.groups, dtype=np.int64)

        #--------------------
        if self.X.ndim == 2:
            self.X = self.X[:, None, :]

        #--------------------
        if self.X.ndim != 3:
            raise ValueError(f"X must be (n_signals, n_channels, signal_length) -- shape : {self.X.shape}")

        #--------------------
        if not (len(self.X) == len(self.y) == len(self.groups)):
            raise ValueError(f"X, y and groups must have the same length : "
                            f"{len(self.X)}, {len(self.y)}, {len(self.groups)}")

        #--------------------
        if len(self.meta) and len(self.meta) != len(self.X):
            raise ValueError(f"meta must have one row per signal : {len(self.meta)} != {len(self.X)}")

        #--------------------
        if self.positions is None:
            self.positions = np.full((len(self.X), 2), np.nan)

        self.positions = np.asarray(self.positions, dtype=float).reshape(len(self.X), 2)

        #--------------------
        if (self.geometry is not None) and self.geometry.pairs and (len(self.geometry.pairs) != self.n_channels):
            raise ValueError(f"geometry.pairs must have one pair per channel : "
                             f"{len(self.geometry.pairs)} != {self.n_channels}")

    #================================================================================#
    @property
    def signal_length(self) -> int:
        return self.X.shape[-1]

    #================================================================================#
    @property
    def n_channels(self) -> int:
        return self.X.shape[1]

    #================================================================================#
    @property
    def has_positions(self) -> bool:

        """
        True if at least one damaged signal has a known position
        """

        return bool(np.isfinite(self.positions[self.y == 1]).all(axis=1).any())

    #================================================================================#
    def subset(self, idx) -> "GWDataset":

        """
        New GWDataset with the signals `idx` only (rows of X, y, groups, meta, positions)

        Args
        ----------
        idx : (array-like) signal indices or boolean mask

        Returns
        ----------
        ds : (GWDataset) selected signals -- same name, geometry and fs
        """

        #---------------------------------------------
        idx = np.asarray(idx)

        if idx.dtype == bool:
            idx = np.flatnonzero(idx)

        meta = self.meta.iloc[idx].reset_index(drop=True) if len(self.meta) else self.meta

        return GWDataset(name      = self.name,
                         X         = self.X[idx],
                         y         = self.y[idx],
                         groups    = self.groups[idx],
                         meta      = meta,
                         positions = self.positions[idx],
                         geometry  = self.geometry,
                         fs        = self.fs)

    #================================================================================#
    def select_channels(self, channels) -> "GWDataset":

        """
        New GWDataset keeping some channels (actuator-receiver paths) only

        Args
        ----------
        channels : (int | list[int]) channel indices of X

        Returns
        ----------
        ds : (GWDataset) same signals, X of shape (n, len(channels), L)
        """

        #---------------------------------------------
        channels = np.atleast_1d(channels).astype(int)
        geometry = self.geometry.select(channels) if (self.geometry is not None and self.geometry.pairs) else self.geometry

        return GWDataset(name      = self.name,
                         X         = self.X[:, channels, :],
                         y         = self.y,
                         groups    = self.groups,
                         meta      = self.meta,
                         positions = self.positions,
                         geometry  = geometry,
                         fs        = self.fs)

    #================================================================================#
    def __str__(self):
        return self.describe()

    #================================================================================#
    def describe(self) -> str:

        """
        Return a description of the GWDataset object

        Example:
        ----------
        //-------------------- GWDataset | UTAH dataset --------------------//
        Loaded signals : 59283 (healthy : 20022 | damaged : 39261)
        signal length  : 2000
        blocks         : 1189

        Returns:
        ----------
        desc : (str) descrption of the GWDataset instance
        """

        #---------------------------------------------
        n_healthy = int((self.y == 0).sum())
        n_damaged = int((self.y == 1).sum())

        lines = [f"\n//-------------------- GWDataset | {self.name} dataset --------------------//",
                 f"Loaded signals : {len(self.X)} (healthy : {n_healthy} | damaged : {n_damaged})",
                 f"Signal length  : {self.signal_length}",
                 f"Blocks         : {len(np.unique(self.groups))}",
                 f"Paths          : {self.n_channels}"]

        if self.has_positions:
            uniq = np.unique(self.positions[np.isfinite(self.positions).all(axis=1)], axis=0)
            lines.append(f"Positions      : {len(uniq)} damage position(s)")

        if self.fs:
            lines.append(f"Sampling freq. : {self.fs / 1e6:g} MHz")

        desc = "\n".join(lines) + "\n"

        return desc
