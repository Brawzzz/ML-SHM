"""
TVDI + 1D CNN -- Zhang, Li & Ye 2021 (MSSP 147, 107107) : supervised damage localization.

    fit
    ----------
        1. paths      : every pair of the selected `transducers` (one direction per pair, reciprocity)
        2. baseline   : the healthy TRAINING signals are split chronologically -- the first `bank_fraction`
                        form the baseline bank (temperature compensation by OBS), the others are healthy samples
        3. features   : TVDI of each path vs its baseline, concatenated -> vector of P x M values
        4. labels     : damage position / plate size (healthy -> (0, 0), as in the article)
        5. symmetries : training set x 4 with the symmetries of the plate that keep the transducer set
                        (mirror x, mirror y, rotation 180°) -- replaces the 90° rotations of the article
        6. ensemble   : `n_models` CNN1D trained with different seeds, predictions averaged

    predict
    ----------
        positions (n, 2) : ensemble prediction x plate size
        scores    (n,)   : distance of the normalized prediction to the healthy label (0, 0)  -> detection

Deviations from the article (see the OGW-2 notes) : OBS baseline (temperature), log10 of the TVDI,
mirror symmetries instead of 90° rotations.
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import numpy as np

from data import GWDataset
from features import BaselineBank, crop_and_decimate, tvdi
from learning.tasks import Regression
from learning.training import train_model, predict

from .base import Method, Prediction


#============================================================================================================================#
#--------------------------------------------------------- CONSTANT ---------------------------------------------------------#
#============================================================================================================================#
SYMMETRIES = ("id", "mx", "my", "r180")


#============================================================================================================================#
#---------------------------------------------------------- CLASS -----------------------------------------------------------#
#============================================================================================================================#
class TVDICNN(Method):

    #---------------------------------------------
    NAME     = "TVDI_CNN"
    TASKS    = ("detection", "localization")
    TRAIN_ON = "all"
    MODEL    = "CNN1D"

    DEFAULTS = {

        #-------------------- paths
        "transducers"      : [2, 5, 8, 11],     # transducer ids -- 4 PZT as in the article

        #-------------------- signal window
        "t_start_us"       : 5.0,               # skip the electrical cross-talk
        "t_len_us"         : 400.0,             # long enough for the boundary reflections
        "decim"            : 2,                 # 10 MHz -> 5 MHz as in the article
        "f0_hz"            : None,              # excitation frequency -- None : ds.meta["signal_freq"]

        #-------------------- TVDI
        "n_cycles"         : 5,                 # STFT window width = n_cycles / f0
        "band"             : [0.5, 1.5],        # frequency band in units of f0
        "di_type"          : "energy",          # "energy" | "pearson" | "nobaseline"
        "log_tvdi"         : True,

        #-------------------- baseline
        "baseline_mode"    : "obs",             # "obs" | "obs+bss" | "mean"
        "obs_k"            : 3,
        "obs_metric"       : "mse",             # "mse" | "temperature"
        "bss_max_stretch"  : 0.01,
        "bank_fraction"    : 0.5,               # fraction of the healthy training signals used as baselines

        #-------------------- training
        "symmetry_augment" : True,
        "include_healthy"  : True,              # healthy samples labelled (0, 0) in the training set
                                                #   false : localization only (no detection score)
        "n_models"         : 10,                # ensemble size
    }

    SEARCH_SPACE = {
        "t_len_us" : [200.0, 300.0, 400.0],
        "n_cycles" : [3, 5],
    }

    #================================================================================#
    @property
    def tasks(self) -> tuple:

        """
        Without healthy training samples (include_healthy = false), the network never learns the (0, 0) label :
        its output is a position only, there is no detection score
        """

        return ("detection", "localization") if self.params["include_healthy"] else ("localization",)

    #================================================================================#
    def fit(self, train: GWDataset, validation: GWDataset, on_epoch_end=None) -> dict:

        #---------------------------------------------
        p = self.params
        _check_dataset(train)

        self.geometry = train.geometry
        self.pairs    = [(a, s) for (i, a) in enumerate(p["transducers"]) for s in p["transducers"][i + 1:]]
        self.channels = [self.geometry.channel_of(a, s, reciprocal=True) for (a, s) in self.pairs]

        missing = [pr for (pr, c) in zip(self.pairs, self.channels) if c is None]
        if missing:
            raise ValueError(f"[TVDI_CNN] paths missing in the dataset : {missing} -- load every channel (channels = null)")

        self.f0 = float(p["f0_hz"]) if p["f0_hz"] else float(train.meta["signal_freq"].iloc[0])

        #-------------------- baseline bank : first healthy training signals (chronological)
        healthy = np.flatnonzero(train.y == 0)
        healthy = healthy[np.argsort(_time_order(train)[healthy], kind="stable")]
        n_bank  = max(1, int(round(p["bank_fraction"] * len(healthy))))

        (bank_X, self.fs_out) = self._signals(train.subset(healthy[:n_bank]))
        self.bank             = BaselineBank(bank_X, _temperature(train)[healthy[:n_bank]],
                                             mode=p["baseline_mode"], k=p["obs_k"], metric=p["obs_metric"],
                                             max_stretch=p["bss_max_stretch"])

        samples = np.concatenate([np.flatnonzero(train.y == 1), healthy[n_bank:] if p["include_healthy"] else []]).astype(int)

        #-------------------- features and labels
        (X_tr, y_tr) = (self._features(train.subset(samples)), self._labels(train.subset(samples)))

        if p["symmetry_augment"]:
            (X_tr, y_tr) = self._augment(X_tr, y_tr)

        if validation is not None and not p["include_healthy"]:
            validation = validation.subset(validation.y == 1)                 # same content as the training set

        if validation is not None and len(validation.X):
            val_set = (self._flat(self._features(validation)), self._labels(validation))
        else:
            val_set = None

        #-------------------- ensemble
        self.task     = Regression()
        self.ensemble = []
        histories     = []

        for k in range(p["n_models"]):

            (model, hist) = train_model(model_cls    = self.model_cls(),
                                        params       = p,
                                        task         = self.task,
                                        train        = (self._flat(X_tr), y_tr),
                                        validation   = val_set,
                                        train_config = self.train_config,
                                        seed         = self.seed * 1000 + k,
                                        device       = self.device,
                                        on_epoch_end = on_epoch_end if k == 0 else None,
                                        verbose      = self.verbose)
            self.ensemble.append(model)
            histories.append(hist)

        return {"members"        : histories,
                "train_loss"     : histories[0]["train_loss"],
                "val_loss"       : histories[0]["val_loss"],
                "best_val_loss"  : float(np.mean([h["best_val_loss"] for h in histories])),
                "n_train"        : int(len(X_tr)),
                "valid_symmetries": self.symmetries if p["symmetry_augment"] else ["id"]}

    #================================================================================#
    def predict(self, ds: GWDataset) -> Prediction:

        #---------------------------------------------
        X    = self._flat(self._features(ds))
        outs = np.stack([predict(m, self.task, X, self.device) for m in self.ensemble])     # (K, n, 2)
        out  = outs.mean(axis=0)

        positions = out * np.asarray(self.geometry.size, dtype=float)[None, :]
        scores    = np.linalg.norm(out, axis=1)

        return Prediction(scores=scores, positions=positions)

    #================================================================================#
    def models(self) -> dict:

        return {f"member{k}": m for (k, m) in enumerate(getattr(self, "ensemble", []))}

    #================================================================================#
    def _signals(self, ds: GWDataset) -> tuple[np.ndarray, float]:

        """
        Signals of the selected paths, cropped and decimated -- (n, P, N)
        """

        #---------------------------------------------
        p = self.params
        return crop_and_decimate(ds.X[:, self.channels, :], ds.fs, p["t_start_us"], p["t_len_us"], p["decim"])

    #================================================================================#
    def _features(self, ds: GWDataset) -> np.ndarray:

        """
        TVDI of every path of every signal of `ds` -- (n, P, M)
        """

        #---------------------------------------------
        p          = self.params
        (S, fs)    = self._signals(ds)
        temps      = _temperature(ds)

        feats = [tvdi(x, self.bank.select(x, t), fs, self.f0, p["n_cycles"], tuple(p["band"]), p["di_type"], p["log_tvdi"])
                 for (x, t) in zip(S, temps)]

        return np.stack(feats) if feats else np.empty((0, len(self.pairs), 0), dtype=np.float32)

    #================================================================================#
    def _labels(self, ds: GWDataset) -> np.ndarray:

        """
        Normalized positions -- healthy (or unknown position) -> (0, 0)
        """

        #---------------------------------------------
        y = ds.positions / np.asarray(self.geometry.size, dtype=float)[None, :]
        return np.where(np.isfinite(y), y, 0.0).astype(np.float32)

    #================================================================================#
    @staticmethod
    def _flat(X: np.ndarray) -> np.ndarray:

        return X.reshape(len(X), 1, -1)

    #================================================================================#
    def _augment(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

        """
        Training set x (number of valid symmetries) : path permutation + transformed position
        """

        #---------------------------------------------
        self.symmetries = [k for k in SYMMETRIES if _transducer_map(self.geometry, k, self.params["transducers"]) is not None]

        (Xs, ys) = ([], [])
        healthy  = np.all(y == 0, axis=1)

        for k in self.symmetries:

            perm = _pair_permutation(self.geometry, k, self.pairs, self.params["transducers"])
            yk   = np.array([_transform_point(pt, k, (1.0, 1.0)) for pt in y], dtype=np.float32)
            yk[healthy] = 0.0

            Xs.append(X[:, perm])
            ys.append(yk)

        if self.verbose:
            print(f" -> [TVDI_CNN] symmetries : {self.symmetries} -> {len(X)} x {len(self.symmetries)} training samples")

        return (np.concatenate(Xs), np.concatenate(ys))

#============================================================================================================================#
#--------------------------------------------------------- FUNCTION ---------------------------------------------------------#
#============================================================================================================================#
def _check_dataset(ds: GWDataset) -> None:

    #---------------------------------------------
    if ds.geometry is None or not ds.geometry.pairs:
        raise ValueError("[TVDI_CNN] needs the dataset geometry (transducer coordinates and channel pairs)")

    if not ds.fs:
        raise ValueError("[TVDI_CNN] needs the sampling frequency of the dataset (ds.fs)")

#================================================================================#
def _temperature(ds: GWDataset) -> np.ndarray:

    if "temperature" in ds.meta:
        return ds.meta["temperature"].to_numpy(dtype=float)

    return np.full(len(ds.X), np.nan)

#================================================================================#
def _time_order(ds: GWDataset) -> np.ndarray:

    """
    Rank of each signal in time (timestamp if known, row order otherwise)
    """

    #---------------------------------------------
    if "timestamp" in ds.meta:
        return ds.meta["timestamp"].astype(str).rank(method="first").to_numpy()

    return np.arange(len(ds.X), dtype=float)

#================================================================================#
def _transform_point(xy, kind: str, size) -> tuple:

    (x, y) = xy
    (W, H) = size

    return {"id": (x, y), "mx": (W - x, y), "my": (x, H - y), "r180": (W - x, H - y)}[kind]

#================================================================================#
def _transducer_map(geometry, kind: str, transducers) -> dict | None:

    """
    {transducer : transducer at the transformed location}, None if the set is not invariant
    """

    #---------------------------------------------
    coords = {t: np.asarray(xy, dtype=float) for (t, xy) in geometry.transducers.items()}
    out    = {}

    for t in transducers:

        target = np.asarray(_transform_point(coords[t], kind, geometry.size))
        match  = [u for u in transducers if np.allclose(coords[u], target, atol=1e-6)]

        if not match:
            return None

        out[t] = match[0]

    return out

#================================================================================#
def _pair_permutation(geometry, kind: str, pairs: list, transducers) -> np.ndarray:

    """
    perm such that X_new[:, i] = X_old[:, perm[i]] for the symmetry `kind` (unordered pairs, reciprocity)
    """

    #---------------------------------------------
    m    = _transducer_map(geometry, kind, transducers)
    idx  = {frozenset(pr): i for (i, pr) in enumerate(pairs)}
    perm = np.empty(len(pairs), dtype=int)

    for (i, (a, s)) in enumerate(pairs):
        perm[idx[frozenset((m[a], m[s]))]] = i

    return perm