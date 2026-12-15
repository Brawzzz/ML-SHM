"""
Data augmentation of guided-wave signals.

The augmentation is applied AFTER the split and BEFORE the normalization :

    split (original signals) -> augment each set -> fit scaler on augmented train -> transform

so that all the copies of one signal stay in the same set (no leakage between Train | Validation | Test).

Structure
----------
    - transforms : functions f(X, rng, **params) -> X_new, same shape (n, C, L), one random draw per call
                   registered in AUGMENTATIONS (key = name used in the config)

    - augment()  : generic function that creates `n_copies` transformed copies of each signal
                   with any transform of AUGMENTATIONS

    - augmented_index() : position of the source signal and copy id of every augmented sample

    - augment_dataset() : augment() applied to a whole GWDataset (meta, positions, groups follow their source)

Methods
----------
    "white_noise" : additive white noise scaled by the peak amplitude of each signal
                    Sawant et al. 2023 (Ultrasonics 130, 106931) -- Eq. (8)

Config (section "augmentation" of a run)
----------
    "augmentation" : {
        "method"        : "white_noise",                                 # null = no augmentation
        "params"        : {"beta": 0.001},                               # transform parameters
        "copies"        : {"train": 50, "validation": 50, "test": 10},   # copies per signal, 0 = set left unchanged
        "keep_original" : false                                          # also keep the clean signal
    }
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import numpy as np

from .GWDataset import GWDataset


#============================================================================================================================#
#--------------------------------------------------------- CONSTANT ---------------------------------------------------------#
#============================================================================================================================#
SETS       = ("train", "validation", "test")
CHUNK_SIZE = 1024                               # number of copies transformed at once (bounds the memory used)


#============================================================================================================================#
#-------------------------------------------------------- TRANSFORMS --------------------------------------------------------#
#============================================================================================================================#
def white_noise(X    : np.ndarray,
                rng  : np.random.Generator,
                beta : float = 0.001,
                peak : str   = "max") -> np.ndarray:

    """
    Additive white noise scaled by the peak amplitude of each signal -- Sawant et al. 2023, Eq. (8) :

        s_n(t) = s(t) + beta * max(s(t)) * w(t)          w(t) ~ N(0, 1)

    The peak is computed per signal AND per channel (each actuator-receiver path has its own amplitude).
    Sawant et al. use beta = 0.001 (SNR ~ 50 dB, typical of GW-SHM).

    Args
    ----------
    X    : (np.ndarray) signals -- shape (n, C, L)
    rng  : (np.random.Generator) random generator
    beta : (float) noise scaling factor beta_n -- defaults 0.001
    peak : (str) peak amplitude definition -- defaults "max"
                "max"    -> max(s(t))   (Eq. 8 as written)
                "absmax" -> max(|s(t)|) (robust if the signal is mostly negative)

    Returns
    ----------
    X_noisy : (np.ndarray) noisy signals, same shape and dtype as X
    """

    #---------------------------------------------
    if beta < 0:
        raise ValueError(f"beta must be >= 0 : {beta}")

    if peak == "max":
        amplitude = X.max(axis=-1, keepdims=True)

    elif peak == "absmax":
        amplitude = np.abs(X).max(axis=-1, keepdims=True)

    else:
        raise ValueError(f"unknown peak definition : {peak} (expected 'max' or 'absmax')")

    #--------------------
    w = rng.standard_normal(X.shape, dtype=np.float32)

    return (X + beta * amplitude * w).astype(X.dtype, copy=False)


#============================================================================================================================#
#--------------------------------------------------------- FUNCTION ---------------------------------------------------------#
#============================================================================================================================#
AUGMENTATIONS = {
    "white_noise" : white_noise,
}

#================================================================================#
def augmented_index(n_signals     : int,
                    n_copies      : int,
                    keep_original : bool = False) -> tuple[np.ndarray, np.ndarray]:

    """
    Layout of an augmented set : the samples of one source signal are contiguous

        keep_original = False : [s0_c1, ..., s0_cN, s1_c1, ..., s1_cN, ...]
        keep_original = True  : [s0, s0_c1, ..., s0_cN, s1, s1_c1, ...]

    Args
    ----------
    n_signals     : (int) number of source signals
    n_copies      : (int) number of transformed copies per signal (0 -> set unchanged)
    keep_original : (bool) whether the clean signal is kept before its copies

    Returns
    ----------
    (source, copy) : (tuple)
                     source -> (np.ndarray) position of the source signal of every sample -- shape (n_samples,)
                     copy   -> (np.ndarray) copy id of every sample : 0 = original, 1..N = transformed copy
    """

    #---------------------------------------------
    if n_copies < 0:
        raise ValueError(f"n_copies must be >= 0 : {n_copies}")

    if n_copies == 0:
        return (np.arange(n_signals), np.zeros(n_signals, dtype=int))

    first    = 0 if keep_original else 1
    per_sig  = np.arange(first, n_copies + 1)

    source = np.repeat(np.arange(n_signals), len(per_sig))
    copy   = np.tile(per_sig, n_signals)

    return (source, copy)

#================================================================================#
def copies_per_signal(n_copies : int, keep_original : bool = False) -> int:

    """
    Number of samples generated from ONE source signal (size factor of an augmented set)

        n_copies = 0 -> 1 (set unchanged) | otherwise n_copies (+ 1 if keep_original)
    """

    #---------------------------------------------
    if n_copies == 0:
        return 1

    return n_copies + int(bool(keep_original))

#================================================================================#
def augment(X             : np.ndarray,
            y             : np.ndarray,
            n_copies      : int,
            method        : str  = "white_noise",
            params        : dict = None,
            keep_original : bool = False,
            seed          : int  = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    """
    Create `n_copies` transformed copies of every signal of X with the transform `method`.
    Labels are copied from the source signal.

    Args
    ----------
    X             : (np.ndarray) signals -- shape (n, C, L) or (n, L)
    y             : (np.ndarray) labels -- shape (n,)
    n_copies      : (int) number of copies per signal -- 0 -> X and y returned unchanged
    method        : (str) key of AUGMENTATIONS -- defaults "white_noise"
    params        : (dict) parameters of the transform -- e.g. {"beta": 0.001}
    keep_original : (bool) also keep the clean signal (before its copies) -- defaults False (as Sawant et al.)
    seed          : (int) seed of the random generator -- defaults None

    Returns
    ----------
    (X_aug, y_aug, source) : (tuple)
                             X_aug  -> (np.ndarray) augmented signals -- shape (n * (n_copies [+1]), C, L)
                             y_aug  -> (np.ndarray) labels of the augmented signals
                             source -> (np.ndarray) position in X of the source signal of each sample

    Example
    ----------
        (X_aug, y_aug, src) = augment(X, y, n_copies=50, method="white_noise", params={"beta": 1e-3}, seed=0)
    """

    #---------------------------------------------
    if method not in AUGMENTATIONS:
        raise ValueError(f"unknown augmentation : {method} (available : {list(AUGMENTATIONS)})")

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)

    if len(X) != len(y):
        raise ValueError(f"X and y must have the same length : {len(X)} != {len(y)}")

    (source, copy) = augmented_index(len(X), n_copies, keep_original)

    if n_copies == 0:
        return (X, y, source)

    #---------------------------------------------
    transform = AUGMENTATIONS[method]
    params    = params or {}
    rng       = np.random.default_rng(seed)

    X_aug = X[source]                                         # new array, clean copies
    todo  = np.flatnonzero(copy > 0)                          # samples to transform

    for start in range(0, len(todo), CHUNK_SIZE):

        ids        = todo[start : start + CHUNK_SIZE]
        X_aug[ids] = transform(X_aug[ids], rng, **params)

    return (X_aug, y[source], source)

#================================================================================#
def augment_dataset(ds            : GWDataset,
                    n_copies      : int,
                    method        : str  = "white_noise",
                    params        : dict = None,
                    keep_original : bool = False,
                    seed          : int  = None) -> GWDataset:

    """
    augment() applied to a GWDataset : every row of meta, positions and groups is copied from its source signal.
    A column "copy" (0 = original) and "source" (row of the source signal in `ds`) are added to meta.

    Args
    ----------
    ds : (GWDataset) set to augment (train, validation or test)
    others : see augment()

    Returns
    ----------
    ds_aug : (GWDataset) augmented set -- `ds` itself if n_copies = 0
    """

    #---------------------------------------------
    if n_copies == 0:
        return ds

    (X_aug, _, source) = augment(ds.X, ds.y, n_copies, method, params, keep_original, seed)
    (_, copy)          = augmented_index(len(ds.X), n_copies, keep_original)

    meta = ds.meta.iloc[source].reset_index(drop=True) if len(ds.meta) else ds.meta.copy()
    meta = meta.assign(source=source, copy=copy)

    return GWDataset(name      = ds.name,
                     X         = X_aug,
                     y         = ds.y[source],
                     groups    = ds.groups[source],
                     meta      = meta,
                     positions = ds.positions[source],
                     geometry  = ds.geometry,
                     fs        = ds.fs)

#================================================================================#
def is_enabled(aug_config : dict | None) -> bool:

    """
    True if the "augmentation" section of a config asks for at least one copy

    Args
    ----------

    Returns
    ----------

    """

    #---------------------------------------------
    if not aug_config or not aug_config.get("method"):
        return False

    return any(int(n) > 0 for n in aug_config.get("copies", {}).values())

#================================================================================#
def check_config(aug_config : dict) -> None:

    """
    Check if the "augmentation" section of a config is correct (method name, number of copies)

    Args
    ----------
    aug_config : (dict) "augmentation" section of the config
    """

    #---------------------------------------------
    method = aug_config.get("method")

    if (method is not None) and (method not in AUGMENTATIONS):
        raise ValueError(f"augmentation.method neither NULL or in {list(AUGMENTATIONS)} : {method}")

    #--------------------
    for (name, n) in aug_config.get("copies", {}).items():

        if name not in SETS:
            raise ValueError(f"unknown augmentation.copies set : {name} (expected in {SETS})")

        if not isinstance(n, int) or n < 0:
            raise ValueError(f"augmentation.copies.{name} must be an int >= 0 : {n}")

#================================================================================#
def describe(aug_config : dict, sizes : dict) -> str:

    """
    Description of the augmentation applied to the sets

    Args
    ----------
    aug_config : (dict) "augmentation" section of the config
    sizes      : (dict) {set name : (n_before, n_after)}

    Example
    ----------
        -> augmentation white_noise {'beta': 0.001} : 
            train 224 -> 11200 | validation 77 -> 3850 | test 20 -> 200
    """

    #---------------------------------------------
    if not is_enabled(aug_config):
        return " -> no augmentation"

    parts = [f"{name} {before} -> {after}" for (name, (before, after)) in sizes.items()]

    desc = f" -> augmentation {aug_config['method']} {aug_config.get('params', {})} : " + " | ".join(parts)
    return desc
