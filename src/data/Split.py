"""
Splits of a GWDataset into Train | Validation | Test sets.

A split only stores row indices. The way the sets are built is the PROTOCOL (config section "protocol") :

    "random" | "group"   : ratio split, healthy and damaged signals split separately
                           "group" keeps the signals of an acquisition block (ds.groups) in the same set
    "temperature"        : test = every signal whose temperature is in `test_bands` (unseen temperatures)
    "leave_position_out" : one split (fold) per damage position : test = that position (+ healthy test signals)
                           -> real localization test : the position is never seen during training

The content of Train depends on the METHOD (Method.TRAIN_ON) :

    "healthy" : unsupervised methods (CAE, AE, CAE-TL) -- damaged signals never in Train
    "all"     : supervised methods (TVDI + CNN) -- damaged signals in Train too

make_splits() returns a LIST of Splits (one per fold), so that the runner handles every protocol the same way.
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import os
import itertools
import numpy as np

from dataclasses import dataclass
from sklearn.model_selection import GroupShuffleSplit

from .GWDataset import GWDataset
from . import augmentation as aug

#============================================================================================================================#
#--------------------------------------------------------- CONSTANT ---------------------------------------------------------#
#============================================================================================================================#
SPLIT_METHODS = ("group", "random")
PROTOCOLS     = ("random", "group", "temperature", "leave_position_out")
TRAIN_ON      = ("healthy", "all")


#============================================================================================================================#
#---------------------------------------------------------- CLASS -----------------------------------------------------------#
#============================================================================================================================#
@dataclass
class Splits:

    """
    This class splits the loaded data in : Train | Validation | Test set

    It does not contain the raw signals - only the row indices of the data file to minimize the used memory

    Attributes
    ----------
    train        : indices of the training signals (healthy only if train_on = "healthy")
    validation   : indices of healthy (+ damaged) signals
    test         : indices of healthy + damaged signals never seen before
    method       : "group"  -> the signals of a block (ds.groups) are always in the same set
                   "random" -> each signal is assigned independently (blocks can be shared)
    protocol     : protocol that built the split (see module doc)
    name         : name of the fold -- e.g. "all", "D04" (leave_position_out)
    train_on     : "healthy" | "all"
    """

    #---------------------------------------------
    train        : np.ndarray
    validation   : np.ndarray
    test         : np.ndarray
    method       : str = "group"
    protocol     : str = "random"
    name         : str = "all"
    train_on     : str = "healthy"

    #================================================================================#
    def check(self, ds : GWDataset) -> None:

        """
        Check the coherence of a splits :

            1 - only healthy signals in train (train_on = "healthy")
            2 - no overlap between train | validation | test sets
            3 - no block shared between sets (only for protocol "group")

        Args
        ----------
        ds : loaded guided wave dataset
        """

        #---------------------------------------------
        if (self.train_on == "healthy") and ds.y[self.train].any():
            raise AssertionError("train set contains damaged signals")

        train_set      = set(self.train)
        validation_set = set(self.validation)
        test_set       = set(self.test)

        if (train_set & validation_set) or (train_set & test_set) or (validation_set & test_set):
            raise AssertionError("train | validation | test indices overlap")

        if (self.method == "random") or (self.protocol not in ("random", "group")):
            return

        #---------------------------------------------
        sets = {"train" : self.train, "validation" : self.validation, "test" : self.test}

        for (label, class_name) in ((0, "healthy"), (1, "damaged")):

            blocks = {name : set(ds.groups[idx[ds.y[idx] == label]]) for (name, idx) in sets.items()}

            for (a, b) in itertools.combinations(blocks, 2):
                shared = blocks[a] & blocks[b]
                if shared:
                    raise AssertionError(f"{class_name} blocks shared between {a} and {b} : {sorted(shared)}")

    #================================================================================#
    def datasets(self, ds: GWDataset) -> tuple[GWDataset, GWDataset, GWDataset]:

        """
        (train, validation, test) GWDataset objects of this split
        """

        return (ds.subset(self.train), ds.subset(self.validation), ds.subset(self.test))

    #================================================================================#
    def describe(self, ds: GWDataset, augmentation: dict = None) -> str:

        """
        This method return a string that describe a Split e.g.:

        With an active augmentation config, a second table gives the sizes of the sets
        after augmentation (see data.augmentation) -- percentages relative to the augmented totals

        Example:
        ----------
            //-------------------- Split of UTAH dataset --------------------//
            Train      : healthy  16030 ( 80.1 %) | damaged      0 (  0.0 %) | blocks   324
            Validation : healthy   1976 (  9.9 %) | damaged  27451 ( 69.9 %) | blocks   594
            Test       : healthy   2016 ( 10.1 %) | damaged  11810 ( 30.1 %) | blocks   279

        Args
        ----------
        ds           : (GWDataset) loaded guided wave dataset
        augmentation : (dict) "augmentation" section of the config -- defaults None (no second table)

        Return:
        ----------
        desc : (str) description of a Split
        """

        #---------------------------------------------
        sets = (("Train", "train", self.train), ("Validation", "validation", self.validation), ("Test", "test", self.test))

        lines = []
        lines.append(f"//------------- Split of {ds.name} dataset ({self.protocol} | {self.method} | fold {self.name}) -------------//")

        for (label, _, idx) in sets:

            n_healthy   = _count(ds, idx, 0)
            n_damaged   = _count(ds, idx, 1)
            pct_healthy = 100 * n_healthy / max((ds.y == 0).sum(), 1)
            pct_damaged = 100 * n_damaged / max((ds.y == 1).sum(), 1)
            n_blocks    = len(np.unique(ds.groups[idx]))

            line = (f"{label:<10} : healthy {n_healthy:>6} ({pct_healthy:5.1f} %) | "
                    f"damaged {n_damaged:>6} ({pct_damaged:5.1f} %)")

            if self.method == "group":
                line += f" | blocks {n_blocks:>5}"

            lines.append(line)

        #-------------------------
        if self.method == "group":

            blocks_per_set = [set(ds.groups[idx]) for idx in (self.train, self.validation, self.test)]
            all_blocks     = set.union(*blocks_per_set)
            n_shared       = sum(1 for b in all_blocks if sum(b in s for s in blocks_per_set) > 1)

            lines.append(f"\nshared blocks : {n_shared} / {len(all_blocks)}")

        #------------------------- AUGMENTATION -------------------------#
        if aug.is_enabled(augmentation):

            factors = {key : aug.copies_per_signal(n_copies      = augmentation["copies"].get(key, 0),
                                                   keep_original = augmentation.get("keep_original", False))
                       for (_, key, _) in sets}

            total_healthy = max(sum(factors[key] * _count(ds, idx, 0) for (_, key, idx) in sets), 1)
            total_damaged = max(sum(factors[key] * _count(ds, idx, 1) for (_, key, idx) in sets), 1)

            title = f" Augmentation : {augmentation['method']} {augmentation.get('params', {})} "
            lines.append(f"\n//{title.center(len(lines[0]) - 4, '-')}//")

            #-------------------------
            for (label, key, idx) in sets:

                n_healthy = factors[key] * _count(ds, idx, 0)
                n_damaged = factors[key] * _count(ds, idx, 1)

                lines.append(f"{label:<10} : healthy {n_healthy:>6} ({100 * n_healthy / total_healthy:5.1f} %) | "
                             f"damaged {n_damaged:>6} ({100 * n_damaged / total_damaged:5.1f} %) | x {factors[key]}")

            if augmentation.get("keep_original", False):
                lines.append("(original signals included)")

        #-------------------------
        desc = "\n".join(lines) + "\n"

        return desc

    #================================================================================#
    def save(self,
             path : str,
             ds   : GWDataset) -> None:

        """
        Save a split in `path` as .npz file

        Args
        ----------
        path : (str) file path where to save the Split
        ds   : (GWDataset) data stroed in a GWDataset object
        """

        #---------------------------------------------
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        np.savez(path,
                 train      = self.train,
                 validation = self.validation,
                 test       = self.test,
                 method     = self.method,
                 protocol   = self.protocol,
                 name       = self.name,
                 train_on   = self.train_on,
                 y          = ds.y,
                 groups     = ds.groups)

#============================================================================================================================#
#--------------------------------------------------------- FUNCTION ---------------------------------------------------------#
#============================================================================================================================#
def _count(ds : GWDataset, idx, value):
    return int((ds.y[idx] == value).sum())

#================================================================================#
def _empty():
    return np.array([], dtype=int)

#================================================================================#
def load_splits(path : str, ds : GWDataset) -> Splits:

    """
    Load a split from a file in `path`

    Args
    ----------
    path : (str) path to the saved split
    ds   : (GWDataset) splitted dataset

    Return
    ----------
    splits : (Splits) loaded split
    """

    #---------------------------------------------
    split_file = np.load(path)

    same_dataset = ("y" in split_file and "groups" in split_file
                    and np.array_equal(split_file["y"],      ds.y)
                    and np.array_equal(split_file["groups"], ds.groups))

    if not same_dataset:
        raise ValueError(f"split {path} was made on another version of the {ds.name} dataset")

    #-------------------------
    def get(key, default):
        return str(split_file[key]) if key in split_file else default

    splits = Splits(train      = split_file["train"],
                    validation = split_file["validation"],
                    test       = split_file["test"],
                    method     = get("method", "group"),
                    protocol   = get("protocol", "random"),
                    name       = get("name", "all"),
                    train_on   = get("train_on", "healthy"))

    splits.check(ds)

    return splits

#================================================================================#
def make_splits(ds       : GWDataset,
                protocol : dict,
                train_on : str = "healthy",
                seed     : int = 0) -> list[Splits]:

    """
    Build the splits (folds) of `ds` described by the "protocol" section of the config

    Args
    ----------
    ds       : (GWDataset) raw dataset
    protocol : (dict) "protocol" section of the config :
                {"name": "random" | "group" | "temperature" | "leave_position_out",
                 "train_ratio", "validation_ratio", "test_ratio", "damaged_validation_ratio",
                 "test_bands" (temperature), "positions" (leave_position_out, optional)}
    train_on : (str) "healthy" | "all" -- given by the method (Method.TRAIN_ON)
    seed     : (int) random seed

    Returns
    ----------
    folds : (list[Splits]) one Splits per fold
    """

    #---------------------------------------------
    name   = protocol["name"]
    method = "group" if name == "group" else protocol.get("sampling", "random")

    if name not in PROTOCOLS:
        raise ValueError(f"unknown protocol : {name} (expected one of {PROTOCOLS})")

    if train_on not in TRAIN_ON:
        raise ValueError(f"unknown train_on : {train_on} (expected one of {TRAIN_ON})")

    #-------------------------
    if name in ("random", "group"):

        folds = [split(ds            = ds,
                       train_ratio   = protocol["train_ratio"],
                       val_ratio     = protocol["validation_ratio"],
                       test_ratio    = protocol["test_ratio"],
                       dam_val_ratio = protocol.get("damaged_validation_ratio", 0.0),
                       seed          = seed,
                       method        = method,
                       train_on      = train_on)]

    elif name == "temperature":
        folds = [temperature_split(ds, protocol, train_on, seed, method)]

    else:
        folds = leave_position_out(ds, protocol, train_on, seed, method)

    #-------------------------
    for fold in folds:
        fold.check(ds)

    return folds

#================================================================================#
def split(ds            : GWDataset,
          train_ratio   : float = 0.7,
          val_ratio     : float = 0.24,
          test_ratio    : float = 0.06,
          dam_val_ratio : float = 0.0,
          seed          : int   = 0,
          method        : str   = "random",
          train_on      : str   = "healthy") -> Splits:

    """
    Split a guided-wave dataset into Train | Validation | Test sets, by acquisition groups.

    Healthy and damaged signals are split separately, each class with its own ratios :

    |    sets    |  healthy signals  | damaged (train_on = "healthy") | damaged (train_on = "all") |
    |==============================================================================================|
    |   train    |   train_ratio     |               0                |        train_ratio         |
    | validation |    val_ratio      |         dam_val_ratio          |         val_ratio          |
    |   test     |    test_ratio     |       1 - dam_val_ratio        |         test_ratio         |

    method = "random" : each signal is assigned independently, as in a classic random split
                            (e.g. to reproduce papers). Consecutive, almost identical measurements can end up
                            in train AND test : the test scores are then optimistic.

    method = "group" : all the signals of a group (same acquisition period -- ds.groups) go to the same
                       set, so that identical measurements are never on both sides of the split.

    Args
    ----------
    ds            : (GWDataset) raw loaded guided waves dataset
    train_ratio   : (float) proportion of healthy signals in training set   -- default = 0.7
    val_ratio     : (float) proportion of healthy signals in validation set -- default = 0.24
    test_ratio    : (float) proportion of healthy signals in test set       -- default = 0.06
    dam_val_ratio : (float) proportion of damaged signals in validation (train_on = "healthy") -- default = 0
    seed          : (int) random seed -- default = 0
    method        : (str) "group" (by acquisition block) | "random" (signal by signal) -- defaults "random"
    train_on      : (str) "healthy" | "all"

    Returns
    ----------
    split : Split object made with the given parameters
    """

    #---------------------------------------------
    if not 0 < train_ratio < 1:
        raise ValueError(f"train_ratio must be in (0, 1) : {train_ratio}")

    if not 0 <= val_ratio < 1:
        raise ValueError(f"val_ratio must be in [0, 1) : {val_ratio}")

    if not 0 <= test_ratio < 1:
            raise ValueError(f"test_ratio must be in [0, 1) : {test_ratio}")

    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError(f"ratios sum must equal 1.0 (got {train_ratio + val_ratio + test_ratio})")

    if method not in SPLIT_METHODS:
        raise ValueError(f"unknown split method : {method} (expected one of {SPLIT_METHODS})")

    #---------------------------------------------
    healthy_idx = np.flatnonzero(ds.y == 0)
    damaged_idx = np.flatnonzero(ds.y == 1)

    #-------------------------
    if len(healthy_idx) == 0:
        raise ValueError(f"[{ds.name}] No healthy signals found in dataset.")

    if len(damaged_idx) == 0:
        raise ValueError(f"[{ds.name}] No damaged signals found in dataset.")

    healthy_ratios = [train_ratio, val_ratio, test_ratio]

    if train_on == "healthy":
        damaged_ratios = [0.0, dam_val_ratio, 1 - dam_val_ratio]
    else:
        damaged_ratios = healthy_ratios

    #-------------------------
    groups = ds.groups if method == "group" else np.arange(len(ds.y))

    healthy_parts = assign(healthy_idx, groups, healthy_ratios, rng_seed=seed)
    damaged_parts = assign(damaged_idx, groups, damaged_ratios, rng_seed=seed+1)

    #---------------------------------------------
    return Splits(train      = np.sort(np.concatenate([healthy_parts[0], damaged_parts[0]])).astype(int),
                  validation = np.sort(np.concatenate([healthy_parts[1], damaged_parts[1]])).astype(int),
                  test       = np.sort(np.concatenate([healthy_parts[2], damaged_parts[2]])).astype(int),
                  method     = method,
                  protocol   = method,
                  train_on   = train_on)

#================================================================================#
def temperature_split(ds       : GWDataset,
                      protocol : dict,
                      train_on : str,
                      seed     : int,
                      method   : str) -> Splits:

    """
    Test = every signal (healthy and damaged) whose temperature is in protocol["test_bands"]
    -> generalization to temperatures never seen during training.

    The other signals are split into Train | Validation with validation_ratio / (train_ratio + validation_ratio).
    With train_on = "healthy", the damaged signals outside the bands go to Validation.

    protocol["test_bands"] : list of [T_min, T_max[ in °C -- e.g. [[30, 35], [50, 55]]
    """

    #---------------------------------------------
    if "temperature" not in ds.meta:
        raise ValueError(f"[{ds.name}] protocol 'temperature' needs a 'temperature' column in ds.meta")

    T    = ds.meta["temperature"].to_numpy(dtype=float)
    test = np.zeros(len(T), dtype=bool)

    for (lo, hi) in protocol["test_bands"]:
        test |= (T >= lo) & (T < hi)

    #-------------------------
    (train, validation) = _train_validation(ds, np.flatnonzero(~test), protocol, train_on, seed, method)

    return Splits(train      = train,
                  validation = validation,
                  test       = np.flatnonzero(test),
                  method     = method,
                  protocol   = "temperature",
                  name       = "T" + "_".join(f"{lo:g}-{hi:g}" for (lo, hi) in protocol["test_bands"]),
                  train_on   = train_on)

#================================================================================#
def leave_position_out(ds       : GWDataset,
                       protocol : dict,
                       train_on : str,
                       seed     : int,
                       method   : str) -> list[Splits]:

    """
    One fold per left-out damage position (or group of positions) :
        Test       = damaged signals at the left-out position(s) + a test_ratio fraction of the healthy signals
        Train, Val = every other signal

    protocol["positions"] : folds to run -- None : one fold per damage position of the dataset
                            each element is ONE fold, given as :
                                "D4" | "D04" | "dam_D04"          -> damage state (number of the state name)
                                [x, y]                            -> position in mm
                                ["D1", "D2", "D3", "D4"]          -> several positions left out TOGETHER
                            e.g. ["D4"]                      : a single fold, D4 left out
                                 [["D1", "D2", "D3", "D4"]]  : a single fold, the whole D1-D4 cluster left out
    """

    #---------------------------------------------
    if not ds.has_positions:
        raise ValueError(f"[{ds.name}] protocol 'leave_position_out' needs damage positions (ds.positions)")

    damaged   = ds.y == 1
    positions = np.unique(ds.positions[damaged & np.isfinite(ds.positions).all(axis=1)], axis=0)

    if len(positions) < 2:
        raise ValueError(f"[{ds.name}] leave_position_out needs at least 2 damage positions (found {len(positions)})")

    specs = protocol.get("positions") or [list(p) for p in positions]

    #-------------------------
    groups      = ds.groups if method == "group" else np.arange(len(ds.y))
    healthy_idx = np.flatnonzero(ds.y == 0)
    test_h      = assign(healthy_idx, groups, [1 - protocol["test_ratio"], 0.0, protocol["test_ratio"]], rng_seed=seed)[2]

    folds = []
    for spec in specs:

        (at_pos, name) = _fold_mask(ds, spec)

        if not at_pos.any():
            raise ValueError(f"[{ds.name}] leave_position_out : no damaged signal for {spec}")

        if at_pos.sum() == damaged.sum():
            raise ValueError(f"[{ds.name}] leave_position_out : {spec} leaves no damaged signal for training")

        test = np.sort(np.concatenate([np.flatnonzero(at_pos), test_h]))
        rest = np.setdiff1d(np.arange(len(ds.y)), test)

        (train, validation) = _train_validation(ds, rest, protocol, train_on, seed, method)

        folds.append(Splits(train      = train,
                            validation = validation,
                            test       = test,
                            method     = method,
                            protocol   = "leave_position_out",
                            name       = name,
                            train_on   = train_on))

    return folds

#================================================================================#
def _is_coordinate(spec) -> bool:

    return isinstance(spec, (list, tuple, np.ndarray)) and len(spec) == 2 and all(
        isinstance(v, (int, float, np.integer, np.floating)) for v in spec)

#================================================================================#
def _fold_mask(ds: GWDataset, spec) -> tuple[np.ndarray, str]:

    """
    Damaged signals of one fold spec ("D4", [x, y] or a list of them) and the name of the fold
    """

    #---------------------------------------------
    damaged = ds.y == 1

    #-------------------- coordinates
    if _is_coordinate(spec):
        pos = np.asarray(spec, dtype=float)
        return (damaged & np.all(np.isclose(ds.positions, pos), axis=1), _position_name(ds, pos))

    #-------------------- damage state name
    if isinstance(spec, str):

        if "damage_state" not in ds.meta:
            raise ValueError(f"[{ds.name}] position '{spec}' given by name but ds.meta has no 'damage_state' column")

        number = _state_number(spec)
        states = ds.meta["damage_state"].astype(str).map(_state_number).to_numpy()

        return (damaged & (states == number), f"D{number:02d}")

    #-------------------- group of positions left out together
    masks = [_fold_mask(ds, s) for s in spec]
    mask  = np.logical_or.reduce([m for (m, _) in masks])

    return (mask, "+".join(n for (_, n) in masks))

#================================================================================#
def _state_number(name: str) -> int:

    """
    'D4' | 'D04' | 'dam_D04' -> 4  (-1 if the name has no damage number)
    """

    #---------------------------------------------
    import re

    match = re.search(r"D(\d+)", str(name).upper())
    return int(match.group(1)) if match else -1

#================================================================================#
def _position_name(ds: GWDataset, pos: np.ndarray) -> str:

    """
    Name of a fold : damage state of the position if known (e.g. 'dam_D04'), otherwise its coordinates
    """

    #---------------------------------------------
    if "damage_state" in ds.meta:

        mask = np.all(np.isclose(ds.positions, pos), axis=1)
        if mask.any():
            return str(ds.meta["damage_state"].iloc[np.flatnonzero(mask)[0]])

    return f"x{pos[0]:g}_y{pos[1]:g}"

#================================================================================#
def _train_validation(ds       : GWDataset,
                      idx      : np.ndarray,
                      protocol : dict,
                      train_on : str,
                      seed     : int,
                      method   : str) -> tuple[np.ndarray, np.ndarray]:

    """
    Split the indices `idx` (test already removed) into Train | Validation
    """

    #---------------------------------------------
    groups = ds.groups if method == "group" else np.arange(len(ds.y))
    r_val  = protocol["validation_ratio"] / (protocol["train_ratio"] + protocol["validation_ratio"])

    healthy = idx[ds.y[idx] == 0]
    damaged = idx[ds.y[idx] == 1]

    h_parts = assign(healthy, groups, [1 - r_val, r_val, 0.0], rng_seed=seed)

    if train_on == "healthy":
        d_parts = [_empty(), damaged, _empty()]
    else:
        d_parts = assign(damaged, groups, [1 - r_val, r_val, 0.0], rng_seed=seed + 1)

    train      = np.sort(np.concatenate([h_parts[0], d_parts[0]])).astype(int)
    validation = np.sort(np.concatenate([h_parts[1], d_parts[1]])).astype(int)

    return (train, validation)

#================================================================================#
def assign(indices  : list[int],
           groups   : np.ndarray,
           ratios   : list[float] = [80., 10., 10.],
           rng_seed : int = 42):

    """
    Splits data indices into Train | Validation | Test sets
    without separating elements that belong to the same group.

    This function uses a successive approach to ensure there is no
    data leakage between the sets, using two successive GroupShuffleSplits

    Args
    ----------
    indices   : (list[int]) index of a specific class (healthy or damaged)
    groups    : (np.ndarray) Tabs of groups labels corresponding to data.
                The length must at least be equal to the max value in 'indices`.
    ratios    : (lis[int]) wanted amount of the data in each sets
    rng_seed  : (int) random generator seed

    Returns:
    ----------
    list : [train, validation, test] list indicies for the Train, Validation and Test sets
    """

    #---------------------------------------------
    indices = np.asarray(indices, dtype=int)
    if len(indices) == 0:
        return [_empty(), _empty(), _empty()]

    total = sum(ratios)
    (r_train, r_validation, r_test) = (r / total for r in ratios)

    #-------------------------
    if r_train == 0:
        (train_index, tmp_index) = (_empty(), indices)

    elif (r_validation + r_test) == 0:
        (train_index, tmp_index) = indices, _empty()

    else:
        gss1 = GroupShuffleSplit(n_splits     = 1,
                                 test_size    = (r_validation + r_test),
                                 random_state = rng_seed)

        (train_idx,   tmp_idx)   = next(gss1.split(indices, groups=groups[indices]))
        (train_index, tmp_index) = (indices[train_idx], indices[tmp_idx])

    #-------------------------
    if len(tmp_index) == 0:
        (validation_index, test_index) = (_empty(), _empty())

    elif r_validation == 0:
        (validation_index, test_index) = (_empty(), tmp_index)

    elif r_test == 0:
        (validation_index, test_index) = (tmp_index, _empty())

    else:
        gss2 = GroupShuffleSplit(n_splits     = 1,
                                 test_size    = r_test / (r_validation + r_test),
                                 random_state = rng_seed + 1)

        (validation_idx,   test_idx)   = next(gss2.split(tmp_index, groups=groups[tmp_index]))
        (validation_index, test_index) = (tmp_index[validation_idx], tmp_index[test_idx])

    return [np.sort(train_index), np.sort(validation_index), np.sort(test_index)]
