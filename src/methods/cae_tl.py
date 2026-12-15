"""
CAE-TL : one convolutional autoencoder PER actuator-receiver path, with transfer learning between paths.

    "Unsupervised learning framework for temperature compensated damage identification and localization
     in ultrasonic guided wave SHM with transfer learning"

    fit
    ----------
        1. base path    : a CAE is trained from scratch on its healthy training signals
        2. other paths  : transfer = True  -> weights of the base CAE loaded, `freeze` sub-modules frozen,
                                              remaining layers fine-tuned (`finetune` overrides lr, epochs ...)
                          transfer = False -> one CAE trained from scratch per path
        3. path threshold : alarm threshold of each path on its HEALTHY VALIDATION scores (path_threshold)

    predict
    ----------
        path_scores (n, P) : reconstruction error of each path divided by its threshold (> 1 = alarm on the path)
        scores      (n,)   : fusion of the path scores -- "max" | "mean"
        positions   (n, 2) : localization = "rapid" -> RAPID imaging (Zhao et al. 2007) of the path scores :
                             each path contributes to the points near its actuator-sensor line,
                             position = maximum of the image

This replaces run_paths.py : the per-path runs, the CSV collection and the transfer-learning bookkeeping
are now inside ONE method, evaluated like any other.
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import numpy as np

from data import GWDataset
from evaluation.detection import select_threshold

from .base import Method, Prediction
from .cae import CAEMethod


#============================================================================================================================#
#--------------------------------------------------------- CONSTANT ---------------------------------------------------------#
#============================================================================================================================#
FINETUNE_KEYS = ("lr", "batch_size", "optimizer", "weight_decay", "epochs", "patience")


#============================================================================================================================#
#---------------------------------------------------------- CLASS -----------------------------------------------------------#
#============================================================================================================================#
class CAETransfer(Method):

    #---------------------------------------------
    NAME     = "CAE_TL"
    TASKS    = ("detection",)
    TRAIN_ON = "healthy"
    MODEL    = "CAE"

    DEFAULTS = {
        **CAEMethod.DEFAULTS,

        #-------------------- paths
        "paths"          : None,            # channel indices of X to use -- None : every channel
        "base_path"      : None,            # source path : channel index of X (int) or transducer pair [Ta, Ts]
                                            #   None -> first used path

        #-------------------- transfer learning
        "transfer"       : True,            # False : every path trained from scratch
        "freeze"         : ["encoder", "to_latent", "from_latent"],
        "finetune"       : {},              # overrides for the fine-tuned paths : lr, batch_size, optimizer,
                                            #   weight_decay, epochs, patience

        #-------------------- fusion
        "path_threshold" : {"method": "mean_std", "value": 3.0},
        "fusion"         : "max",           # global score from the path scores : "max" | "mean"

        #-------------------- localization
        "localization"   : None,            # None | "rapid"
        "rapid_beta"     : 1.05,            # size of the elliptical influence zone of a path
        "grid_step_mm"   : 5.0,             # resolution of the image
    }

    #================================================================================#
    @property
    def tasks(self) -> tuple:

        return ("detection", "localization") if self.params["localization"] else ("detection",)

    #================================================================================#
    def fit(self, train: GWDataset, validation: GWDataset, on_epoch_end=None) -> dict:

        """
        Train one CAE per path (base path first), then the alarm threshold of each path
        """

        #---------------------------------------------
        p = self.params
        _check(p)

        self.paths    = list(range(train.n_channels)) if p["paths"] is None else [int(c) for c in p["paths"]]
        self.geometry = train.geometry.select(self.paths) if (train.geometry is not None and train.geometry.pairs) else None

        base  = resolve_base_path(p["base_path"], self.paths, train.geometry)
        order = [base] + [c for c in self.paths if c != base]

        #-------------------- network parameters of every path, overrides for the fine-tuned ones
        net_params = {k: v for (k, v) in p.items() if k in CAEMethod.all_defaults()}
        finetune   = dict(p["finetune"] or {})
        ft_loop    = {k: finetune.pop(k) for k in ("epochs", "patience") if k in finetune}

        self.path_methods = {}
        history           = {"paths": {}, "base_path": base}

        #---------------------------------------------
        for (n, c) in enumerate(order):

            is_base   = (c == base)
            role      = "base" if is_base else ("finetuned" if p["transfer"] else "single")
            pair      = train.geometry.pairs[c] if (train.geometry is not None and train.geometry.pairs) else None

            if self.verbose:
                print(f" -> [CAE_TL] path {c} {_pair_str(pair)} [{role}] ({n + 1}/{len(order)})")

            #--------------------
            if role == "finetuned":
                method = CAEMethod({**net_params, **finetune}, {**self.train_config, **ft_loop}, self.device, self.seed, self.verbose)
                hist   = method.fit(train.select_channels([c]), validation.select_channels([c]),
                                    init_state = self.path_methods[base].model.state_dict(),
                                    freeze     = p["freeze"])
            else:
                method = CAEMethod(net_params, self.train_config, self.device, self.seed, self.verbose)
                hist   = method.fit(train.select_channels([c]), validation.select_channels([c]),
                                    on_epoch_end = on_epoch_end if is_base else None)

            self.path_methods[c]  = method
            history["paths"][c]   = {**hist, "role": role}

        #-------------------- alarm threshold of each path, on its healthy validation scores
        val_scores           = self._raw_scores(validation)
        self.path_thresholds = np.array([select_threshold(val_scores[:, i], validation.y, **p["path_threshold"])
                                         for i in range(len(self.paths))])

        history["best_val_loss"] = float(np.mean([h["best_val_loss"] for h in history["paths"].values()]))

        return history

    #================================================================================#
    def _raw_scores(self, ds: GWDataset) -> np.ndarray:

        """
        Reconstruction error of every path -- shape (n, P), columns in the order of self.paths
        """

        #---------------------------------------------
        return np.stack([self.path_methods[c].predict(ds.select_channels([c])).scores for c in self.paths], axis=1)

    #================================================================================#
    def predict(self, ds: GWDataset) -> Prediction:

        #---------------------------------------------
        path_scores = self._raw_scores(ds) / self.path_thresholds[None, :]

        if self.params["fusion"] == "max":
            scores = path_scores.max(axis=1)
        else:
            scores = path_scores.mean(axis=1)

        positions = self._rapid(path_scores) if self.params["localization"] == "rapid" else None

        return Prediction(scores=scores, path_scores=path_scores, positions=positions)

    #================================================================================#
    def _rapid(self, path_scores: np.ndarray) -> np.ndarray:

        """
        RAPID imaging : I(x) = sum_p w_p R_p(x),   R_p(x) = (beta - RD_p(x)) / (beta - 1) if RD_p(x) < beta else 0
                        RD_p(x) = (|a_p - x| + |x - s_p|) / |a_p - s_p|        (a_p, s_p : actuator, sensor)
        w_p = path score above its alarm level (path_score - 1, >= 0) -- path_score if no path is in alarm
        """

        #---------------------------------------------
        if self.geometry is None:
            raise ValueError("[CAE_TL] localization 'rapid' needs the dataset geometry (transducer pairs)")

        (W, H) = self.geometry.size
        step   = self.params["grid_step_mm"]
        beta   = self.params["rapid_beta"]

        (gx, gy) = np.meshgrid(np.arange(0, W + 1e-9, step), np.arange(0, H + 1e-9, step))
        grid     = np.stack([gx.ravel(), gy.ravel()], axis=1)                            # (G, 2)

        (act, sen) = self.geometry.path_coords()                                         # (P, 2)
        d_as = np.linalg.norm(act - sen, axis=1)[:, None]
        rd   = (np.linalg.norm(act[:, None] - grid[None], axis=2) +
                np.linalg.norm(grid[None] - sen[:, None], axis=2)) / d_as                 # (P, G)
        R    = np.clip((beta - rd) / (beta - 1), 0, None)

        #--------------------
        w     = np.clip(path_scores - 1.0, 0, None)
        quiet = w.sum(axis=1) == 0
        w[quiet] = path_scores[quiet]

        image = w @ R                                                                    # (n, G)

        return grid[np.argmax(image, axis=1)]

    #================================================================================#
    def models(self) -> dict:

        if not hasattr(self, "path_methods"):
            return {}

        return {f"path{c}": m.model for (c, m) in self.path_methods.items()}

#============================================================================================================================#
#--------------------------------------------------------- FUNCTION ---------------------------------------------------------#
#============================================================================================================================#
def _check(p: dict) -> None:

    """
    Validation of the CAE_TL parameters
    """

    #---------------------------------------------
    unknown = set(p["finetune"] or {}) - set(FINETUNE_KEYS)

    if unknown:
        raise ValueError(f"[CAE_TL] unknown finetune key(s) : {sorted(unknown)} (expected in {FINETUNE_KEYS})")

    if p["transfer"] and not p["freeze"]:
        raise ValueError("[CAE_TL] transfer = true with an empty freeze list : nothing transferred")

    if p["fusion"] not in ("max", "mean"):
        raise ValueError(f"[CAE_TL] fusion must be 'max' or 'mean' : {p['fusion']}")

    if p["localization"] not in (None, "rapid"):
        raise ValueError(f"[CAE_TL] localization must be null or 'rapid' : {p['localization']}")

#================================================================================#
def _pair_str(pair) -> str:

    return f"(T{pair[0]} -> T{pair[1]})" if pair is not None else ""

#================================================================================#
def resolve_base_path(base_path, paths: list[int], geometry) -> int:

    """
    Channel index of the base (source) path for transfer learning.

    Args
    ----------
    base_path : (int | list | str | None) channel index of X (e.g. 12),
                or actuator-sensor pair (e.g. [3, 7] or "3-7" / "P3-7")  -- None -> first path
    paths     : (list[int]) used channel indices
    geometry  : (Geometry | None) pairs of the channels

    Returns
    ----------
    path : (int) channel index of the base path, element of `paths`
    """

    #---------------------------------------------
    if base_path is None:
        return paths[0]

    if isinstance(base_path, str):
        base_path = [int(t) for t in base_path.replace("P", "").split("-")]

    #-------------------- channel index
    if isinstance(base_path, (int, np.integer)):

        if int(base_path) not in paths:
            raise ValueError(f"base_path {base_path} not in the used paths {paths}")

        return int(base_path)

    #-------------------- pair
    if geometry is None or not geometry.pairs:
        raise ValueError("base_path given as a pair but the dataset has no channel pairs : give a channel index")

    pair = tuple(int(t) for t in base_path)
    c    = geometry.channel_of(*pair, reciprocal=False)

    if c is None or c not in paths:
        raise ValueError(f"base_path {list(pair)} : pair not found among the used paths")

    return c
