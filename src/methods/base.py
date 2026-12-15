"""
Common interface of every damage detection / localization METHOD.

A method is a complete pipeline : GWDataset -> predictions. It may contain
feature extraction, a scaler, one or several networks, a fusion step ...
The runner (experiments.runner) only calls :

    method = MethodClass(params, train_config, device, seed)
    history = method.fit(train_ds, validation_ds)
    pred    = method.predict(test_ds)             -> Prediction
    method.save(path) / Method.load(path)

Class attributes
----------
NAME         : key of the method in methods.METHODS (used in the config : method.name)
TASKS        : tasks performed -- ("detection",) | ("localization",) | ("detection", "localization")
TRAIN_ON     : "healthy" (unsupervised : damaged signals never in Train) | "all" (supervised)
MODEL        : name of the network in models.MODELS whose DEFAULTS / SEARCH_SPACE are merged
               with the method ones (None if the method has no network or several kinds)
DEFAULTS     : method-level hyperparameters (merged with the model DEFAULTS)
SEARCH_SPACE : method-level search space (merged with the model SEARCH_SPACE)

To add a method :
  1. write a Method subclass (fit, predict, models)
  2. add it to methods.METHODS
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import os
import torch
import numpy as np

from dataclasses import dataclass

from data import GWDataset
from models import get_model, BaseModel


#============================================================================================================================#
#--------------------------------------------------------- CONSTANT ---------------------------------------------------------#
#============================================================================================================================#
DEFAULT_TRAINING = {"epochs": 100, "patience": 10, "num_workers": 0}


#============================================================================================================================#
#---------------------------------------------------------- CLASS -----------------------------------------------------------#
#============================================================================================================================#
@dataclass
class Prediction:

    """
    Output of Method.predict() -- the fields depend on the tasks of the method

    Attributes
    ----------
    scores      : (n,)    global damage index -- the higher, the more likely damaged       (detection)
    positions   : (n, 2)  predicted damage position in mm                                  (localization)
    path_scores : (n, P)  damage index of each actuator-receiver path (e.g. CAE-TL)        (optional)
    """

    #---------------------------------------------
    scores      : np.ndarray = None
    positions   : np.ndarray = None
    path_scores : np.ndarray = None

    #================================================================================#
    def arrays(self, prefix: str = "") -> dict:

        """
        Non-empty fields as {prefix + name : array} -- for np.savez
        """

        return {f"{prefix}{k}": v for (k, v) in vars(self).items() if v is not None}

#================================================================================#
class Method:

    #---------------------------------------------
    NAME         : str   = "base"
    TASKS        : tuple = ("detection",)
    TRAIN_ON     : str   = "healthy"
    MODEL        : str   = None
    DEFAULTS     : dict  = {}
    SEARCH_SPACE : dict  = {}

    #================================================================================#
    def __init__(self,
                 params       : dict = None,
                 train_config : dict = None,
                 device             = "cpu",
                 seed         : int = 0,
                 verbose      : bool = True):

        """
        Args
        ----------
        params       : (dict) hyperparameters -- completed with all_defaults(), unknown names raise an error
        train_config : (dict) "training" section of the config (epochs, patience, num_workers)
        device       : (str | torch.device) cpu or cuda
        seed         : (int) random seed of this training
        verbose      : (bool) progress bars and prints
        """

        #---------------------------------------------
        self.params       = self.resolve_params(params)
        self.train_config = {**DEFAULT_TRAINING, **(train_config or {})}
        self.device       = torch.device(device) if isinstance(device, str) else device
        self.seed         = int(seed)
        self.verbose      = verbose

    #================================================================================#
    @property
    def tasks(self) -> tuple:

        """
        Tasks performed by this instance (may depend on the parameters)
        """

        return self.TASKS

    #================================================================================#
    @classmethod
    def model_cls(cls) -> type[BaseModel] | None:

        return get_model(cls.MODEL) if cls.MODEL else None

    #================================================================================#
    @classmethod
    def all_defaults(cls) -> dict:

        """
        Every hyperparameter of the method : model DEFAULTS + method DEFAULTS
        """

        model = cls.model_cls()
        return {**(model.DEFAULTS if model else {}), **cls.DEFAULTS}

    #================================================================================#
    @classmethod
    def search_space(cls) -> dict:

        model = cls.model_cls()
        return {**(model.SEARCH_SPACE if model else {}), **cls.SEARCH_SPACE}

    #================================================================================#
    @classmethod
    def resolve_params(cls, params: dict = None) -> dict:

        """
        all_defaults() updated with `params` -- unknown names raise an error
        """

        #---------------------------------------------
        params   = dict(params or {})
        defaults = cls.all_defaults()
        unknown  = set(params) - set(defaults)

        if unknown:
            raise ValueError(f"[{cls.NAME}] unknown parameter(s) : {sorted(unknown)} (available : {sorted(defaults)})")

        return {**defaults, **params}

    #================================================================================#
    def fit(self, train: GWDataset, validation: GWDataset, on_epoch_end=None) -> dict:

        """
        Fit the method on `train` -- `validation` may be used for early stopping and thresholds.

        Returns
        ----------
        history : (dict) at least {"best_val_loss": float} (used by the tuning objective 'val_loss')
        """

        raise NotImplementedError

    #================================================================================#
    def predict(self, ds: GWDataset) -> Prediction:

        raise NotImplementedError

    #================================================================================#
    def models(self) -> dict:

        """
        {name : BaseModel} networks of the method (count of parameters, architecture plots)
        """

        return {}

    #================================================================================#
    def count_params(self) -> dict:

        #---------------------------------------------
        counts = [m.count_params() for m in self.models().values()]

        return {"total"     : int(sum(c["total"] for c in counts)),
                "trainable" : int(sum(c["trainable"] for c in counts))}

    #================================================================================#
    def save(self, path: str) -> None:

        """
        Save the whole fitted method (networks, scalers, banks ...) -- networks moved to CPU
        """

        #---------------------------------------------
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        for m in self.models().values():
            m.cpu()

        torch.save({"name": self.NAME, "params": self.params, "method": self}, path)

    #================================================================================#
    @staticmethod
    def load(path: str, device="cpu") -> "Method":

        """
        Load a method saved by Method.save()
        """

        #---------------------------------------------
        checkpoint    = torch.load(path, map_location="cpu", weights_only=False)
        method        = checkpoint["method"]
        method.device = torch.device(device) if isinstance(device, str) else device

        for m in method.models().values():
            m.to(method.device).eval()

        return method
