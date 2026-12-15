"""
methods package : complete damage detection / localization pipelines.

Modules
-------
base     : Method (common interface : fit, predict, save, load) and Prediction
cae      : CAE, AE              -- unsupervised detection, one autoencoder for every channel
cae_tl   : CAE_TL               -- one CAE per path + transfer learning, path fusion, RAPID localization
tvdi_cnn : TVDI_CNN             -- Zhang et al. 2021, supervised localization (TVDI + 1D CNN ensemble)

To add a method :
  1. write a Method subclass (NAME, TASKS, TRAIN_ON, MODEL, DEFAULTS, fit, predict, models)
  2. add it to METHODS

Everything else (split, augmentation, tuning, evaluation, saving, summary) is generic.
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
from .base     import Method, Prediction
from .cae      import CAEMethod, AEMethod
from .cae_tl   import CAETransfer
from .tvdi_cnn import TVDICNN

#---------------------------------------------
METHODS = {
    "CAE"      : CAEMethod,
    "AE"       : AEMethod,
    "CAE_TL"   : CAETransfer,
    "TVDI_CNN" : TVDICNN,
}

__all__ = ["Method", "Prediction", "METHODS", "get_method", "CAEMethod", "AEMethod", "CAETransfer", "TVDICNN"]

#================================================================================#
def get_method(name: str) -> type[Method]:

    """
    Return the method class registered under `name`
    """

    #---------------------------------------------
    if name not in METHODS:
        raise ValueError(f"unknown method : {name} (available : {list(METHODS)})")

    return METHODS[name]
