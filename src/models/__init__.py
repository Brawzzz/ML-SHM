#============================================================================================================================#
#--------------------------------------------------------- PACKAGE ----------------------------------------------------------#
#============================================================================================================================#
"""
models package : ARCHITECTURES only (nn.Module), independent of the task.

Modules
-------
base   : BaseModel -- common class (DEFAULTS, SEARCH_SPACE, freeze, build, count_params)

AE     : dense AutoEncoder
CAE    : Convolutional AutoEncoder
1D-CNN : Localization CNN (Zhang et al. 2021)

How a model is trained and what it outputs is defined by learning.tasks (Reconstruction, Regression),
and which model / task is used by the methods package.

To add a model :
  1. write a BaseModel subclass (DEFAULTS, SEARCH_SPACE, __init__, forward)
  2. add it to MODELS
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
from .base import BaseModel, ACTIVATIONS

from .AE    import AutoEncoder
from .CAE   import ConvAutoEncoder
from .CNN1D import LocalizationCNN

#---------------------------------------------
MODELS = {
    "AE"    : AutoEncoder,
    "CAE"   : ConvAutoEncoder,
    "CNN1D" : LocalizationCNN,
}

__all__ = [
    "BaseModel",
    "ACTIVATIONS",

    "AutoEncoder",
    "ConvAutoEncoder",
    "LocalizationCNN",
    
    "MODELS",
    "get_model",
]

#================================================================================#
def get_model(name: str) -> type[BaseModel]:

    """
    Return the model class registered under `name`
    """

    #---------------------------------------------
    if name not in MODELS:
        raise ValueError(f"unknown model : {name} (available : {list(MODELS)})")

    return MODELS[name]
