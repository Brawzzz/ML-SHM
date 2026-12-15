"""
learning package : HOW a network is trained -- independent of the datasets and of the methods.

Modules
-------
tasks    : Reconstruction, Regression -- loss and output of a network
training : train_model(), fit(), predict() -- generic training loop (early stopping, transfer learning)
tuning   : tune() -- Optuna search of the hyperparameters of a method

The full experiment pipeline (data -> split -> method -> evaluation) is in experiments.runner.
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
from .tasks    import Task, Reconstruction, Regression
from .training import train_model, fit, predict

__all__ = [
    "Task",
    "Reconstruction",
    "Regression",
    "train_model",
    "fit",
    "predict",
]
