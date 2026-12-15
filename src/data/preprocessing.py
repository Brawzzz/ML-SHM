"""
Normalization of guided-wave signals.

The scaler is a choice of the METHOD (e.g. CAE : minmax on the raw signals, TVDI + CNN : none) :
it is fitted on the training set inside Method.fit() and saved with the method.

    Scaler(name).fit(X_train)  ->  .transform(X)  on arrays of shape (n, C, L)
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import numpy as np

from sklearn.preprocessing import MinMaxScaler, StandardScaler, FunctionTransformer


#============================================================================================================================#
#--------------------------------------------------------- CONSTANT ---------------------------------------------------------#
#============================================================================================================================#
SCALERS = ("minmax", "standard", "none")


#============================================================================================================================#
#----------------------------------------------------------- CLASS ----------------------------------------------------------#
#============================================================================================================================#
class Scaler:

    """
    sklearn scaler applied on signals of shape (n, C, L) : every (channel, time sample) is a feature

        -> minmax   : sklearn.MinMaxScaler (min/max)
        -> standard : sklearn.StandardScaler (mean/std)
        -> none     : identity
    """

    #================================================================================#
    def __init__(self, name: str = "minmax"):

        #---------------------------------------------
        self.name    = name or "none"
        self.scaler  = make_scaler(self.name)

    #================================================================================#
    def fit(self, X: np.ndarray) -> "Scaler":

        self.scaler.fit(_flat(X))
        return self

    #================================================================================#
    def transform(self, X: np.ndarray) -> np.ndarray:

        X = np.asarray(X, dtype=np.float32)
        return self.scaler.transform(_flat(X)).reshape(X.shape).astype(np.float32)

    #================================================================================#
    def fit_transform(self, X: np.ndarray) -> np.ndarray:

        return self.fit(X).transform(X)

#============================================================================================================================#
#--------------------------------------------------------- FUNCTION ---------------------------------------------------------#
#============================================================================================================================#
def make_scaler(name: str) -> MinMaxScaler | StandardScaler | FunctionTransformer:

    """
    Return the wanted scaler corresponding to "name"

    Args
    ----------
    name : (str) name of the wanted scaler method -- "minmax" | "standard" | "none"

    Returns:
    ----------
    scaler : (MinMaxScaler | StandardScaler | FunctionTransformer) empty scaler corresponding to name
    """

    #---------------------------------------------
    if name == "minmax":
        return MinMaxScaler()

    if name == "standard":
        return StandardScaler()

    if name in ("none", None):
        return FunctionTransformer()

    raise ValueError(f"unknown scaler : {name} (expected one of {SCALERS})")

#================================================================================#
def _flat(X):
    return np.asarray(X).reshape(len(X), -1)
