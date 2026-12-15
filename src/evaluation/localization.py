"""
LOCALIZATION metrics : distance between the predicted and the true damage positions.

    MND (mean normalized distance) : mean error / plate scale
    accuracy(eps) : fraction of signals localized within eps x plate scale (Fig. 12)

Only damaged signals with a known position are evaluated.
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import numpy as np


#============================================================================================================================#
#--------------------------------------------------------- CONSTANT ---------------------------------------------------------#
#============================================================================================================================#
ACC_THRESHOLDS = (0.05, 0.1, 0.2)


#============================================================================================================================#
#---------------------------------------------------------- CLASS -----------------------------------------------------------#
#============================================================================================================================#
class LocalizationMetrics:

    """
    Attributes
    ----------
    true   : (np.ndarray) true positions in mm      -- shape (n, 2)
    pred   : (np.ndarray) predicted positions in mm -- shape (n, 2)
    scale  : (float) normalization length (largest plate dimension) in mm
    states : (np.ndarray) optional name of each damage position (e.g. 'dam_D04'), for per_position()
    name   : (str) label of the evaluated model
    """

    #================================================================================#
    def __init__(self, true, pred, scale: float, states=None, name: str = None):

        #---------------------------------------------
        true = np.asarray(true, dtype=float).reshape(-1, 2)
        pred = np.asarray(pred, dtype=float).reshape(-1, 2)

        keep = np.isfinite(true).all(axis=1) & np.isfinite(pred).all(axis=1)

        self.true   = true[keep]
        self.pred   = pred[keep]
        self.scale  = float(scale)
        self.states = None if states is None else np.asarray(states)[keep]
        self.name   = name

    #================================================================================#
    @property
    def errors(self) -> np.ndarray:

        """
        Localization error of each signal in mm
        """

        return np.linalg.norm(self.pred - self.true, axis=1)

    #================================================================================#
    def MND(self) -> float:

        """
        Return the Mean Normalize Distaces - MND of a prediction
        """
        
        if len(self.true) :
            return float(np.mean(self.errors) / self.scale)  
        
        else : 
            return float("nan")

    #================================================================================#
    def accuracy(self, eps: float) -> float:

        """
        Fraction of signals with a normalized error <= eps
        """

        return float(np.mean(self.errors / self.scale <= eps)) if len(self.true) else float("nan")

    #================================================================================#
    def accuracy_curve(self, eps=np.linspace(0, 0.5, 51)) -> tuple[np.ndarray, np.ndarray]:

        return (eps, np.array([self.accuracy(e) for e in eps]))

    #================================================================================#
    def summary(self, show: bool = False) -> dict:

        """
        Return a dictionnary that summarize computed  localization metrics :

        Args
        ----------
        show : (bool) whether to print the summary in the terminal

        Return
        ----------
        out : (dict) dictornary containing the localization metrics summary 

        {
            "MND", 
            "err_mean_mm", "err_median_mm", "err_max_mm", 
            "acc@0.05", "acc@0.1", "acc@0.2", 
            "n_localized"
        }
        """

        #---------------------------------------------
        if len(self.true) == 0:
            out = {"MND": float("nan"), "err_mean_mm": float("nan"), "err_median_mm": float("nan"),
                   "err_max_mm": float("nan"), **{f"acc@{e}": float("nan") for e in ACC_THRESHOLDS}, "n_localized": 0}
        else:
            err   = self.errors
            out = {"MND"           : self.MND(),
                   "err_mean_mm"   : float(err.mean()),
                   "err_median_mm" : float(np.median(err)),
                   "err_max_mm"    : float(err.max()),
                   **{f"acc@{t}" : self.accuracy(t) for t in ACC_THRESHOLDS},
                   "n_localized"   : int(len(err))}

        #--------------------
        if show:
            print(f"\n#--------- Localization : {self.name or 'model'} ---------#")
            for (k, v) in out.items():
                print(f"  {k:<14}: {v:.4f}")
            print("#----------------------------------------------------#\n")

        return out

    #================================================================================#
    def per_position(self) -> dict:

        """
        {state : {"MND", "true_mm", "mean_pred_mm", "n"}} -- needs `states`
        """

        #---------------------------------------------
        if self.states is None:
            return {}

        out = {}
        for s in np.unique(self.states):

            m = self.states == s
            out[str(s)] = {"MND"          : float(np.mean(self.errors[m]) / self.scale),
                           "true_mm"      : self.true[m][0].round(1).tolist(),
                           "mean_pred_mm" : self.pred[m].mean(axis=0).round(1).tolist(),
                           "n"            : int(m.sum())}
        return out
