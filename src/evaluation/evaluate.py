"""
Evaluation of a fitted method on the validation and test sets, for each task it performs.

    detection    : threshold selected on the HEALTHY VALIDATION scores (never on the test set),
                   then PR-AUC, ROC-AUC, F1, precision, recall, FPR ... on validation and test
    localization : MND, errors in mm, accuracy within eps -- damaged signals with a known position
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import numpy as np

from data import GWDataset

from .detection import Metrics, select_threshold
from .localization import LocalizationMetrics


#============================================================================================================================#
#--------------------------------------------------------- FUNCTION ---------------------------------------------------------#
#============================================================================================================================#
def evaluate(tasks            : tuple,
             pred_val,
             pred_test,
             val_ds           : GWDataset,
             test_ds          : GWDataset,
             threshold_config : dict,
             name             : str) -> dict:

    """
    Args
    ----------
    tasks            : (tuple) tasks of the method -- "detection" and / or "localization"
    pred_val         : (methods.Prediction) predictions on the validation set
    pred_test        : (methods.Prediction) predictions on the test set
    val_ds           : (GWDataset) validation sets (labels, positions, meta)  
    test_ds          : (GWDataset) test sets (labels, positions, meta)
    threshold_config : (dict) "threshold" section of the config {"method", "value"}
    name             : (str) label of the model (prints, file names)

    Returns
    ----------
    results : (dict) {"threshold"  : float | None,
                      "validation" : {metric : value},
                      "test"       : {metric : value},
                      "test_per_position" : {state : {...}}}     (localization only)
    """

    #---------------------------------------------
    results = {"threshold": None, "validation": {}, "test": {}}

    #-------------------------------------- DETECTION --------------------------------------#
    if "detection" in tasks:

        if pred_val.scores is None or pred_test.scores is None:
            raise ValueError(f"[{name}] detection task without anomaly scores in the predictions")

        threshold            = select_threshold(pred_val.scores, val_ds.y, **threshold_config)
        results["threshold"] = threshold

        results["validation"].update(Metrics(val_ds.y,  pred_val.scores,  name).summary(thr=threshold))
        results["test"].update(Metrics(test_ds.y, pred_test.scores, name).summary(thr=threshold))

    #------------------------------------- LOCALIZATION -------------------------------------#
    if "localization" in tasks:

        if pred_val.positions is None or pred_test.positions is None:
            raise ValueError(f"[{name}] localization task without positions in the predictions")

        scale = test_ds.geometry.scale if test_ds.geometry is not None else 1.0

        for (key, ds, pred) in (("validation", val_ds, pred_val), ("test", test_ds, pred_test)):

            dmg    = ds.y == 1
            states = ds.meta["damage_state"].to_numpy()[dmg] if "damage_state" in ds.meta else None
            loc    = LocalizationMetrics(ds.positions[dmg], pred.positions[dmg], scale, states, name)

            results[key].update(loc.summary())

            if key == "test":
                results["test_per_position"] = loc.per_position()

    return results

#================================================================================#
def flat_metrics(results: dict, set_name: str = "test") -> dict:

    """
    Numeric metrics of one set (for the mean / std over seeds)
    """

    #---------------------------------------------
    return {k: float(v) for (k, v) in results[set_name].items() if np.isscalar(v)}
