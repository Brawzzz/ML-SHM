"""
evaluation package : metrics and figures, by task.

Modules
-------
detection    : Metrics (PR-AUC, ROC-AUC, F1 ...), select_threshold, summarize_seeds
localization : LocalizationMetrics (MND, errors in mm, accuracy within eps)
evaluate     : evaluate() -- every metric of the tasks of a method, threshold chosen on validation
plots        : detection report, localization map / curve, model architecture
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
from .detection    import Metrics, select_threshold, summarize_seeds
from .localization import LocalizationMetrics
from .evaluate     import evaluate, flat_metrics
from .             import plots

__all__ = [
    
    "Metrics",
    "select_threshold",
    "summarize_seeds",
    "LocalizationMetrics",
    "evaluate",
    "flat_metrics",
    "plots",
]
