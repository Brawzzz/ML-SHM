"""
Hyperparameter search (Optuna) of a METHOD on the validation set.

Each trial :
    1 - draws the hyperparameters of the search space (Method.search_space() + config method.search_space)
    2 - completes them with the fixed ones (config method.params) and the DEFAULTS
    3 - fits the method on Train and computes the objective on Validation

Objectives
----------
    "val_loss" : minimize -- loss of the networks on the validation set (history["best_val_loss"])
    "pr_auc"   : maximize -- average precision of the scores (needs damaged validation signals)
    "roc_auc"  : maximize -- ROC-AUC of the scores (needs damaged validation signals)
    "mnd"      : minimize -- mean normalized localization error on the damaged validation signals
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import os
import optuna
import functools

import pandas as pd

import tools

from data import GWDataset
from evaluation import Metrics, LocalizationMetrics


#============================================================================================================================#
#--------------------------------------------------------- CONSTANT ---------------------------------------------------------#
#============================================================================================================================#
OBJECTIVES = {
    "val_loss" : "minimize",
    "pr_auc"   : "maximize",
    "roc_auc"  : "maximize",
    "mnd"      : "minimize",
}

OBJECTIVE_TASK = {"pr_auc": "detection", "roc_auc": "detection", "mnd": "localization", "val_loss": None}

METHODS = ("tpe", "random", "grid")

#============================================================================================================================#
#--------------------------------------------------------- FUNCTION ---------------------------------------------------------#
#============================================================================================================================#
def tune(method_cls,
         train      : GWDataset,
         validation : GWDataset,
         config     : dict,
         out_dir    : str,
         device     ) -> dict:

    """
    Loop for hyperparameter search : keep the trial with the best validation objective

    Args
    ----------
    method_cls : (type[Method]) method class to tune
    train      : (GWDataset) training set
    validation : (GWDataset) validation set
    config     : (dict) experiment configuration
    out_dir    : (str) path to output directory : where to save the best params
    device     : (torch.device) cpu or cuda

    Returns
    ----------
    best_params : (dict) complete hyperparameters of the best trial on the validation set
    """

    #---------------------------------------------
    tune_config = config["tuning"]
    objective   = tune_config["objective"]
    method      = tune_config.get("method", "random")

    if objective not in OBJECTIVES:
        raise ValueError(f"unknown objective : {objective} (expected one of {list(OBJECTIVES)})")

    if method not in METHODS:
        raise ValueError(f"unknown search method : {method} (expected one of {METHODS})")

    #--------------------
    all_hp_search = {**method_cls.search_space(), **config["method"].get("search_space", {})}

    hp_fixed  = config["method"].get("params", {})
    hp_search = {name : values for name, values in all_hp_search.items() if name not in hp_fixed}

    if not hp_search:
        print(" -> empty search space : default / fixed parameters kept")
        return method_cls.resolve_params(hp_fixed)

    #---------------------------------------------
    (best_value, best_params, trials) = search(method_cls = method_cls,
                                               hp_search  = hp_search,
                                               hp_fixed   = hp_fixed,
                                               train      = train,
                                               validation = validation,
                                               config     = config,
                                               method     = method,
                                               device     = device)

    trials.to_csv(os.path.join(out_dir, "trials.csv"), index=False)

    tools.save_json({"objective"  : objective,
                     "best_value" : best_value,
                     "n_trials"   : len(trials),
                     "params"     : best_params}, os.path.join(out_dir, "best_params.json"))

    return best_params

#================================================================================#
def search(method_cls, hp_search, hp_fixed, train, validation, config, method, device) -> tuple:

    """
    Run the Optuna study with the sampler given by `method`

    Pruning (tuning.pruning = true, objective = "val_loss") : the validation loss of each epoch of the
    (first) network is reported to Optuna, which stops a trial early when it is worse than the median
    of the previous trials at the same epoch.

    Returns
    ----------
    (best_value, best_params, trials) : best objective value, complete best hyperparameters,
                                        DataFrame with one row per trial
    """

    #---------------------------------------------
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    tune_config = config["tuning"]
    objective   = tune_config["objective"]
    use_pruning = (tune_config.get("pruning", False)) and (objective == "val_loss")

    if (tune_config.get("pruning", False)) and (not use_pruning):
        print(f" -> pruning ignored : only available with objective 'val_loss' (here '{objective}')")

    #---------------------------------------------
    study = optuna.create_study(study_name = config["name"],
                                direction  = OBJECTIVES[objective],
                                sampler    = make_sampler(method, hp_search, config["seed"]),
                                pruner     = make_pruner(use_pruning, tune_config))

    study.set_user_attr("objective", objective)

    objective_fn = functools.partial(objective_function,
                                     method_cls  = method_cls,
                                     hp_search   = hp_search,
                                     hp_fixed    = hp_fixed,
                                     train       = train,
                                     validation  = validation,
                                     config      = config,
                                     device      = device,
                                     use_pruning = use_pruning)

    n_trials = None if method == "grid" else tune_config["n_trials"]
    study.optimize(objective_fn, n_trials=n_trials, callbacks=[log_trial])

    #---------------------------------------------
    completed = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    if not completed:
        raise RuntimeError("no Optuna trial completed (all pruned or failed)")

    best_params = method_cls.resolve_params({**study.best_params, **hp_fixed})

    return (study.best_value, best_params, trials_DF(study))

#================================================================================#
def objective_function(trial, method_cls, hp_search, hp_fixed, train, validation, config, device, use_pruning) -> float:

    """
    ONE trial : fit the method with the drawn hyperparameters, objective on the validation set
    """

    #---------------------------------------------
    hp_sampled   = {name : suggest(trial, name, space) for name, space in hp_search.items()}
    params       = method_cls.resolve_params({**hp_sampled, **hp_fixed})
    on_epoch_end = functools.partial(report_epoch, trial) if use_pruning else None

    method  = method_cls(params, config["training"], device, config["seed"] + trial.number, verbose=False)
    history = method.fit(train, validation, on_epoch_end=on_epoch_end)

    trial.set_user_attr("best_epoch", history.get("best_epoch", -1))

    return objective_value(config["tuning"]["objective"], method, history, validation)

#================================================================================#
def objective_value(objective: str, method, history: dict, validation: GWDataset) -> float:

    """
    Value of the objective for a fitted method on the validation set
    """

    #---------------------------------------------
    if objective == "val_loss":
        return float(history["best_val_loss"])

    pred = method.predict(validation)

    if objective in ("pr_auc", "roc_auc"):
        return float(Metrics(validation.y, pred.scores, name=method.NAME).objective(name=objective))

    #-------------------- mnd
    dmg = validation.y == 1
    loc = LocalizationMetrics(validation.positions[dmg], pred.positions[dmg], validation.geometry.scale)

    return loc.MND()

#================================================================================#
def report_epoch(trial, epoch: int, model, val_loss: float) -> None:

    """
    Training callback for pruning -- used as functools.partial(report_epoch, trial) -> callback(epoch, model, val_loss)
    """

    #---------------------------------------------
    trial.report(val_loss, step=epoch)

    if trial.should_prune():
        raise optuna.TrialPruned(f"pruned at epoch {epoch}")

#================================================================================#
def log_trial(study, trial) -> None:

    """
    Optuna callback, called after EACH trial (completed | pruned | failed)
    """

    #---------------------------------------------
    objective = study.user_attrs.get("objective", "value")

    try:
        best = f"{study.best_value:.4g}"
    except ValueError:
        best = "-"

    if trial.state == optuna.trial.TrialState.PRUNED:
        print(f" --> trial {trial.number:>3} : pruned at epoch {trial.last_step} | best = {best}")

    elif trial.state == optuna.trial.TrialState.FAIL:
        print(f" --> trial {trial.number:>3} : failed | best = {best}")

    else:
        print(f" --> trial {trial.number:>3} : {objective} = {trial.value:.4g} | best = {best}")

#================================================================================#
def make_sampler(method: str, hp_search: dict, seed: int):

    #---------------------------------------------
    if method == "tpe":
        return optuna.samplers.TPESampler(seed=seed)

    if method == "random":
        return optuna.samplers.RandomSampler(seed=seed)

    ranges = [n for n, s in hp_search.items() if isinstance(s, dict)]
    if ranges:
        raise ValueError(f"grid search needs lists of values, not ranges : {ranges}")

    return optuna.samplers.GridSampler({n: list(s) for n, s in hp_search.items()}, seed=seed)

#================================================================================#
def make_pruner(pruning: bool, tune_config: dict):

    #---------------------------------------------
    if pruning:
        return optuna.pruners.MedianPruner(n_startup_trials = tune_config.get("pruner_startup_trials", 5),
                                           n_warmup_steps   = tune_config.get("pruner_warmup_steps", 5))

    return optuna.pruners.NopPruner()

#================================================================================#
def suggest(trial, name: str, space):

    """
    Draw ONE hyperparameter value with Optuna.

        [values]                         -> trial.suggest_categorical (values must be None, bool, int, float or str)
        {"low", "high"} (int bounds)     -> trial.suggest_int     (optional "log": true)
        {"low", "high"} (float bounds)   -> trial.suggest_float   (optional "log": true)
    """

    #---------------------------------------------
    if isinstance(space, dict):

        (low, high, log) = (space["low"], space["high"], space.get("log", False))

        if isinstance(low, int) and isinstance(high, int):
            return trial.suggest_int(name, low, high, log=log)

        return trial.suggest_float(name, float(low), float(high), log=log)

    return trial.suggest_categorical(name, list(space))

#================================================================================#
def trials_DF(study) -> pd.DataFrame:

    #---------------------------------------------
    trials = study.trials_dataframe(attrs=("number", "state", "value", "params", "user_attrs", "duration"))
    trials = trials.rename(columns=lambda c: c.replace("params_", "").replace("user_attrs_", ""))

    return trials.rename(columns={"number": "trial"})
