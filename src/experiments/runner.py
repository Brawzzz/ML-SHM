"""
A RUN : ONE method evaluated on ONE dataset with ONE protocol.

    run()          : data -> folds (protocol) -> [tuning] -> for each fold and seed : fit, predict, evaluate, save
    load_trained() : fitted method of a seed directory
    plot_run()     : figures of a trained run, rebuilt from its saved files

Output layout of a run :

    <output_dir>/
      |  summary.csv                       one row per run (comparison of methods / datasets)
      |- <run name>/
            config.json                    complete configuration used
            best_params.json, trials.csv   tuning (if enabled)
            summary.json                   mean / std of the test metrics over seeds (per fold and over folds)
            [fold_<name>/]                 one folder per fold : always with leave_position_out, or if several folds
                split.npz                  indices of the split
                seed_<k>/
                    method.pt              fitted method (Method.load)
                    predictions.npz        validation / test predictions, labels, positions, threshold
                    history.json           training history
                    metrics.json           validation / test metrics
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import os

import numpy as np
import pandas as pd

from datetime import datetime

import data
import config as cfg
import tools

from methods import get_method, Method, Prediction
from evaluation import evaluate, flat_metrics, summarize_seeds, Metrics, LocalizationMetrics, plots
from learning.tuning import tune


#============================================================================================================================#
#--------------------------------------------------------- CONSTANT ---------------------------------------------------------#
#============================================================================================================================#
SUMMARY_METRICS = ("PR-AUC", "ROC-AUC", "f1", "precision", "recall", "f_pr", "MND", "err_mean_mm", "acc@0.1")


#============================================================================================================================#
#--------------------------------------------------------- FUNCTION ---------------------------------------------------------#
#============================================================================================================================#
def run(config   : dict,
        do_tune  : bool = True,
        do_train : bool = True,
        ds       : data.GWDataset = None,
        verbose  : bool = True) -> dict:

    """
    Full pipeline of a RUN (method, dataset, protocol) :

        1 -> load raw data
        2 -> folds of the protocol (Train | Validation | Test), Train content given by Method.TRAIN_ON
        3 -> augmentation of each set (if config.augmentation.method)
        4 -> tuning on the validation set of the first fold (if do_tune and tuning.enabled)
        5 -> for each fold and seed : fit, predict validation + test, evaluate, save
        6 -> summary : mean / std over seeds (per fold) and over folds

    Args
    ----------
    config   : (dict) run configuration from config.load_config()
    do_tune  : (bool) run the hyperparameter search (if tuning.enabled) -- defaults : True
    do_train : (bool) run the final trainings + evaluation -- defaults : True
    ds       : (GWDataset) raw dataset -- None : loaded from config.data
    verbose  : (bool) print the configuration, the splits and progress bars

    Returns
    ----------
    summary : (dict) summarized test metrics, or {} if do_train is False
    """

    #---------------------------------------------
    tools.set_seed(config["seed"])

    device     = tools.get_device(config["device"])
    output_dir = run_dir(config)
    method_cls = get_method(config["method"]["name"])

    os.makedirs(output_dir, exist_ok=True)
    tools.save_json(config, os.path.join(output_dir, "config.json"))

    if verbose :
        cfg.print_config(config)
        print(f" -> Training on : {device} \n")

    #-------------------------------------- DATA ---------------------------------------#
    if ds is None:
        ds = data.load_dataset(name     = config["data"]["dataset"],
                               dir_path = os.path.join(config["data"]["dir_path"], config["data"]["dataset"]),
                               **config["data"]["params"])
    if verbose:
        print(ds.describe())

    #-------------------------------------- FOLDS --------------------------------------#
    folds = data.make_splits(ds       = ds, 
                             protocol = config["protocol"], 
                             train_on = method_cls.TRAIN_ON, 
                             seed     = config["seed"])

    if verbose:
        for fold in folds:
            print(fold.describe(ds, augmentation=config["augmentation"]))

    #------------------------------- HYPERPARMETERS ------------------------------------#
    params_path = os.path.join(output_dir, "best_params.json")

    if do_tune and config["tuning"]["enabled"]:

        print("\n//--------------- HYPERPARAMETERS SEARCH (fold " + folds[0].name + ") ---------------//")
        (train, validation, _) = _fold_sets(ds, folds[0], config)
        params = tune(method_cls, train, validation, config, output_dir, device)
        print("//---------------------------------------------------------------------//")

    elif os.path.exists(params_path):
        params = method_cls.resolve_params(tools.load_json(params_path)["params"])
        print(f" -> Tuned hyperparameters loaded : {params_path}")

    else:
        params = method_cls.resolve_params(config["method"].get("params", {}))
        print(" -> no tuning : default hyperparameters and method.params \n")

    if verbose :
        cfg.print_HP(params)

    if not do_train:
        return {}

    #------------------------------- TRAIN & EVAL --------------------------------#
    fold_summaries = {}

    for fold in folds:

        fold_dir = os.path.join(output_dir, f"fold_{fold.name}") if _has_fold_dirs(folds) else output_dir
        fold.save(os.path.join(fold_dir, "split.npz"), ds)

        (train, validation, test) = _fold_sets(ds, fold, config)
        runs = []

        if _has_fold_dirs(folds):
            print(f"\n//==================== FOLD {fold.name} ====================//")

        for k in range(config["evaluation"]["n_seeds"]):

            seed_k  = config["seed"] + k
            seed_dir = os.path.join(fold_dir, f"seed_{k}")

            method  = method_cls(params, config["training"], device, seed_k, verbose)
            history = method.fit(train, validation)

            (pred_val, pred_test) = (method.predict(validation), method.predict(test))

            results = evaluate(tasks            = method.tasks,
                               pred_val         = pred_val,
                               pred_test        = pred_test,
                               val_ds           = validation,
                               test_ds          = test,
                               threshold_config = config["threshold"],
                               name             = f"{config['name']}_{fold.name}_seed{k}")

            results["model_size"] = method.count_params()

            save_seed(seed_dir, method, history, results, pred_val, pred_test, validation, test)

            if config["evaluation"]["plots"]:
                plot_seed(seed_dir, method, history, show=False)

            runs.append(results)
            
            print(f" -> fold {fold.name} | seed {seed_k} : " + _short(results["test"]))

        #--------------------
        fold_summaries[fold.name] = {"test"       : summarize_seeds([flat_metrics(r, "test") for r in runs]),
                                     "validation" : summarize_seeds([flat_metrics(r, "validation") for r in runs]),
                                     "per_position": runs[0].get("test_per_position", {})}

    #---------------------------------------------
    summary = {"method"     : method_cls.NAME,
               "tasks"      : list(method.tasks),
               "folds"      : fold_summaries,
               "test"       : _over_folds(fold_summaries),
               "params"     : params,
               "model_size" : method.count_params()}

    tools.save_json(summary, os.path.join(output_dir, "summary.json"))
    append_summary(config, summary, folds)
    print_summary(config, summary)

    return summary

#================================================================================#
def _fold_sets(ds: data.GWDataset, fold: data.Splits, config: dict) -> tuple:

    """
    (train, validation, test) GWDataset of a fold, augmented set by set if configured
    """

    #---------------------------------------------
    sets = fold.datasets(ds)
    aug  = config["augmentation"]

    if not data.augmentation.is_enabled(aug):
        return sets

    out = []
    for (k, (name, s)) in enumerate(zip(("train", "validation", "test"), sets)):

        out.append(data.augment_dataset(ds            = s,
                                        n_copies      = aug["copies"].get(name, 0),
                                        method        = aug["method"],
                                        params        = aug.get("params", {}),
                                        keep_original = aug.get("keep_original", False),
                                        seed          = config["seed"] + k))
    return tuple(out)

#================================================================================#
def _has_fold_dirs(folds: list) -> bool:

    """
    One sub-folder per fold : always for leave_position_out (even with a single chosen fold, so that
    runs on different positions never overwrite each other), and whenever there are several folds
    """

    return (len(folds) > 1) or (folds[0].protocol == "leave_position_out")

#================================================================================#
def _over_folds(fold_summaries: dict) -> dict:

    """
    Mean / std over the folds of the per-fold means (one fold : its own mean / std over seeds)
    """

    #---------------------------------------------
    if len(fold_summaries) == 1:
        return next(iter(fold_summaries.values()))["test"]

    means = [{k: v["mean"] for (k, v) in f["test"].items()} for f in fold_summaries.values()]

    return summarize_seeds(means)

#================================================================================#
def _short(metrics: dict) -> str:

    keys = [k for k in ("PR-AUC", "ROC-AUC", "f1", "f_pr", "MND", "err_mean_mm") if k in metrics]
    return " | ".join(f"{k} = {metrics[k]:.4f}" for k in keys)

#================================================================================#
def save_seed(seed_dir   : str,
              method     : Method,
              history    : dict,
              results    : dict,
              pred_val   : Prediction,
              pred_test  : Prediction,
              validation : data.GWDataset,
              test       : data.GWDataset) -> None:

    """
    Save everything needed to reload the method and redraw the figures without retraining
    """

    #---------------------------------------------
    os.makedirs(seed_dir, exist_ok=True)

    method.save(os.path.join(seed_dir, "method.pt"))

    def states(ds):
        return ds.meta["damage_state"].astype(str).to_numpy() if "damage_state" in ds.meta else np.array([""] * len(ds.y))

    np.savez_compressed(os.path.join(seed_dir, "predictions.npz"),
                        **pred_val.arrays("val_"),
                        **pred_test.arrays("test_"),
                        val_y          = validation.y,
                        test_y         = test.y,
                        val_true_pos   = validation.positions,
                        test_true_pos  = test.positions,
                        test_states    = states(test),
                        threshold      = np.nan if results["threshold"] is None else results["threshold"])

    tools.save_json(history, os.path.join(seed_dir, "history.json"))
    tools.save_json(results, os.path.join(seed_dir, "metrics.json"))

#================================================================================#
def run_dir(config: dict) -> str:

    """
    Directory of a run : config["run_dir"] if set, otherwise <output_dir>/<name>
    """

    return config.get("run_dir") or os.path.join(config["output_dir"], config["name"])

#================================================================================#
def load_trained(seed_dir: str, device="cpu") -> Method:

    """
    Fitted method of a seed directory written by save_seed() -- e.g. ./results/CAE_OGW-2_group/seed_0
    """

    return Method.load(os.path.join(seed_dir, "method.pt"), device=device)

#================================================================================#
def append_summary(config: dict, summary: dict, folds: list) -> None:

    """
    Add one row describing a run to <output_dir>/summary.csv (comparison of methods / datasets)
    """

    #---------------------------------------------
    row = {"date"         : datetime.now().strftime("%Y-%m-%d %H:%M"),
           "experiment"   : config["name"],
           "dataset"      : config["data"]["params"].get("subset", config["data"]["dataset"]),
           "method"       : config["method"]["name"],
           "tasks"        : "+".join(summary["tasks"]),
           "protocol"     : config["protocol"]["name"],
           "folds"        : len(folds),
           "objective"    : config["tuning"]["objective"] if config["tuning"]["enabled"] else "none",
           "threshold"    : f"{config['threshold']['method']}({config['threshold']['value']})",
           "augmentation" : _augmentation_str(config["augmentation"]),
           "n_seeds"      : config["evaluation"]["n_seeds"]}

    for metric in SUMMARY_METRICS:
        if metric in summary["test"]:
            row[f"test_{metric}_mean"] = summary["test"][metric]["mean"]
            row[f"test_{metric}_std"]  = summary["test"][metric]["std"]

    row["params"]           = str(summary["params"])
    row["trainable_params"] = summary.get("model_size", {}).get("trainable")

    #---------------------------------------------
    path = os.path.join(config["output_dir"], "summary.csv")
    df   = pd.DataFrame([row])

    if os.path.exists(path):
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)

    os.makedirs(config["output_dir"], exist_ok=True)
    df.to_csv(path, index=False)
    print(f" -> results saved in {path}")

#================================================================================#
def _augmentation_str(aug_config : dict) -> str:

    #---------------------------------------------
    if not data.augmentation.is_enabled(aug_config):
        return "none"

    copies = aug_config["copies"]
    keep   = " + original" if aug_config.get("keep_original") else ""

    return (f"{aug_config['method']}{aug_config.get('params', {})} x "
            f"{copies.get('train', 0)}/{copies.get('validation', 0)}/{copies.get('test', 0)}{keep}")

#================================================================================#
def print_summary(config : dict, summary : dict) -> None:

    """
    Print the test metrics of a run, as mean ± std (over seeds, or over folds)
    """

    #---------------------------------------------
    over = "folds" if len(summary["folds"]) > 1 else f"{config['evaluation']['n_seeds']} seed(s)"
    print(f"\n#--------------- RESULTS {config['name']} (Test, {over}) ---------------#")

    for metric in SUMMARY_METRICS:
        if metric in summary["test"]:
            s = summary["test"][metric]
            print(f"  {metric:<12}: {s['mean']:.4f} ± {s['std']:.4f}")

    if len(summary["folds"]) > 1:
        print("  per fold :")
        for (name, f) in summary["folds"].items():
            print(f"    {name:<12}: " + " | ".join(f"{k} = {v['mean']:.4f}" for (k, v) in f["test"].items()
                                                   if k in SUMMARY_METRICS))

    print("#----------------------------------------------------------------------------#\n")

#================================================================================#
def plot_seed(seed_dir: str, method: Method = None, history: dict = None, show: bool = True) -> None:

    """
    Figures of one seed, from its saved files : detection report and / or localization map
    """

    #---------------------------------------------
    pred    = np.load(os.path.join(seed_dir, "predictions.npz"), allow_pickle=True)
    history = history or tools.load_json(os.path.join(seed_dir, "history.json"))
    name    = os.path.basename(os.path.dirname(os.path.normpath(seed_dir))) + "_" + os.path.basename(os.path.normpath(seed_dir))

    #-------------------- detection
    if "test_scores" in pred and np.isfinite(pred["threshold"]):

        metrics = Metrics(pred["test_y"], pred["test_scores"], name=name)
        plots.model_report(metrics      = metrics,
                           thr          = float(pred["threshold"]),
                           train_losses = history.get("train_loss"),
                           val_losses   = history.get("val_loss"),
                           save_dir     = seed_dir,
                           show         = show)

    #-------------------- localization
    if "test_positions" in pred:

        method = method or load_trained(seed_dir)
        dmg    = pred["test_y"] == 1

        plots.localization_map(true_mm   = pred["test_true_pos"][dmg],
                               pred_mm   = pred["test_positions"][dmg],
                               geometry  = _geometry(method),
                               states    = pred["test_states"][dmg],
                               title     = name,
                               save_path = os.path.join(seed_dir, "localization_map.png"),
                               show      = show)

#================================================================================#
def _geometry(method: Method):

    return getattr(method, "geometry", None)

#================================================================================#
def plot_run(run_dir: str, seed: int = 0, show: bool = True) -> None:

    """
    Figures of seed `seed` of every fold of a trained run
    """

    #---------------------------------------------
    folds = sorted(d for d in os.listdir(run_dir) if d.startswith("fold_")) or [""]

    for f in folds:
        plot_seed(os.path.join(run_dir, f, f"seed_{seed}"), show=show)