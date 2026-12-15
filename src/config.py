"""
A configuration describes what we want to launch : dataset, protocol, method, training, tuning, evaluation.

It does not describe the hyperparameters of the method, which belong to the method (Method.all_defaults())
and are an OUTPUT of the tuning, saved in results/<name>/best_params.json.

method.params       : hyperparameters FIXED for this experiment (not tuned, override the DEFAULTS)
method.search_space : overrides of the method SEARCH_SPACE for this experiment (optional)
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import os
import copy
import json

import tools

from data.augmentation import check_config as check_augmentation
from data.Split import PROTOCOLS


#============================================================================================================================#
#--------------------------------------------------------- CONSTANT ---------------------------------------------------------#
#============================================================================================================================#
DEFAULT_RUN = {

    "name"          : None,                 # default : <method>_<dataset>_<protocol>
    "seed"          : 0,
    "output_dir"    : "./results",
    "device"        : "auto",

    "data" : {
        "dataset"   : None,                 # required : key of data.DATASETS
        "dir_path"  : "./datasets/",
        "params"    : {},                   # loader specific (subset, freq_khz, channels, nb_cycles ...)
    },

    "protocol" : {
        "name"                     : "random",              # "random" | "group" | "temperature" | "leave_position_out"
        "sampling"                 : "random",              # temperature / leave_position_out : "random" | "group"
        "train_ratio"              : 0.8,                   # ratios of the healthy signals (and damaged ones if TRAIN_ON = "all")
        "validation_ratio"         : 0.1,
        "test_ratio"               : 0.1,
        "damaged_validation_ratio" : 0.0,                   # unsupervised methods : damaged signals in validation (tuning pr_auc)
        "test_bands"               : [[30, 35], [50, 55]],  # protocol "temperature" : test temperatures (°C)
        "positions"                : None,                  # leave_position_out : folds to run, e.g. ["D4"] or [["D1","D2","D3","D4"]] (None = all)
    },

    "augmentation" : {                      # applied after the split, before the method -- see data.augmentation
        "method"        : None,             # None (no augmentation) | key of data.AUGMENTATIONS -- e.g. "white_noise"
        "params"        : {},               # transform parameters -- e.g. {"beta": 0.001}
        "copies"        : {                 # copies per signal in each set -- 0 = set left unchanged
            "train"      : 0,
            "validation" : 0,
            "test"       : 0,
        },
        "keep_original" : False,            # also keep the clean signal (Sawant et al. : False)
    },

    "method" : {
        "name"         : None,              # required : key of methods.METHODS
        "params"       : {},
        "search_space" : {},
    },

    "training" : {
        "epochs"      : 100,
        "patience"    : 10,
        "num_workers" : 0,
    },

    "tuning" : {
        "enabled"               : False,
        "objective"             : "val_loss",           # "val_loss" | "pr_auc" | "roc_auc" | "mnd"
        "n_trials"              : 30,
        "method"                : "random",             # "tpe" | random" | "grid"
        "pruning"               : False,                # objective "val_loss" only : stops bad trials early
        "pruner_startup_trials" : 5,
        "pruner_warmup_steps"   : 5
    },

    "threshold" : {
        "method" : "mean_std",              # "mean_std" | "quantile" | "youden" -- on the VALIDATION scores
        "value"  : 3.0,
    },

    "evaluation" : {
        "n_seeds" : 3,                      # final trainings with the tuned hyperparameters
        "plots"   : True,                   # figures of seed 0 of each fold saved in the run directory
    },
}

OPEN_DICTS = ("params", "search_space")     # free keys (checked by the loader / the method)

#============================================================================================================================#
#-------------------------------------------------------- FUNCTIONS ---------------------------------------------------------#
#============================================================================================================================#
def load_config(config_path: str) -> dict:

    """
    Load a JSON configuration file describing a RUN, complete it with DEFAULT_RUN and validate it.

    Args
    ----------
    config_path : (str) path to the RUN json file

    Returns
    -------
    config : (dict) complete RUN configuration
    """

    #---------------------------------------------
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"{config_path} : No such file or directory")

    with open(config_path, 'r', encoding='utf-8') as f:
        user_cfg = json.load(f)

    config = build_config(user_cfg)
    config["config_path"] = config_path

    return config

#================================================================================#
def build_config(user_cfg: dict) -> dict:

    """
    Complete a configuration dictionary with DEFAULT_RUN, validate it and give it a name
    """

    #---------------------------------------------
    config = merge(DEFAULT_RUN, user_cfg)
    validate(config)

    if config["name"] is None:
        dataset        = config["data"]["params"].get("subset", config["data"]["dataset"])
        config["name"] = f"{config['method']['name']}_{dataset}_{config['protocol']['name']}"

    return config

#================================================================================#
def merge(default: dict, user: dict, path: str = "") -> dict:

    """
    Merge DEFAULT_RUN with the given configuration, based on a recursive merge method
        - Unknown keys raise an error (except in the free dictionaries params / search_space)
    """

    #---------------------------------------------
    merged_config = copy.deepcopy(default)

    for (key, value) in user.items():

        if key in ("description", "run_dir"):
            merged_config[key] = value
            continue

        if key not in default:
            raise KeyError(f"unknown config key : '{path}{key}' (expected in {sorted(default)})")

        #--------------------
        if isinstance(default[key], dict) and (default[key]) and isinstance(value, dict) and (key not in OPEN_DICTS):
            merged_config[key] = merge(default[key], value, path=f"{path}{key}.")

        else:
            merged_config[key] = value

    return merged_config

#================================================================================#
def validate(config : dict) -> None:

    """
    Validate a configuration :

        - data.dataset and method.name are given, method.params are known by the method
        - protocol.name is known
        - tuning.objective is known and compatible with the method / the protocol
        - evaluation.n_seeds is positive
        - augmentation.method is known and augmentation.copies are ints >= 0
    """

    #---------------------------------------------
    from methods import get_method                                     # late import : avoids a cycle

    if not config["data"]["dataset"]:
        raise ValueError("data.dataset is required")

    if not config["method"]["name"]:
        raise ValueError("method.name is required")

    method_cls = get_method(config["method"]["name"])
    method_cls.resolve_params(config["method"]["params"])               # unknown parameters -> error

    #--------------------
    protocol = config["protocol"]

    if protocol["name"] not in PROTOCOLS:
        raise ValueError(f"protocol.name must be one of {PROTOCOLS} : {protocol['name']}")

    #--------------------
    objective = config["tuning"]["objective"]

    if objective not in ("pr_auc", "roc_auc", "val_loss", "mnd"):
        raise ValueError(f"tuning.objective must be 'val_loss', 'pr_auc', 'roc_auc' or 'mnd' : {objective}")

    if config["tuning"]["enabled"]:

        tasks = method_cls(config["method"]["params"], verbose=False).tasks

        if objective in ("pr_auc", "roc_auc") and "detection" not in tasks:
            raise ValueError(f"tuning.objective '{objective}' needs a detection method ({method_cls.NAME} : {tasks})")

        if objective == "mnd" and "localization" not in tasks:
            raise ValueError(f"tuning.objective 'mnd' needs a localization method ({method_cls.NAME} : {tasks})")

        if (objective in ("pr_auc", "roc_auc")) and (method_cls.TRAIN_ON == "healthy") \
           and (protocol["name"] in ("random", "group")) and (protocol["damaged_validation_ratio"] <= 0):
            raise ValueError(f"tuning.objective '{objective}' needs damaged signals in validation : "
                             f"set protocol.damaged_validation_ratio > 0 or use objective 'val_loss'")

    #--------------------
    if config["evaluation"]["n_seeds"] < 1:
        raise ValueError("evaluation.n_seeds must be >= 1")

    #-------------------- AUGMENTATION --------------------#
    check_augmentation(config["augmentation"])

#================================================================================#
def print_config(config: dict) -> None:

    """
    print the experiment configuration
    """

    #---------------------------------------------
    tools.print_block(f"RUN : {config['name']}", config, exclude=("config_path",))

#================================================================================#
def print_HP(hp : dict, trial : int = -1) -> None:

    """
    print the hyperparameters in `hp`
    """

    #---------------------------------------------
    if trial < 0 :
        tools.print_block("HYPERPARAMETERS", hp)

    else :
        tools.print_block(f"Trial {trial} HP", hp)
