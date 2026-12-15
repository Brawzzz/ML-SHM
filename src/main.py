"""
Entry point : one run = one method on one dataset with one protocol.

Usage
----------
    python src/main.py configs/runs/cae_ogw2.json                 # tune (if tuning.enabled) + train + evaluate
    python src/main.py configs/runs/cae_ogw2.json --no-tune       # reuse best_params.json or method.params
    python src/main.py configs/runs/cae_ogw2.json --tune-only     # hyperparameter search only
    python src/main.py configs/runs/cae_ogw2.json --plot          # figures of a trained run (seed 0)
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import warnings
import argparse as ap

import config as cfg
import experiments

warnings.filterwarnings("ignore",
                        message  = "Using padding='same' with even kernel lengths",
                        category = UserWarning)


#============================================================================================================================#
#---------------------------------------------------------- MAIN ------------------------------------------------------------#
#============================================================================================================================#
if __name__ == "__main__":

    parser = ap.ArgumentParser(description="damage detection / localization run")

    parser.add_argument("config",      help="run JSON configuration")
    parser.add_argument("--no-tune",   action="store_true", help="skip the hyperparameter search")
    parser.add_argument("--tune-only", action="store_true", help="hyperparameter search only")
    parser.add_argument("--plot",      action="store_true", help="figures of an already trained run")
    parser.add_argument("--seed",      type=int, default=0, help="seed index plotted with --plot")

    args   = parser.parse_args()
    config = cfg.load_config(args.config)

    #---------------------------------------------
    if args.plot:
        experiments.plot_run(experiments.run_dir(config), seed=args.seed)

    else:
        experiments.run(config,
                        do_tune  = not args.no_tune,
                        do_train = not args.tune_only)
