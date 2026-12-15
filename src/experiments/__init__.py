"""
experiments package : the generic pipeline that evaluates ANY method on ANY dataset with ANY protocol.

Modules
-------
runner : run(), load_trained(), plot_run()
"""

from .runner import run, load_trained, plot_run, plot_seed, run_dir

__all__ = ["run", "load_trained", "plot_run", "plot_seed", "run_dir"]
