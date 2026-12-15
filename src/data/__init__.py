"""
data package : loading and splitting of guided waves datasets.

Modules
-------
GWDataset       : GWDataset class definition (signals, labels, groups, meta, positions, geometry)

Geometry        : plate size, transducer coordinates, (actuator, sensor) pair of each channel

Split           : Splits class + protocols (random, group, temperature, leave_position_out)

preprocessing   : Scaler (minmax, standard, none) -- fitted by the methods

augmentation    : data augmentation methods (noisy copies of Sawant et al. 2023, ...) -> augment, augment_dataset

Ogw             : Open Guided Waves datasets       (HDF5)
Utah            : UTAH long-term SHM dataset       (pickle)

The functions of each module are re-exported here as a facade allowing
the rest of the project uses them through `import data`

Metrics moved to the evaluation package (evaluation.detection).
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
from .Geometry import Geometry
from .GWDataset import GWDataset
from .Split import Splits, split, load_splits, make_splits, PROTOCOLS

from .preprocessing import Scaler, make_scaler
from .augmentation import augment, augment_dataset, augmented_index, white_noise, AUGMENTATIONS
from . import augmentation

# from .Utah import UTAH_load, UTAH_files, UTAH_rename_files
from .Ogw  import OGW_load, concat_cycles


#============================================================================================================================#
#-------------------------------------------------------- FUNCTIONS ---------------------------------------------------------#
#============================================================================================================================#
DATASETS = {
    # "UTAH" : UTAH_load,
    "OGW"  : OGW_load,
}

#================================================================================#
def load_dataset(name: str, dir_path: str, **params) -> GWDataset:

    """
    Load a raw dataset by its name.

    Args
    ----------
    name     : dataset name -- key of DATASETS
    dir_path : root datasets directory
    params   : loader specific parameters (e.g. nb_sample, path_index for UTAH)
    """

    #---------------------------------------------
    if name not in DATASETS:
        raise ValueError(f"unknown dataset : {name} (available : {list(DATASETS)})")

    return(DATASETS[name](dir_path=dir_path, **params))

#---------------------------------------------
__all__ = [

    "GWDataset",
    "Geometry",

    "Splits",
    "split",
    "load_splits",
    "make_splits",
    "PROTOCOLS",

    "Scaler",
    "make_scaler",

    "augment",
    "augment_dataset",
    "augmented_index",
    "white_noise",
    "AUGMENTATIONS",

    "OGW_load",
    "concat_cycles",

    # "UTAH_load",
    # "UTAH_files",
    # "UTAH_rename_files",

    "load_dataset",
]
