# Ultrsonnic Guided Waves SHM test bench : Damages detection and localization

## Contents

1. [Overview](#1-Overview)
2. [Genereal principle](#2-Genereal-principle)
3. [Structure](#3-Structure)
4. [Functionalities](#4-Functionalities)
   - 4.1 [Data](#41-data)
   - 4.2 [Data Separation](#42-data-separation)
   - 4.3 [Augmentation and Normalisation](#43-augmentation-and-normalisation)
   - 4.4 [Features extraction](#44-extraction-de-caractéristiques-features)
   - 4.5 [Models](#45-réseaux-models)
   - 4.6 [Training and Tuning](#46-entraînement-et-recherche-dhyperparamètres-learning)
   - 4.7 [Methods](#47-méthodes-methods)
   - 4.8 [Evaluation](#48-évaluation-evaluation)
   - 4.9 [Runs](#49-exécution-dun-run-experiments)
   - 4.10 [Configuration](#410-configuration)
5. [Usage](#5-utilisation)
6. [Étendre le projet](#6-étendre-le-projet)
7. [Results](#7-Results)
8. [Limites connues et pistes](#8-limites-connues-et-pistes)

---

## 1. Overview

This project is a **test bench** for comparing guided-wave-based  Structural Health Monitoring (SHM) methods. It allows training and evaluating diferrent damage detection or localization method on different dataset, using the same protocol, the same metrics, and the same output format.

The value of this project is not the focus on a particuuar method, but its ability to :

- **Load** different guided-wave datasets into a common format.
- **Split** data using reproducible protocols, including challenging ones (unseen temperatures, unseen damage locations).
- **Train** diverse methods (unsupervised autoencoders, supervised regression, transfer learning) 
- **Evaluate** each method using task-specific metrics (detection, localization, or both).
- **Compare** runs side by side through a common summary.

It alows to add new method, model, dataset or protocol by simply adding ** one new module **. th rest of the workflow (split, augmentation, tuning, evaluation, exports and plots) is generic.

Usable datasets  :

| Dataset | Contenu | Usage  |
|---|---|---|
| **OGW-1** (Open Guided Waves) | CFRP plate : 500 × 500 × 2 mm, 12 piezoelectrics sensors, 28  reversible damage position, constant temperature (23°C), ~1 measurment / position | Localisation |
| **OGW-2** (Open Guided Waves) | Same plate as **OGW-1**, 4 damage positions (D04, D12, D16, D24), température cycles : 20 → 60 → 20 °C with 0,5 °C steps | Detection and temperature compensation |
| **UTAH** | Dataset under uncontrolled and dynamic conditions  | Detection |

---

## 2. Genereal principle

| Packages | Role |
|---|---|
| **data** |     Dataset specific contents : signals, labels, positions, ...  |
| **models** |       Models / Network architecture (`nn.Module`) |
| **methods** | Complete methods / approach    |
| **evaluation** | Task-specific metrics    |

**runner.py**, executes all the steps : dataset → split → methods → evaluation → exports / plots.

```
                ┌───────────────────────────┐
config JSON --->│   experiments/runner.py   │
                └────────────┬──────────────┘
                             |
          data.load_dataset ─┤
          data.make_splits  ─┤   
          augmentation      ─┤
          learning.tuning   ─┤   (optional)
                             ├── for each fold x seed :
                             │      --> method.fit(train, validation)
                             │      --> method.predict(validation), method.predict(test)
                             │      --> evaluation.evaluate(...)
                             │      --> exports + plots
                             └── summary : summary.json + 1 row in summary.csv
```

---

## 3. Structure

```
src/
├── main.py                  Entry point - command line 
├── config.py                Loads and validates JSON configurations 
├── tools.py                 Utilities scripts (display, device (cpu/cuda), random seed)
│
├── data/                    Datasets
│   ├── GWDataset.py         Common structure of a dataset
│   ├── Geometry.py          plate, sensors, trasmitter-receiver paths
│   ├── Ogw.py               Open Guided Waves loader (OGW-1, OGW-2)
│   ├── Utah.py              UTAH loader
│   ├── Split.py             Data separation / split
│   ├── preprocessing.py     Data pre-processing (Normalisation) 
│   └── augmentation.py      Dataset augmentation (white noise, ...)
│
├── features/                Signal processing
│   ├── baseline.py          Baseline selection methods (OBS, BSS)
│   └── tvdi.py              Time Varying Damage Index (TVDI)
│
├── models/                  Models / Networks architectures 
│   ├── base.py              BaseModel - common interface for each models
│   ├── AE.py                Dense AutoEncodeur
│   ├── CAE.py               Convolutional AutoEncodeur
│   └── CNN1D.py             1D-CNN (localisation)
│
├── learning/                Models / Networks training
│   ├── tasks.py             Regression, reconstruction, ... 
│   ├── training.py          Genric training loop
│   └── tuning.py            Tuning, hyperparameters search (Optuna)
│
├── methods/                 Complete approches (detection or localization)
│   ├── base.py              Common interface --> Methods + Predictions
│   ├── cae.py               CAE, AE
│   ├── cae_tl.py            CAE_TL
│   └── tvdi_cnn.py          TVDI_CNN
│
├── evaluation/              trained models valuation
│   ├── detection.py         Metrics (threshold)
│   ├── localization.py      LocalizationMetrics (MND, ...)
│   ├── evaluate.py          evaluate() depending on method's tasks
│   └── plots.py             figures
│
└── experiments/
    └── runner.py            run(), load_trained(), plot_run()

configs/runs/                One JSON configuration for each run
```

---

## 4. Functionalities

### 4.1 Data (`data/`)

**`GWDataset`** is the common interface / structure for every datasets :

| Attrinutes | Shape | Description |
|---|---|---|
| `X` | (n, C, L) | Raw signals ;  channel = trasmitter-receiver paths   |
| `y` | (n,) | 0 = sain, 1 = endommagé |
| `groups` | (n,) | Measurement blocks (consecutive, near-identical measurements, grouped together) |
| `meta` | DataFrame | One row per signals : state, timestamp, temperature, frequency, … |
| `positions` | (n, 2) | Damage position (`mm`) -->  (NaN si sain ou inconnue) |
| `geometry` | `Geometry` | Plate dimmensions, sensors positions , transimitter-receiver path by channels        |
| `fs` | float | Sampling frequency  |

Usefull methods : 
- `subset(idx)` (signals selection), 
- `select_channels(channels)` ( transimitter-receiver path selection), 
- `describe()`

`positions`, `geometry` and `fs` are optiionnals : a dataset without positions is only use for detection.

**OGW Loader (`Ogw.py`)** :

- Two folder structres : 
  - By states (OGW-2 : `udam/`, `dam_D04/`…) 
  - Flat (OGW-1 : `<timestamp>_baseline_k`, `<Timestamp>_D4`, …) ;
- Parameters : 
  - `subset`, 
  - `freq_khz` (une des 12 fréquences 40–260 kHz), 
  - `channels` (chemins à charger, tous par défaut), 
  - `damage_states`, 
  - `nb_cycles`, 
  - `crop`, 
  - `block_size`, 
  - `temp_range` (ne garder que les mesures dans une plage de température) 
-  The attirbutes `positions` and  `geometry`are set atomatically 
    -  28 damage positions cordinates form OGW specs 
    - 12 sensors : T1 = 1, T2 = 2, ...
- Incomplete measurments (no file with corresponding frequency)  are ignored with a warning message 

### 4.2 Data Separtaion (`data/Split.py`)

A split (`Splits`) i sonly keeping signals indexes. The defined **protocol** descibes how **Train / Validation / Test** sets are build.
`make_splits()` always return a **list of folds**.

| Protocol | Test | Adressed Problem  |
|---|---|---|
| `random` | tirage signal par signal, par classe | performance de référence (optimiste : des mesures quasi identiques peuvent tomber en train et en test) |
| `group` | splitting by acquisition block | idem, sans fuite entre mesures consécutives |
| `temperature` | Measures which temperature is in `test_bands` | Robustness regarding temperature variations |
| `leave_position_out` | One or a group of position for each folds      | Localization of an unseen damage position       |

Contents of **Train** set  depend on : `TRAIN_ON` :

- `"healthy"` (unsupervides methods) : Training on health signals only
- `"all"` (supervised methods) : Training with healthy and damged signals

With the `leave_position_out` protocol, the parameter `positions` defines folds :

```json
"positions": ["D4", "D16"]                     // two folds
"positions": [["D1", "D2", "D3", "D4"]]        // one folds, 4 positions exclude of training 
"positions": [[65, 400]]                       // position cordinnates in mm
```

Chexk on every split : 
- no overlap between sets, 
- no damaged signals in the training set for unsupervised methods
- no shared blocks when using `group`. 

The held-out position never appears in **Validation**.

### 4.3 Augmentation and Normalisation

- **Augmentation (`data/augmentation.py`)** : this module handle the different data augmentation methods.  
  1. white noise : proportionnal to the magnitude of the copied signal. Always applied after the splits, that way copies of a signal are inthe same set.  The number of copies  are defined separetly for Train, Validation and Test sets.
- **Normalisation (`data/preprocessing.py`)** : `Scaler` (`minmax`, `standard`, `none`) over signals shape as (n, C, L) and computed on the Trian set.

### 4.4 Features extraction (`features/`)

- **`BaselineBank`** : List of baseline measurment and methods for baseline selection :
  - `obs` (*Optimal Baseline Selection*) : avearge of the most simalar k baseline measurments (in signal or temperature)
  - `obs+bss` : same, with time streching (*Baseline Signal Stretch*) in ordr to compressed temperature
  - `mean` : average of all baseline signals in the bank
- **`tvdi`** : Time Varying Damage Index (Zhang et al. 2021)

### 4.5 Models (`models/`)

This defines only the architecture of yhe models / network. Each new class inherits from `BaseModel`, which provides :

- `DEFAULTS` et `SEARCH_SPACE` : hyperparameters and search sapce for tuning
- `freeze(names)` : freeze of specific module (Transfert Learning) (Sawant et al. 2023 freeze decoder)
- `build`, `resolve_params`, `split_params`, `count_params`.

**Implemeneted models / networks**

| Networks | Description | Settings |
|---|---|---|
| `AE` | Dense AutoEncodeur | deepth and bottleneck size |
| `CAE` | Convolutional AutoEncodeur | layers, filters, kernel, downsampling (stride or *max-pooling*) bottleneck (convolutional or dense), decodeur (upsampling or Transposed convolution) |
| `CNN1D` | 1D-CNN for regression | 2 concolutional blocs, dense layers, output : (x, y) |

### 4.6 Training and Tuning (`learning/`)

- **Tasks (`tasks.py`)** : a tasks defines the ***loss*** and the ***output*** of a network, regardingless it's architecture.
  - `Reconstruction` : Mean Squared Error (MSE) between the ***output*** and the ***input*** : defines an anomly scores
  - `Regression` :  Mean Squared Error (MSE) between the ***prediction*** and the ***target***
- **Training (`training.py`)** :
  - `train_model()` build a network, can load pre-trained weights and freez layers 
  - `fit()` optimiser (`adam`, `adamw`, `sgd`), validation and the early-stopping 
  - `predict()` rteurn the task's output for every signal
- **Hyperparameters search (`tuning.py`)** : ***Optuna***, sampling with `random`, `tpe` or `grid`, over the `SEARCH_SPACE`. The goals cabn be either :
  - `val_loss`: minimize the validation loss ;
  - `pr_auc` or `roc_auc` : maximize the Area Under the ***PR*** or ***ROC*** curve ;
  - `mnd` : minimize the Mean Normalized Distances (MND).

  Results are saved in `best_params.json` and `trials.csv`.

### 4.7 Methods (`methods/`)

A **method** is a complete pipeline :

```python
method  = get_method("TVDI_CNN")(params, train_config, device, seed)
history = method.fit(train_ds, validation_ds)
pred    = method.predict(test_ds)

method.save(path)   /   Method.load(path)
```

| Attributes | Role |
|---|---|
| `TASKS` | Evaluated task : `("detection",)` or  `("localization",)`    |
| `TRAIN_ON` | `"healthy"` (unsupervised) or `"all"` (supervised) |
| `MODEL` | model of this  specific methods (can be more teh one)             |
| `DEFAULTS`, `SEARCH_SPACE` | method's specific hyperparameters      |

All the differentsimplemented methods are described in [7](#7-méthodes-implémentées-et-résultats-obtenus).

### 4.8 Evaluation (`evaluation/`)

The ***runner*** computes metrics depending the method's tasks.

**Détection (`detection.py`)**

- Threshold computed over ***validation basline signals*** : 
  1. `mean_std` (mean + k standard deviation), 
  2. `quantile`
  3. `youden`
- ***PR-AUC, ROC-AUC, F1***, precision, recall, false positive rate (FPR), confusion matrix.

**Localisation (`localization.py`)**

- **MND** (*mean normalized distance*) : ration between the mean error and the size of the plate ;
- Mean, median and maximal error in mm ;
- `acc@0.05`, `acc@0.1`, `acc@0.2`: proportion of defects localized within 5%, 10%, or 20% of the plate size

**Figures (`plots.py`)**

- Detection repport : learning curve, scores distribution + threshold,  confusion matrix ;
- Localisation map : represent the plate with the transucers and real positions againts predicted ones ;

### 4.9 Runs (`experiments/`)

`run(config)` executes :

1. Dataset loading 
2. Fold construction regarding `TRAIN_ON` protocol
3. Data augmentation
4. Hyperparameters search on the fiorst fold ***(if activated)***
5. Training and evaluation loop for each folds and seed
6. Summary : mean ± std over seeds for eac folds, and over folds

Results structure:

```
results/
├── summary.csv                      one row per run
└── <run_name>/
    |
    ├── config.json                  complet used configuration
    |
    ├── best_params.json             hyperparameters searh
    ├── trials.csv 
    |
    ├── summary.json                 folds and global metrics 
    └── [fold_<name>/]               one folder for each folds
        ├── split.npz                splits indexes
        └── seed_<k>/
            ├── method.pt            method's network weights
            ├── predictions.npz      predictions, labels, positions, thresholds
            ├── history.json         training history
            ├── metrics.json         Validation and Test metrics
            └── *.png                figures
```

`load_trained(seed_dir)` load a trained model
`plot_run(run_dir, seed)` plots figures without re-training

### 4.10 Configuration

An experiments is entierly defines by a configuration JSON file, validated auwhen loading : an unknown key or parameters produce an error.

| Section | Contents |
|---|---|
| `name`, `seed`, `output_dir`, `device` | identification   |
| `data` | `dataset`, `dir_path`, loader `params`   |
| `protocol` | `name`, ratios, `damaged_validation_ratio`, `sampling`, `test_bands`, `positions` |
| `augmentation` | `method`, `params`, `copies` (per sets), `keep_original` |
| `method` | `name`, `params`,`search_space` |
| `training` | `epochs`, `patience`, `num_workers` |
| `tuning` | `enabled`, `objective`, `n_trials`, `method`,  pruning |
| `threshold` | method and value of detection thresholds     |
| `evaluation` | `n_seeds`, `plots` |

The validation of the coniguration also checks coherence between the search objectives and the methods. For exemple `mnd` needs a localization method

---
## 5. Usage

```bash
# training + evaluation (+ hyperparameters search if tuning.enabled)
python src/main.py configs/runs/<config>.json

python src/main.py configs/runs/<config>.json --no-tune        # use best_params.json or method.params
python src/main.py configs/runs/<config>.json --tune-only      # hyperparameters search alone
python src/main.py configs/runs/<config>.json --plot --seed 1  # figure of a trained model
```

Configuration example (localization over ***OGW-1***)  :

```json
{
    "name": "TVDI_CNN_OGW-1_lpo_40kHz",
    
    "data": {
        "dataset": "OGW", 
        "dir_path": "./datasets/", 
        "params": {
            "subset": "OGW-1", 
            "freq_khz": 40
        }
    },
    
    "protocol": {
        "name": "leave_position_out",
        "train_ratio": 0.7, 
        "validation_ratio": 0.15, 
        "test_ratio": 0.15,
        "positions": [
            ["D9","D10","D11","D12"], 
            ["D13","D14","D15","D16"], 
            ["D17","D18","D19","D20"]
        ]
    },
    "method": {
        "name": "TVDI_CNN",
        "params": {
            "transducers": [2, 5, 8, 11], 
            "n_models": 3, 
            "include_healthy": false, 
            "t_len_us": 1000.0
        }
    },
    
    "training": {
        "epochs": 200, 
        "patience": 100
    },
    
    "evaluation": {"n_seeds": 3}
}
```

---

## 6. Implemented methods

Diffrenets methods have been implemented, demonstrating the testbech efficiency :  

### 6.1 CAE & AE - Unsupervised detection 

- **Principle :** A convolutional (CAE) or dense (AE) AutoEncoder learns to reconstruct **healthy** signals. A damaged signal is poorly reconstructed, and the reconstruction error serves as the anomaly score.
- **Method-specific parameters :** `scaler`, `channel_reduce`, plus the full network architecture (e.g., the Sawant et al. 2023 configuration: 2 layers of 16 filters, kernel sizes 8 and 16, *max-pooling*, dense bottleneck of 16).

### 6.2 CAE_TL - CAE per path with Transfer Learning

Based on ***Unsupervised learning framework for temperature compensated damage identification and localization in ultrasonic guided wave SHM with transfer learning***, Sawant et al. 2023

- **Principle**: One `CAE` per transmitter-reciever path. 
  1. A reference path is trained from scratch.
  2. The other paths are initialized from its weights with the encoder frozen, and only the remaining layers are fine-tuned.
  3. Each path is assigned its own  threshold based on its healthy validation scores.
  4. Path scores, normalized by their respective thresholds, are fused (maximum or mean).
- **Parameters:** `paths`, `base_path`,, `transfer`, `freeze`, `finetune`, `path_threshold`, `fusion`, `localization`, `rapid_beta`, `grid_step_mm`

### 6.3 TVDI_CNN — Supervised Localization (Zhang et  2021)

- **Principle:**
  1. For each path, the ***TVDI*** computes, the energy ratio between the measurement and a healthy baseline
  2. ***Path TVDIs*** are concatenated and fed into a ***1D CNN*** that regresses the $(x, y)$ location
- **Adaptations to OGW:**
  - Healthy baseline selected via OBS for temperature compensation.
  - Plate symmetries (flips and 180° rotation) instead of the paper's 90° rotations, which are not possible with two rows of sensors.
  - `include_healthy` option to separate detection from localization.
- **Parameters:** `transducers`, window (`t_start_us`, `t_len_us`, `decim`), ***TVDI*** (`n_cycles`, `band`, `di_type`, `log_tvdi`), baseline (`baseline_mode`, `obs_k`, `obs_metric`, `bank_fraction`), `symmetry_augment`, `include_healthy`, `n_models`.

---
## 7. Known Limitations and Future Directions

**Data limitations**
- **OGW- 1 :** only one measurement per location (30 damaged measurements for 28 locations). Training struglle to generaliztion 
- **OGW-2 :** only 4 damages locations, very limited for localization training.

**Future directions**
- Combining OGW-1 (many locations) and OGW-2 (many measurements): same plate, separate healthy baselines per campaign, and location balancing.