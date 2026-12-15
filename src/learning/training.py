"""
Generic training of ONE network (BaseModel) for a Task.

    train_model() : build a model from its hyperparameters, (load pre-trained weights, freeze layers), fit it
    fit()         : training + validation loop, early stopping, best weights restored
    predict()     : output of the task for every signal of X (anomaly scores, coordinates ...)
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import tqdm
import copy
import torch
import torch.optim as optim
import numpy as np

from torch.utils.data import DataLoader, TensorDataset

import tools

from models import BaseModel
from .tasks import Task


#============================================================================================================================#
#--------------------------------------------------------- CONSTANT ---------------------------------------------------------#
#============================================================================================================================#
OPTIMIZERS = {
    "adam"  : optim.Adam,
    "adamw" : optim.AdamW,
    "sgd"   : optim.SGD,
}

#============================================================================================================================#
#--------------------------------------------------------- FUNCTION ---------------------------------------------------------#
#============================================================================================================================#
def train_model(model_cls    : type[BaseModel],
                params       : dict,
                task         : Task,
                train        : tuple,
                validation   : tuple,
                train_config : dict,
                seed         : int,
                device,
                init_state   : dict = None,
                freeze       : list[str] = None,
                on_epoch_end = None,
                verbose      : bool = True) -> tuple[BaseModel, dict]:

    """
    Build and train a new model from `params`

    Args:
    ----------
    model_cls    : (type[BaseModel]) model class (e.g. ConvAutoEncoder)
    params       : (dict) hyperparameters (architecture + training parameters) -- other keys are ignored
    task         : (Task) how the model is trained (learning.tasks)
    train        : (X, y) training set       -- X of shape (n, C, L) or (n, L)
    validation   : (X, y) validation set     -- None : no early stopping, last epoch kept
    train_config : (dict) "training" section of the config (epochs, patience, num_workers)
    seed         : (int) random seed for this training
    device       : (torch.device) cpu or cuda
    init_state   : (dict) state_dict of a pre-trained model (transfer learning) -- defaults None
    freeze       : (list[str]) sub-modules frozen before training -- e.g. ["encoder", "to_latent"]
    on_epoch_end : optional callback(epoch, model, val_loss), e.g. Optuna pruning
    verbose      : (bool) whether to show a progress bar -- defaults True

    Returns:
    ----------
    (model, history) : (tuple) trained model and training history (train + validation loss)
    """

    #---------------------------------------------
    tools.set_seed(seed)

    X_train                      = _as_3d(train[0])
    (archi_params, train_params) = model_cls.split_params(model_cls.resolve_params(
                                       {k: v for k, v in params.items() if k in model_cls.DEFAULTS}))

    model = model_cls(input_length=X_train.shape[-1], in_channels=X_train.shape[1], **archi_params)

    #--------------------
    if init_state is not None:
        model.load_state_dict(init_state)

    if freeze:
        model.freeze(freeze)

    #--------------------
    history = fit(model        = model,
                  task         = task,
                  train        = train,
                  validation   = validation,
                  **train_params,
                  epochs       = train_config["epochs"],
                  patience     = train_config["patience"],
                  device       = device,
                  num_workers  = train_config.get("num_workers", 0),
                  seed         = seed,
                  on_epoch_end = on_epoch_end,
                  verbose      = verbose)

    return (model, history)

#================================================================================#
def fit(model        : BaseModel,
        task         : Task,
        train        : tuple,
        validation   : tuple,
        *,
        lr           : float,
        batch_size   : int,
        optimizer    : str          = "adam",
        weight_decay : float        = 0.0,
        epochs       : int          = 100,
        patience     : int          = 10,
        min_delta    : float        = 0.0,
        device       : torch.device = torch.device("cpu"),
        num_workers  : int          = 0,
        seed         : int          = None,
        on_epoch_end                = None,
        verbose      : bool         = True) -> dict:

    """
    Generic training and validation loop.

    The task defines the loss (task.loss), the loop only handles
    optimisation, validation, early stopping and keeps the best weights.

    Args
    ----------
    model        : BaseModel to train (moved to `device`)
    task         : Task (Reconstruction, Regression ...)
    train        : (X, y) training set
    validation   : (X, y) validation set for the validation loss and early stopping -- None : disabled

    lr | batch_size | optimizer | weight_decay : optimisation hyperparameters

    epochs       : (int) maximum number of epochs
    patience     : (int) number of epochs without improvement for early stopping | if <= 0 -> disabled
    min_delta    : (float) minimum decrease of the validation loss to count as an improvement
    device       : (torch.device) device to perform training -- defaults device = "cpu"
    num_workers  : (int) DataLoader workers -- defaults : num_workers = 0
    seed         : (int) seed of the training batches order
    on_epoch_end : optional callback(epoch, model, val_loss), e.g. Optuna pruning
    verbose      : (bool) whether to show a progress bar -- defaults : verbose = True

    Returns
    ----------
    history : (dict) {"train_loss": [], "val_loss": [], "best_epoch": int, "best_val_loss": float}
    """

    #---------------------------------------------
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"unknown optimizer : {optimizer} (available : {list(OPTIMIZERS)})")

    trainable = [p for p in model.parameters() if p.requires_grad]      # TL ==> frozen layers excluded

    if not trainable:
        raise ValueError("no trainable parameter : every layer of the model is frozen")

    optim = OPTIMIZERS[optimizer](trainable, lr=lr, weight_decay=weight_decay)

    #---------------------------------------------
    use_val      = (validation is not None) and (len(validation[0]) > 0)
    train_loader = _loader(*train, task=task, batch_size=batch_size, shuffle=True, num_workers=num_workers, seed=seed)
    val_loader   = _loader(*validation, task=task, batch_size=max(batch_size, 256), shuffle=False,
                           num_workers=num_workers) if use_val else None

    #---------------------------------------------
    history    = {"train_loss": [], "val_loss": [], "best_epoch": 0, "best_val_loss": float("inf")}
    best_state = copy.deepcopy(model.state_dict())
    impatience = 0

    pbar = tqdm.tqdm(range(epochs), desc="Training ", unit="epoch", disable=not verbose)

    model.to(device)

    for epoch in pbar:

        #------------------------- TRAIN -------------------------#
        model.train()
        train_loss = 0.0

        for batch in train_loader:

            batch = [b.to(device, non_blocking=True) for b in batch]

            optim.zero_grad()

            loss = task.loss(model, batch)
            loss.backward()

            optim.step()

            train_loss += loss.item() * len(batch[0])

        train_loss /= len(train_loader.dataset)

        #------------------------- VALIDATION ---------------------#
        val_loss = validation_loss(model, task, val_loader, device) if use_val else train_loss

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss if use_val else None)

        pbar.set_postfix({"train": f"{train_loss:.3e}", "val": f"{val_loss:.3e}" if use_val else "-"})

        #------------------------------
        if (not use_val) or (val_loss < history["best_val_loss"] - min_delta):

            history["best_epoch"]    = epoch
            history["best_val_loss"] = val_loss

            impatience = 0
            best_state = copy.deepcopy(model.state_dict())

        else:
            impatience += 1

        #------------------------------
        if on_epoch_end is not None:
            on_epoch_end(epoch, model, val_loss)

        if use_val and patience > 0 and impatience >= patience:
            break

    pbar.close()

    #---------------------------------------------
    model.load_state_dict(best_state)

    return history

#================================================================================#
def _as_3d(X) -> np.ndarray:

    X = np.asarray(X, dtype=np.float32)
    return X[:, None, :] if X.ndim == 2 else X

#================================================================================#
def _loader(X           : np.ndarray,
            y           : np.ndarray,
            task        : Task,
            batch_size  : int,
            shuffle     : bool,
            num_workers : int = 0,
            seed        : int = None) -> DataLoader:

    """
    DataLoader returning (x, y) batches, x of shape (batch, C, L), y with the dtype of the task

    Args
    ----------
    X           : (np.ndarray) input signals - shape (n, C, L) or (n, L)
    y           : (np.ndarray) targets : labels (Reconstruction, unused) or values (Regression)
    task        : (Task) gives the dtype of y
    batch_size  : (int) number of signals in one batch
    shuffle     : (bool) Whether to shuffle signals for each epoch
    num_workers : (int) number of parallel process for batches preparation
    seed        : (int) random generator initialization, allows to reproduce the shuffle

    Returns
    ----------
    loader : (DataLoader) dataloader for the loaded data
    """

    #---------------------------------------------
    X_tensor = torch.as_tensor(_as_3d(X))
    y_tensor = torch.as_tensor(np.asarray(y), dtype=task.TARGET_DTYPE)

    #--------------------
    dataset   = TensorDataset(X_tensor, y_tensor)
    generator = torch.Generator().manual_seed(seed) if seed is not None else None

    return DataLoader(dataset     = dataset,
                      batch_size  = int(batch_size),
                      shuffle     = shuffle,
                      num_workers = num_workers,
                      generator   = generator,
                      pin_memory  = torch.cuda.is_available())

#================================================================================#
@torch.no_grad()
def validation_loss(model  : BaseModel,
                    task   : Task,
                    loader : DataLoader,
                    device : torch.device) -> float :

    """
    Mean loss of the model over a DataLoader
    """

    #---------------------------------------------
    model.eval()
    (total, n) = (0.0, 0)

    for batch in loader:

        batch  = [b.to(device, non_blocking=True) for b in batch]
        total += task.loss(model, batch).item() * len(batch[0])
        n     += len(batch[0])

    return total / max(n, 1)

#================================================================================#
@torch.no_grad()
def predict(model      : BaseModel,
            task       : Task,
            X          : np.ndarray,
            device     : torch.device,
            batch_size : int = 256) -> np.ndarray:

    """
    Output of the task for every signal of `X` (anomaly scores, coordinates ...)

    Args
    ----------
    model      : (BaseModel) trained model
    task       : (Task) task the model was trained for
    X          : (np.ndarray) input signals -- shape (n, C, L) or (n, L)
    device     : (torch.device) cpu or cuda
    batch_size : (int) size of a single batch

    Returns
    ----------
    out : (np.ndarray) one output per signal -- (n,) for scores, (n, k) for regression
    """

    #---------------------------------------------
    if len(X) == 0:
        return np.empty(0, dtype=np.float64)

    model.eval()
    model.to(device)

    X_tensor = torch.as_tensor(_as_3d(X))
    out      = []

    for i in range(0, len(X_tensor), batch_size):
        out.append(task.predict(model, X_tensor[i : i + batch_size].to(device)).cpu())

    return torch.cat(out).numpy().astype(np.float64)
