"""
A Task defines HOW a network is trained and WHAT it outputs, independently of its architecture :

    Reconstruction : autoencoders (AE, CAE) -- loss = MSE(x_hat, x), output = anomaly score per signal
    Regression     : regressors (CNN1D)     -- loss = MSE(y_hat, y), output = predicted values (e.g. coordinates)

The generic training loop (learning.training.fit) only calls task.loss() and task.predict().
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import torch
import torch.nn.functional as nn_func


#============================================================================================================================#
#---------------------------------------------------------- CLASS -----------------------------------------------------------#
#============================================================================================================================#
class Task:

    """
    Common interface of a task

        - loss(model, batch)  -> scalar loss minimised by the training loop | batch = [x, y]
        - predict(model, x)   -> output of the task for a batch of signals
    """

    #---------------------------------------------
    NAME          = "task"
    TARGET_DTYPE  = torch.long          # dtype of y in the DataLoader

    #================================================================================#
    def loss(self, model, batch: list) -> torch.Tensor:
        raise NotImplementedError

    #================================================================================#
    def predict(self, model, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

#================================================================================#
class Reconstruction(Task):

    """
    Reconstruction of the input signal (unsupervised anomaly detection)

        loss    : MSE between the reconstruction and the input
        predict : anomaly score per signal = reconstruction MSE, mean over time then
                  `channel_reduce` over the channels ("max" : CAE convention | "mean" : AE convention)
    """

    #---------------------------------------------
    NAME = "reconstruction"

    #================================================================================#
    def __init__(self, channel_reduce: str = "max"):

        if channel_reduce not in ("max", "mean"):
            raise ValueError(f"channel_reduce must be 'max' or 'mean' : {channel_reduce}")

        self.channel_reduce = channel_reduce

    #================================================================================#
    def loss(self, model, batch):

        x = batch[0]
        return nn_func.mse_loss(model(x), x)

    #================================================================================#
    def predict(self, model, x):

        err = ((model(x) - x) ** 2).mean(dim=2)                      # (batch, channels)
        return err.amax(dim=1) if self.channel_reduce == "max" else err.mean(dim=1)

#================================================================================#
class Regression(Task):

    """
    Supervised regression of continuous targets (e.g. damage coordinates)

        loss    : MSE between the predictions and the targets y
        predict : model output
    """

    #---------------------------------------------
    NAME         = "regression"
    TARGET_DTYPE = torch.float32

    #================================================================================#
    def loss(self, model, batch):

        (x, y) = batch[0], batch[1]
        return nn_func.mse_loss(model(x), y)

    #================================================================================#
    def predict(self, model, x):

        return model(x)

