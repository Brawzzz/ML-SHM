"""
Unsupervised detection by reconstruction : ONE autoencoder for every channel of the dataset.

    fit     : scaler fitted on the healthy training signals, autoencoder trained on them
              (early stopping on the healthy validation signals)
    predict : anomaly score = reconstruction MSE (mean over time, max | mean over channels)

    CAE : models.ConvAutoEncoder     AE : models.AutoEncoder

This is the previous learning.run pipeline, wrapped in the Method interface.
"""

#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
from data import GWDataset, Scaler
from learning.tasks import Reconstruction
from learning.training import train_model, predict

from .base import Method, Prediction


#============================================================================================================================#
#---------------------------------------------------------- CLASS -----------------------------------------------------------#
#============================================================================================================================#
class ReconstructionMethod(Method):

    #---------------------------------------------
    NAME     = "reconstruction"
    TASKS    = ("detection",)
    TRAIN_ON = "healthy"
    MODEL    = "CAE"

    DEFAULTS = {
        "scaler"         : "minmax",       # "minmax" | "standard" | "none"
        "channel_reduce" : "max",          # anomaly score over the channels : "max" | "mean"
    }

    #================================================================================#
    def fit(self,
            train        : GWDataset,
            validation   : GWDataset,
            on_epoch_end = None,
            init_state   : dict = None,
            freeze       : list = None) -> dict:

        """
        Args
        ----------
        train, validation : (GWDataset) only the healthy signals are used
        on_epoch_end      : optional callback(epoch, model, val_loss) -- Optuna pruning
        init_state        : (dict) pre-trained weights (transfer learning) -- defaults None
        freeze            : (list[str]) sub-modules frozen before training -- defaults None

        Returns
        ----------
        history : (dict) training history of the autoencoder
        """

        #---------------------------------------------
        self.task   = Reconstruction(self.params["channel_reduce"])
        self.scaler = Scaler(self.params["scaler"]).fit(train.X[train.y == 0])

        X_train = self.scaler.transform(train.X[train.y == 0])
        X_val   = self.scaler.transform(validation.X[validation.y == 0]) if validation is not None else None

        validation_set = (X_val, validation.y[validation.y == 0]) if (X_val is not None and len(X_val)) else None

        #---------------------------------------------
        (self.model, history) = train_model(model_cls    = self.model_cls(),
                                            params       = self.params,
                                            task         = self.task,
                                            train        = (X_train, train.y[train.y == 0]),
                                            validation   = validation_set,
                                            train_config = self.train_config,
                                            seed         = self.seed,
                                            device       = self.device,
                                            init_state   = init_state,
                                            freeze       = freeze,
                                            on_epoch_end = on_epoch_end,
                                            verbose      = self.verbose)
        return history

    #================================================================================#
    def predict(self, ds: GWDataset) -> Prediction:

        #---------------------------------------------
        scores = predict(self.model, self.task, self.scaler.transform(ds.X), self.device)

        return Prediction(scores=scores)

    #================================================================================#
    def models(self) -> dict:

        return {"model": self.model} if hasattr(self, "model") else {}

#================================================================================#
class CAEMethod(ReconstructionMethod):

    """
    Convolutional autoencoder -- every channel of X as an input channel
    """

    NAME  = "CAE"
    MODEL = "CAE"

#================================================================================#
class AEMethod(ReconstructionMethod):

    """
    Dense autoencoder -- every channel of X flattened
    """

    NAME     = "AE"
    MODEL    = "AE"
    DEFAULTS = {**ReconstructionMethod.DEFAULTS, "channel_reduce": "mean"}
