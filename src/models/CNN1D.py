#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import torch.nn as nn

from .base import BaseModel, ACTIVATIONS


#============================================================================================================================#
#---------------------------------------------------------- CLASS -----------------------------------------------------------#
#============================================================================================================================#
class LocalizationCNN(BaseModel):

    """
    1D CNN regressor -- Zhang, Li & Ye 2021 (MSSP 147, 107107), Fig. 2.

    Used by methods.tvdi_cnn with learning.tasks.Regression : input = concatenated TVDI of every path,
    output = damage coordinates normalized in [0, 1] (sigmoid).

    Defaults architecture (Fig. 2)
    ----------------------
    Block 1 : 2 x Conv1d(16, k=3) + ReLU -> MaxPool(2) -> Dropout
    Block 2 : 2 x Conv1d(64, k=3) + ReLU -> MaxPool(2) -> Dropout
    Head    : Flatten -> Dense(256) + ReLU -> Dropout -> Dense(n_outputs) -> Sigmoid
    """

    #---------------------------------------------
    NAME = "CNN1D"

    DEFAULTS = {

        #--------------------
        "channels"     : [16, 64],         # filters of each block (2 conv layers per block)
        "kernel_size"  : 3,
        "hidden"       : 256,
        "dropout"      : 0.25,
        "activation"   : "relu",
        "n_outputs"    : 2,
        "sigmoid"      : True,             # outputs in (0, 1) -- labels must be normalized

        #--------------------
        "lr"           : 1e-3,
        "batch_size"   : 32,
        "optimizer"    : "adam",
        "weight_decay" : 0.0,
    }

    SEARCH_SPACE = {
        "kernel_size"  : [3, 5, 7],
        "hidden"       : [128, 256, 512],
        "dropout"      : [0.0, 0.25, 0.5],
        "lr"           : [3e-4, 1e-3, 3e-3],
        "batch_size"   : [16, 32, 64],
    }

    #================================================================================#
    def __init__(self,
                 input_length : int,
                 in_channels  : int   = 1,
                 channels     : list  = (16, 64),
                 kernel_size  : int   = 3,
                 hidden       : int   = 256,
                 dropout      : float = 0.25,
                 activation   : str   = "relu",
                 n_outputs    : int   = 2,
                 sigmoid      : bool  = True):

        """
        Args
        ----------
        input_length : (int) length of the input vector (p paths x M segments for TVDI)
        in_channels  : (int) input channels -- defaults 1
        channels     : (list[int]) filters of each convolutional block -- each block halves the length
        kernel_size  : (int) odd kernel size of every convolution
        hidden       : (int) nodes of the hidden dense layer
        dropout      : (float) dropout after each block and after the hidden layer
        activation   : (str) key of ACTIVATIONS
        n_outputs    : (int) number of regressed values -- 2 for (x, y)
        sigmoid      : (bool) sigmoid on the outputs
        """

        #---------------------------------------------
        super(LocalizationCNN, self).__init__(input_length, in_channels)

        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {list(ACTIVATIONS)} : {activation}")

        if input_length < 2 ** len(channels):
            raise ValueError(f"input_length = {input_length} too short for {len(channels)} pooling blocks")

        #---------------------------------------------
        layers = []
        c_in   = in_channels

        for c_out in channels:

            layers += [nn.Conv1d(c_in,  c_out, kernel_size, padding=kernel_size // 2), ACTIVATIONS[activation](),
                       nn.Conv1d(c_out, c_out, kernel_size, padding=kernel_size // 2), ACTIVATIONS[activation](),
                       nn.MaxPool1d(2), nn.Dropout(dropout)]
            c_in    = c_out

        self.features = nn.Sequential(*layers)

        n_flat = channels[-1] * (input_length // 2 ** len(channels))

        head = [nn.Flatten(), nn.Linear(n_flat, hidden), ACTIVATIONS[activation](), nn.Dropout(dropout),
                nn.Linear(hidden, n_outputs)]

        if sigmoid:
            head.append(nn.Sigmoid())

        self.head = nn.Sequential(*head)

    #================================================================================#
    def forward(self, x):

        """
        x : (batch, in_channels, input_length) -> (batch, n_outputs)
        """

        #---------------------------------------------
        return self.head(self.features(x))
