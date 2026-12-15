#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import torch.nn as nn

from typing import Self


#============================================================================================================================#
#--------------------------------------------------------- CONSTANT ---------------------------------------------------------#
#============================================================================================================================#
ACTIVATIONS = {

    "relu"       : nn.ReLU,
    "leaky_relu" : nn.LeakyReLU,
    "gelu"       : nn.GELU,
    "elu"        : nn.ELU
}

#============================================================================================================================#
#---------------------------------------------------------- CLASS -----------------------------------------------------------#
#============================================================================================================================#
class BaseModel(nn.Module):

	"""
	Common interface of every PyTorch ARCHITECTURE of the project.

	A model is only a network : it does not know whether it is used for detection or localization.
	How it is trained and what it outputs (loss, anomaly score, coordinates) is defined by a Task
	(learning.tasks : Reconstruction, Regression), chosen by the method that uses the model.

	A model OWNS its hyperparameters :

		- DEFAULTS     : value of every hyperparameter (architecture + training : lr, batch_size, ...)
		- SEARCH_SPACE : how each tunable hyperparameter is sampled by Optuna

	A subclass implements :

		- __init__(input_length, in_channels, **architecture_params)
		- forward(x)    x : (batch, in_channels, input_length)

	SEARCH_SPACE example :

		{
			"n_layers"      : [2, 3, 4],
			"base_channels" : [8, 16, 32],
			"lr"            : [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
			"batch_size"    : [16, 32, 64],
		}
    """

	#---------------------------------------------
	NAME          : str  = "base"
	DEFAULTS      : dict = {}
	SEARCH_SPACE  : dict = {}

	TRAINING_KEYS = ("lr", "batch_size", "optimizer", "weight_decay")

	#================================================================================#
	def __init__(self, input_length: int, in_channels: int = 1):

		super().__init__()

		self.input_length = input_length
		self.in_channels  = in_channels
		self.frozen = ()

	#================================================================================#
	def freeze(self, names: list[str]) -> tuple[str, ...]:

		"""
		Freeze sub-modules for transfer learning : their parameters are no
		longer trained (requires_grad = False).

		Args
		----------
		names : (list[str]) attribute names of the sub-modules to freeze (e.g. "encoder")

		Returns
		----------
		frozen : (tuple[str]) names actually frozen
		"""

		#---------------------------------------------
		frozen = []

		for name in names:

			module = getattr(self, name, None)

			if not isinstance(module, nn.Module):
				print(f" -> [{self.NAME}] freeze : no sub-module '{name}', ignored")
				continue

			for p in module.parameters():
				p.requires_grad_(False)

			frozen.append(name)

		#--------------------
		if not frozen:
			raise ValueError(f"[{self.NAME}] nothing to freeze among {list(names)}")

		self.frozen = tuple(frozen)
		self.train(self.training)

		return self.frozen

	#================================================================================#
	def train(self, mode: bool = True) -> Self:

		"""
		Overloads of nn.Module.train allowing frozen sub-modules to stay in eval mode
		"""

		#---------------------------------------------
		super().train(mode)

		for name in getattr(self, "frozen", ()):
			getattr(self, name).eval()

		return self

	#================================================================================#
	def count_params(self) -> dict:

		"""
		Return the number of parameters of the model : {"total" : int, "trainable" : int}
		"""

		#---------------------------------------------
		total     = sum(p.numel() for p in self.parameters())
		trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)

		return {"total" : total, "trainable" : trainable}

	#================================================================================#
	@classmethod
	def resolve_params(cls, params: dict = None) -> dict:

		"""
		Update the value of DEFAULTS with the values in `params`. Unknown names raise an error
		"""

		#---------------------------------------------
		params  = dict(params or {})
		unknown = set(params) - set(cls.DEFAULTS)

		if unknown:
			raise ValueError(f"[{cls.NAME}] unknown hyperparameter(s) : {sorted(unknown)} "
			                 f"(available : {sorted(cls.DEFAULTS)})")

		return {**cls.DEFAULTS, **params}

	#================================================================================#
	@classmethod
	def split_params(cls, params: dict) -> tuple[dict, dict]:

		"""
		Separate the model (architecture) and the training hyperparameters -> (model_hp, training_hp)
		Keys that are not in DEFAULTS (e.g. method-level parameters) are ignored.
		"""

		#---------------------------------------------
		model_hp = {k : v for k, v in params.items() if (k in cls.DEFAULTS) and (k not in cls.TRAINING_KEYS)}
		train_hp = {k : v for k, v in params.items() if k in cls.TRAINING_KEYS}

		return (model_hp, train_hp)

	#================================================================================#
	@classmethod
	def build(cls, input_len, params=None, in_channels: int = 1) -> Self:

		"""
		Instanciate a new model from a parameter dictionnary (None -> DEFAULTS)
		"""

		#---------------------------------------------
		params         = cls.resolve_params({k: v for k, v in (params or {}).items() if k in cls.DEFAULTS})
		(models_hp, _) = cls.split_params(params)

		return cls(input_len, in_channels=in_channels, **models_hp)
