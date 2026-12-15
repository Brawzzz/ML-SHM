"""
features package : signal -> feature transforms shared by several methods.

Modules
-------
baseline : BaselineBank -- temperature-compensated baseline selection (OBS, BSS)
tvdi     : time-varying damage index (Zhang et al. 2021) -- crop_and_decimate, tvdi
signal   : preprocessing of Qian et al. 2023 -- wavelet_denoise, boundary_window, normalize, time_shift
"""

from .baseline import BaselineBank, stretch
from .tvdi     import crop_and_decimate, tvdi, band_energy, stft_segments, DI_TYPES

__all__ = ["BaselineBank", "stretch", "crop_and_decimate", "tvdi", "band_energy", "stft_segments", "DI_TYPES",]
