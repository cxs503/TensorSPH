"""Linear-acoustics SPH verification (1-D periodic acoustic wave tube).

The :mod:`tensorsph.acoustics.wave_tube` module implements the 1-D periodic
SPH solver for the SPH-ACOUSTIC-WAVE-TUBE benchmark: a small-amplitude
sinusoidal pressure/density wave in a quiescent fluid (Tait EOS, ``c0``) that
must propagate at the EOS sound speed ``c0`` without numerical phase error
(Lighthill 1978 Sec. 1; Kinsler et al. 2000 Sec. 5).
"""
from .wave_tube import (
    WaveTubeConfig,
    measure_wave_speed,
    run_wave_tube,
    tait_pressure,
    linear_sound_speed,
)

__all__ = [
    "WaveTubeConfig",
    "measure_wave_speed",
    "run_wave_tube",
    "tait_pressure",
    "linear_sound_speed",
]
