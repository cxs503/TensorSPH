"""Linear-acoustics SPH verification (1-D periodic acoustic wave tube, 2-D periodic resonance box).

The :mod:`tensorsph.acoustics.wave_tube` module implements the 1-D periodic
SPH solver for the SPH-ACOUSTIC-WAVE-TUBE benchmark: a small-amplitude
sinusoidal pressure/density wave in a quiescent fluid (Tait EOS, ``c0``) that
must propagate at the EOS sound speed ``c0`` without numerical phase error
(Lighthill 1978 Sec. 1; Kinsler et al. 2000 Sec. 5).

The :mod:`tensorsph.acoustics.resonance_2d` module implements the 2-D doubly
periodic SPH solver for the SPH-ACOUSTIC-RESONANCE-2D benchmark: standing
acoustic modes in a periodic box whose modal frequencies
``f_mn = c0 sqrt(m^2+n^2)/L`` are the reference.
"""
from .wave_tube import (
    WaveTubeConfig,
    measure_wave_speed,
    run_wave_tube,
    tait_pressure,
    linear_sound_speed,
)
from .resonance_2d import (
    Resonance2DConfig,
    measure_modal_frequency,
    run_resonance_2d,
    modal_frequency,
)
# NOTE: resonance_2d.tait_pressure is the same Tait law as wave_tube.tait_pressure
# (different config type); it is reachable as tensorsph.acoustics.resonance_2d.tait_pressure
# and is deliberately not re-exported here to avoid shadowing the 1-D name.

__all__ = [
    "WaveTubeConfig",
    "measure_wave_speed",
    "run_wave_tube",
    "tait_pressure",
    "linear_sound_speed",
    "Resonance2DConfig",
    "measure_modal_frequency",
    "run_resonance_2d",
    "modal_frequency",
]
