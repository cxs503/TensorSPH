"""Regression tests for the wave-group (packet) capability in wave_flume.

These tests verify:
1. The group_envelope function (analytic raised-cosine hump).
2. The envelope_peak_position function (synthetic wave group).
3. The "group" wave type is accepted by validate_flume and produces a
   valid WaveSpec.
4. The paddle_motion for the "group" type uses the symmetric envelope.

Before the fix (m35165), the benchmark SPH-2D-GRAVITY-WAVE-GROUP measured
the phase speed of a regular wave instead of the group celerity of a wave
group, and the specified resolutions (L/dx=20/40) were rejected by
validate_flume (depth/dx < 6).  These tests fail on the pre-fix code and
pass on the post-fix code.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tensorsph.wave_flume import (
    WaveFlumeConfig,
    envelope_peak_position,
    flume_wave_spec,
    group_envelope,
    paddle_motion,
    validate_flume,
)


class TestGroupEnvelope:
    """Analytic tests of the symmetric raised-cosine envelope."""

    def test_zero_outside(self):
        r, rd, rd2 = group_envelope(-0.1, 3.0)
        assert r == 0.0 and rd == 0.0 and rd2 == 0.0
        r, rd, rd2 = group_envelope(3.1, 3.0)
        assert r == 0.0 and rd == 0.0 and rd2 == 0.0

    def test_peak_at_midpoint(self):
        r, rd, rd2 = group_envelope(1.5, 3.0)
        assert abs(r - 1.0) < 1e-12
        assert abs(rd) < 1e-12
        omega = 2.0 * math.pi / 3.0
        assert abs(rd2 + 0.5 * omega ** 2) < 1e-9

    def test_symmetry(self):
        # r(t) = r(duration - t)
        for t in [0.3, 0.75, 1.2]:
            r1, _, _ = group_envelope(t, 3.0)
            r2, _, _ = group_envelope(3.0 - t, 3.0)
            assert abs(r1 - r2) < 1e-12

    def test_half_at_quarters(self):
        r, _, _ = group_envelope(0.75, 3.0)
        assert abs(r - 0.5) < 1e-12
        r, _, _ = group_envelope(2.25, 3.0)
        assert abs(r - 0.5) < 1e-12


class TestEnvelopePeakPosition:
    """Synthetic wave-group tests of the envelope peak tracker."""

    def test_gaussian_packet(self):
        # A Gaussian-modulated carrier: peak at x0.
        L = 1.0
        x0 = 1.244
        xs = torch.linspace(0.0, 5.0, 501)
        eta = 0.005 * torch.exp(-0.5 * ((xs - x0) / 0.8) ** 2) * \
              torch.cos(2 * math.pi * xs / L - 2.0 * math.pi * 3.0 / 1.072)
        xp = envelope_peak_position(xs, eta, L)
        assert abs(xp - x0) < 0.05  # within half a grid cell

    def test_empty_profile(self):
        xp = envelope_peak_position(torch.tensor([]), torch.tensor([]), 1.0)
        assert math.isnan(xp)

    def test_short_profile(self):
        xp = envelope_peak_position(torch.linspace(0, 1, 4),
                                    torch.linspace(0, 1, 4), 1.0)
        assert math.isnan(xp)


class TestGroupWaveType:
    """The 'group' wave type is accepted and produces a valid spec."""

    def _cfg(self, **kw):
        base = dict(
            flume_length=4.0, depth=0.1, wave_type="group",
            wave_height=0.01, wave_period=1.072431, group_periods=3.0,
            dx=0.005, sound_speed=20.0, dt=4e-4, steps=100,
            output_every=10, sponge_length=1.0, sponge_strength=4.0,
            probes=(1.5, 2.5), settle_time=0.5, viscosity=0.01,
        )
        base.update(kw)
        return WaveFlumeConfig(**base)

    def test_validate_accepts_group(self):
        cfg = self._cfg()
        validate_flume(cfg)  # should not raise

    def test_spec_kind(self):
        cfg = self._cfg()
        spec = flume_wave_spec(cfg)
        assert spec.kind == "group"
        assert spec.wavelength > 0.0
        assert spec.celerity > 0.0

    def test_rejects_short_group(self):
        cfg = self._cfg(group_periods=1.0)
        with pytest.raises(ValueError, match="group_periods"):
            validate_flume(cfg)

    def test_paddle_motion_uses_envelope(self):
        cfg = self._cfg()
        spec = flume_wave_spec(cfg)
        duration = cfg.group_periods * spec.period
        # At t=0 the envelope is zero, so the paddle offset is zero.
        off, sp, ac = paddle_motion(spec, cfg, 0.0)
        assert abs(off) < 1e-12
        # At t=duration the envelope is zero again.
        off_end, _, _ = paddle_motion(spec, cfg, duration)
        assert abs(off_end) < 1e-12
        # In between, the offset is non-zero (the envelope is non-zero).
        off_mid, _, _ = paddle_motion(spec, cfg, duration / 2.0)
        # The carrier sin(omega*t) may be zero at duration/2 for integer
        # group_periods, so check a nearby time instead.
        off_near, _, _ = paddle_motion(spec, cfg, duration / 2.0 + 0.01)
        assert abs(off_near) > 1e-6


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
