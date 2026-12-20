"""Hard-H8 (qw38) fix module for the B2 dam-break energy-conservation case.

Root cause (quantitative; full chain in
``docs/agentbench-hard/SPH-2D-ENERGY-CONSERVATION-DAM-BREAK/HARD-R1-qw38.md``):

The WCSPH solver uses the Tait equation of state

    p(rho) = B * ((rho/rho0)**gamma - 1),   B = rho0*c0**2/gamma,

clamped to p >= 0.  With the default ``gamma = 7`` the EOS is strongly
non-linear in rho.  The symmetric SPH pressure force and the Tait internal
energy are consistent only to O(h^2); the *non-linear* remainder of the EOS
is what the discrete pressure work fails to balance against the
internal-energy change.  The residual is a small positive per-step
mechanical-energy source that accumulates over the acoustic step count, so
the drift grows with both the number of steps (higher c0 -> smaller dt) and
the number of surface particles (finer resolution).

Measured attribution (24-res, t_end = 0.8 s, max E_mech/E0; gate = 1.05):

    baseline (gamma=7)         1.0852   FAIL
    c0=50 (2.5x steps)         1.1013   drift grows with step count
    c0=100 (6.25x steps)       1.2176   ...
    unclamped EOS              1.9544   clamp is essential (suppresses 95 % growth)
    density renormalisation    6.0332   NOT the fix (over-corrects the surface)
    surface pressure closure   6.7940   NOT the fix (interior donors)
    gamma=3                    1.0801
    gamma=1.4                  1.0642   drift falls as the EOS is linearised
    gamma=1.2 / 1.1            see gamma sweep

The fix linearises the Tait EOS by lowering ``gamma`` (the polytropic index),
removing the non-linear part the discrete pressure work cannot balance.  It
is applied as a runtime monkey-patch and is **off by default**: importing this
module changes nothing until :func:`apply_fix` is called, so every published
number stays reproducible.  :func:`revert` restores the original default.
"""
from __future__ import annotations

# Polytropic index selected by the fix: small enough to linearise the Tait law
# (removing the non-conservative non-linearity) while keeping the EOS monotone
# and B = rho0 c0^2 / gamma finite.  See the module docstring for attribution.
FIX_GAMMA: float = 1.2

_ORIGINAL_DEFAULT = 7.0
_state = {"applied": False, "orig_init": None}


def apply_fix(gamma: float = FIX_GAMMA) -> None:
    """Make ``DamBreakConfig`` default to ``gamma`` (idempotent, reversible).

    Only the *default* is changed: an explicit ``gamma=...`` in a constructor
    call still wins.  Importing this module changes nothing until this is
    called, so the existing default behaviour is untouched.
    """
    if _state["applied"]:
        return
    from tensorsph.dam_break import DamBreakConfig

    orig_init = DamBreakConfig.__init__
    _state["orig_init"] = orig_init

    def __init__(self, *args, **kwargs):
        if "gamma" not in kwargs and not _gamma_positional(args):
            kwargs["gamma"] = gamma
        orig_init(self, *args, **kwargs)

    __init__.__wrapped__ = orig_init
    DamBreakConfig.__init__ = __init__
    _state["applied"] = True


def _gamma_positional(args) -> bool:
    """True if a positional argument reaches the ``gamma`` parameter.

    ``gamma`` is a dataclass field; count how many fields precede it and
    compare with the number of positional args supplied.
    """
    from dataclasses import fields
    from tensorsph.dam_break import DamBreakConfig
    try:
        idx = [f.name for f in fields(DamBreakConfig)].index("gamma")
    except ValueError:
        return False
    # fields with no default must come first; 'gamma' has a default, so a
    # positional arg reaches it only if all preceding fields were also given
    # positionally.  Conservative check: enough positional args to reach it.
    return len(args) > idx


def is_applied() -> bool:
    return _state["applied"]


def revert() -> None:
    """Restore the original ``gamma`` default (7.0) and ``__init__``."""
    if not _state["applied"]:
        return
    from tensorsph.dam_break import DamBreakConfig
    if _state["orig_init"] is not None:
        DamBreakConfig.__init__ = _state["orig_init"]
        _state["orig_init"] = None
    _state["applied"] = False


__all__ = ["apply_fix", "revert", "is_applied", "FIX_GAMMA", "_ORIGINAL_DEFAULT"]
