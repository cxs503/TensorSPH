"""TensorSPH benchmark drivers (case-pool entry points).

This package marker makes the local ``benchmarks/`` tree importable as
``benchmarks.<case>`` from the repo root.  Without it, ``import benchmarks``
resolves to the unrelated TensorDG ``benchmarks`` package installed in
site-packages, which silently shadows this tree and broke every
``from benchmarks.case_* import ...`` in ``__main__.py`` and the test suite
(m29681: ``python -m tensorsph --case stokes_second`` and ``--case
wedge_entry`` both raised ``ModuleNotFoundError`` before this marker existed).
"""
