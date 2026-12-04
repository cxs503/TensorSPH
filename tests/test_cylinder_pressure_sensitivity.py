import numpy as np
import pytest

from benchmarks.xval_fsi2.verify_cylinder_pressure_sensitivity import coefficients


@pytest.mark.parametrize("count,degree", [(3, "affine"), (8, "quadratic")])
def test_independent_intercept_functional(count, degree):
    points = np.array([[.4, -.5], [.4, .4], [.9, 0.], [.2, .7],
                       [.65, .1], [.8, -.3], [.1, -.2], [.75, -.8]])[:count]
    actual, weights = coefficients(points, True)
    assert actual == degree
    x, y = points.T
    p = 4. + 3*x + 2*y
    if degree == "quadratic":
        p += 3*x*x + x*y - 7*y*y
    assert weights @ p == pytest.approx(4., abs=1e-12)
    assert weights @ np.sign(weights) == pytest.approx(np.linalg.norm(weights, ord=1))
