"""An under-resolved steady sweep must report why it cannot qualify."""
from benchmarks.couette.run import REFERENCE_RESOLUTION, verdict


def test_coarse_only_ladder_explains_missing_qualification():
    resolution = REFERENCE_RESOLUTION - 1
    ladder = [{"resolution_H_over_dx": resolution, "metrics": {"interior_l2": 0.0}}]
    result = verdict([], ladder, {"metrics": {"flux_ratio": 0.0}})
    assert result["status"] == "FAIL"
    assert result["gated_results"] == []
    assert result["reasons"] == [
        f"finest H/dx={resolution} is below the required H/dx={REFERENCE_RESOLUTION}"
    ]
