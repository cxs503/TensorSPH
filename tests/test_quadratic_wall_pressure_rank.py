import pytest
import torch

from benchmarks.xval_fsi2.verify_quadratic_pressure_rank import evaluate


@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, .0005),(torch.float64,1e-10)])
@pytest.mark.parametrize("length_unit", [1.,1000.,1.e13])
@pytest.mark.parametrize("gauge", [0.,1024.])
def test_independent_quadratic_and_degenerate_stations(dtype,tolerance,length_unit,gauge):
    result=evaluate(length_unit,gauge,dtype)
    assert result["supported"]==[True,True,False]
    assert result["surface_pressure_Pa"]==pytest.approx(result["expected_Pa"],rel=0,abs=tolerance)
