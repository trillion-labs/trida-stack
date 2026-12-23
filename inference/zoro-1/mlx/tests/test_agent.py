import pytest

from trida_mlx.agent import _safe_eval


@pytest.mark.parametrize("expr, value", [
    ("2**10", 1024), ("2**-1", 0.5), ("(-2)**3", -8), ("2.5**2", 6.25), ("1**9**9", 1),
    ("7**20000 % 13", pow(7, 20000, 13)),
])
def test_calculator_works_out_a_power(expr, value):
    assert _safe_eval(expr) == value


# the last one hangs with no exponent above 999
@pytest.mark.parametrize("expr", ["9**9**9", "7**(10**7)", "(-9)**9**9", "((9**999)**999)**999"])
def test_calculator_refuses_a_power_too_large_to_work_out(expr):
    with pytest.raises(ValueError, match="too large"):
        _safe_eval(expr)
