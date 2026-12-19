"""Regression cases for PHY-01 through PHY-06 and PHY-08/09."""

import math

import pytest
import torch

from tests.conftest import capture_output, run_phyk


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_default_precision(dtype: torch.dtype) -> None:
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        ns = run_phyk("z : ℂ = 1.12345678912345 + 0.12345678912345j\n"
                      "v : R[2] = [1.12345678912345, 2.0]\n")
        assert ns["v"].dtype == dtype
        assert ns["z"].real.dtype == dtype
        if dtype == torch.float64:
            assert ns["z"].item() == 1.12345678912345 + 0.12345678912345j
            assert ns["v"][0].item() == 1.12345678912345
    finally:
        torch.set_default_dtype(previous)


def test_top_level_operators() -> None:
    ns = run_phyk("a = 2*3**2\nb = -2**2\nc = 2**3**2\nd = 2**-2\n")
    assert [ns[k] for k in "abcd"] == [18, -4, 512, 0.25]
    ns = run_phyk("x : Symbol\ny = -sp.oo\n")
    assert str(ns["y"]) == "-oo"


def test_call_subscript_is_one_expression() -> None:
    output = capture_output("def f(): R[2]:\n"
                            "    return [2.0, 3.0]\n"
                            "f()[0]\n")
    assert len(output.strip().splitlines()) == 1
    assert output.startswith("2.0")


def test_scalar_builtins_and_shadowing() -> None:
    ns = run_phyk("a = tanh(0.5)\nb = imag(1.0 + 2.0j)\n"
                  "c = atan2(1.0, 2.0)\n")
    assert ns["a"].item() == pytest.approx(math.tanh(0.5))
    assert ns["b"].item() == 2
    assert ns["c"].item() == pytest.approx(math.atan2(1, 2))
    ns = run_phyk("def tanh(x: R): R:\n    return x + 7.0\na = tanh(1.0)\n")
    assert ns["a"] == 8


def test_qualified_names_and_type_prefixes() -> None:
    ns = run_phyk("x : Symbol\nlisting : R = 2.0\nstringify = 3\n"
                  "y = sp.N(sp.Rational(1,8),16)\n"
                  "z = torch.where(torch.tensor(1).bool(), 1, 2)\n")
    assert ns["listing"] + ns["stringify"] == 5
    assert float(ns["y"]) == 0.125
    assert ns["z"].item() == 1
