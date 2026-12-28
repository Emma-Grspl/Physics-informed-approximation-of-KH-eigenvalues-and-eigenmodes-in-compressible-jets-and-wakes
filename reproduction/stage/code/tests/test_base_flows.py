from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "code" / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


from base_flows.profiles import (
    BickleyJet,
    BickleyWake,
    TanhShearLayer,
)


def test_tanh_values():
    flow = TanhShearLayer()

    assert np.isclose(flow.U(0.0), 0.0)
    assert np.isclose(flow.dU(0.0), 1.0)

    assert flow.U_minus == -1.0
    assert flow.U_plus == 1.0


def test_jet_values():
    flow = BickleyJet()

    assert np.isclose(flow.U(0.0), 1.0)
    assert np.isclose(flow.dU(0.0), 0.0)

    assert flow.U_minus == 0.0
    assert flow.U_plus == 0.0


def test_wake_values():
    flow = BickleyWake()

    assert np.isclose(flow.U(0.0), 0.0)
    assert np.isclose(flow.dU(0.0), 0.0)

    assert flow.U_minus == 1.0
    assert flow.U_plus == 1.0


def test_jet_wake_exact_relation():
    jet = BickleyJet()
    wake = BickleyWake()

    y = np.linspace(-20.0, 20.0, 1001)

    assert np.allclose(
        wake.U(y),
        1.0 - jet.U(y),
        rtol=0.0,
        atol=1.0e-15,
    )

    assert np.allclose(
        wake.dU(y),
        -jet.dU(y),
        rtol=0.0,
        atol=1.0e-15,
    )


def test_far_field_numerically():
    shear = TanhShearLayer()
    jet = BickleyJet()
    wake = BickleyWake()

    L = 30.0

    assert np.isclose(shear.U(-L), shear.U_minus, atol=1.0e-12)
    assert np.isclose(shear.U(+L), shear.U_plus, atol=1.0e-12)

    assert np.isclose(jet.U(-L), jet.U_minus, atol=1.0e-12)
    assert np.isclose(jet.U(+L), jet.U_plus, atol=1.0e-12)

    assert np.isclose(wake.U(-L), wake.U_minus, atol=1.0e-12)
    assert np.isclose(wake.U(+L), wake.U_plus, atol=1.0e-12)
