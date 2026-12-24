"""CPU check of the finite-gate value law (MaskGIT implementation).

The law of a committed value given that its position is committed, under ranking by
candidate log-probability plus Gumbel noise at temperature tau with a fixed threshold, is
q(x) * (1 - exp(-exp((log h(x) - eta) / tau))) normalised over x, with eta chosen so that the
expected number of committed positions is k. We check the expected count and compare the
law with a Monte Carlo simulation of the fixed-threshold gate.
"""
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("maskgit_mod", ROOT / "maskcommit" / "models" / "maskgit.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["maskgit_mod"] = mod
spec.loader.exec_module(mod)


def test_expected_count_and_law():
    torch.manual_seed(0)
    B, M, V, k, tau = 1, 6, 5, 2, 0.7
    q = torch.softmax(torch.randn(B, M, V, dtype=torch.float64), -1)
    logh = torch.log(q) / tau
    law, eta = mod.finite_gate(q, logh, k)
    gate = -torch.expm1(-torch.exp(logh - eta[:, None, None]))
    assert abs(float((q * gate).sum()) - k) < 1e-6
    # Monte Carlo: draw x ~ q at every position, commit position i iff log h(x_i)/tau + Gumbel > eta.
    n = 400000
    x = torch.distributions.Categorical(probs=q[0]).sample((n,))                 # (n, M)
    g = -torch.log(-torch.log(torch.rand(n, M, dtype=torch.float64)))
    s = torch.gather(logh[0].expand(n, M, V), 2, x[:, :, None]).squeeze(-1) + g
    committed = s > eta[0]
    for i in range(M):
        xi = x[committed[:, i], i]
        emp = torch.bincount(xi, minlength=V).double() / max(len(xi), 1)
        assert float((emp - law[0, i]).abs().max()) < 0.01
