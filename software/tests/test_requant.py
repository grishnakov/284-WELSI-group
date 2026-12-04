"""The SFU requantization reference (qvgg/requant.py) against exact rational arithmetic."""
import random
from fractions import Fraction

import torch

from qvgg.requant import cap_saturating, requant_code, requant_tensor, round_half_even_shift


def exact(acc, mult, bias, shift):
    v = Fraction(mult * acc + bias, 2 ** shift)
    fl = v.numerator // v.denominator
    r = v - fl
    q = fl + 1 if (r > Fraction(1, 2) or (r == Fraction(1, 2) and fl % 2)) else fl
    return min(max(q, 0), 15)


def test_round_half_even_ties():
    # 0.5 -> 0, 1.5 -> 2, 2.5 -> 2, 3.5 -> 4, -0.5 -> 0, -1.5 -> -2, -2.5 -> -2
    for halves, want in ((1, 0), (3, 2), (5, 2), (7, 4), (-1, 0), (-3, -2), (-5, -2)):
        assert round_half_even_shift(halves, 1) == want
        assert round_half_even_shift(halves << 7, 8) == want


def test_requant_code_matches_exact():
    rng = random.Random(0)
    for _ in range(20000):
        acc = rng.randint(-(1 << 23), (1 << 23) - 1)
        mult = rng.randint(-(1 << 15), (1 << 15) - 1)
        bias = rng.randint(-(1 << 31), (1 << 31) - 1)
        shift = rng.randint(0, 63)
        assert requant_code(acc, mult, bias, shift) == exact(acc, mult, bias, shift)
    for _ in range(20000):                     # near the code range, where rounding matters
        shift = rng.randint(1, 24)
        mult = rng.randint(1, 1 << 15)
        acc = rng.randint(-40, 40)
        bias = rng.randint(-(17 << shift), 17 << shift)
        assert requant_code(acc, mult, bias, shift) == exact(acc, mult, bias, shift)


def test_tensor_matches_scalar():
    rng = random.Random(1)
    c = 8
    mult = torch.tensor([rng.randint(-(1 << 15), (1 << 15) - 1) for _ in range(c)])
    bias = torch.tensor([rng.randint(-(1 << 28), 1 << 28) for _ in range(c)])
    shift = torch.tensor([rng.randint(0, 30) for _ in range(c)])
    acc = torch.randint(-(1 << 21), 1 << 21, (4, c, 3, 3))
    got = requant_tensor(acc, mult, bias, shift)
    for n in range(4):
        for ch in range(c):
            for i in range(3):
                for j in range(3):
                    assert int(got[n, ch, i, j]) == requant_code(int(acc[n, ch, i, j]), int(mult[ch]),
                                                                 int(bias[ch]), int(shift[ch]))


def test_cap_saturating_keeps_codes():
    m = torch.tensor([133.5, 40.0, 0.05, -90.0], dtype=torch.float64)
    b = torch.tensor([0.0, -24.8, 3.0, 2.0], dtype=torch.float64)
    mc = cap_saturating(m, b)
    assert mc[0] < m[0] and mc[3] > m[3] and mc[2] == m[2]
    for acc in range(-3000, 3001):
        a = torch.round((m * acc + b).clamp(0, 15))
        c = torch.round((mc * acc + b).clamp(0, 15))
        assert torch.equal(a, c), acc
