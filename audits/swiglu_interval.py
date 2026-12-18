"""Rational enclosures for the scalar recurrence in Appendix D, no NumPy.
This does not certify the full dense floating-point forward pass.
"""
from fractions import Fraction as F

GRID = 10**55


def down(x):
    return F(x * GRID // 1, GRID)


def up(x):
    return -down(-x)


def exp_bounds(x):
    """For 0 <= x <= 1, bound the positive tail by a geometric series."""
    assert 0 <= x <= 1
    term = total = F(1)
    for k in range(1, 41):
        term *= x/k
        total += term
    tail = (term*x/41)/(1-x/42)
    return down(total), up(total+tail)


def step(N, x, upper):
    # Both t/(N+t) and z^2 exp(z/5)/(1+exp(z/5)) increase for t,z >= 0.
    rounded = up if upper else down
    t = exp_bounds(x/40)[upper]-1
    z = rounded(t/(8*(N+t)))
    e = exp_bounds(z/5)[upper]
    return rounded(z + z*z*e/(125*(1+e)))


def amplitude(N, upper):
    return step(N, step(N, F(1), upper), upper)


if __name__ == "__main__":
    for N in [6, 7, 9, 17, 65, 1024, 10**6, 10**12]:
        lo, hi = amplitude(N, False), amplitude(N, True)
        assert 0 < F(1,104968*N*N) <= F(1,102400*N*N+2560*N+8) <= lo <= hi
        if N == 6:
            assert F("2.73534324786413e-7") < lo <= hi < F("2.73534324786415e-7")
        print(f"N={N}  gap in [{int(lo*GRID)}, {int(hi*GRID)}] / 10^55")
    lo, hi = exp_bounds(F(1,40))
    assert F("9.888718954854e-6") < (lo-1)/2560 <= (hi-1)/2560 < F("9.888718954856e-6")
    print("Limit coefficient in (9.888718954854e-6, 9.888718954856e-6)")
