"""Unruh-DeWitt detector responses for a massless scalar field in 3+1 Minkowski space,
to second order in the coupling (lambda = 1). Units: hbar = c = 1.

Conventions. Detector monopole mu(tau) = sigma+ e^{i Omega tau} + h.c., gap Omega > 0.
Excitation probability for switching chi(tau):
    P = int dw/(2 pi) Gt(w) |chi_hat(Omega + w)|^2,   chi_hat(nu) = int chi(tau) e^{-i nu tau} dtau,
with Gt(w) = int dD W(D) e^{i w D} the Fourier transform of the pulled-back Wightman function.
    inertial:              Gt(w) = w theta(w) / (2 pi)
    uniform acceleration:  Gt(w) = (w / 2 pi) / (1 - exp(-2 pi w / a))
Long-time rate: P / T -> Gt(-Omega) = F(Omega).
For a general stationary trajectory with interval sigma2(D) (sigma2 ~ D^2 at small D):
    F(Omega) = F_inertial(Omega) - (1 / (2 pi^2)) * int_0^inf cos(Omega D) [1/sigma2(D) - 1/D^2] dD.
"""
import numpy as np
from scipy import integrate

TWO_PI = 2 * np.pi


def G_inertial(w):
    return np.where(w > 0, w / TWO_PI, 0.0)


def G_accel(w, a):
    w = np.asarray(w, float)
    out = np.empty_like(w)
    small = np.abs(w) < 1e-12
    x = w[~small]
    out[~small] = (x / TWO_PI) / (-np.expm1(-TWO_PI * x / a))
    out[small] = a / (4 * np.pi ** 2)      # limit w -> 0
    return out


def rate_accel_exact(Omega, a):
    return Omega / (TWO_PI * np.expm1(TWO_PI * Omega / a))


# ---------------------------------------------------------------- switching
def switching(T, s, dt):
    """Plateau of length T with smooth cos^2 ramps of length s each side."""
    tau = np.arange(-s, T + s + dt / 2, dt)
    chi = np.ones_like(tau)
    up = tau < 0
    dn = tau > T
    chi[up] = np.cos(0.5 * np.pi * (tau[up] / s)) ** 2
    chi[dn] = np.cos(0.5 * np.pi * ((tau[dn] - T) / s)) ** 2
    return tau, chi


def excitation_probability(Gfun, Omega, T, s, dt=0.02, wmax=60.0, nw=60001):
    tau, chi = switching(T, s, dt)
    w = np.linspace(-wmax, wmax, nw)
    nu = Omega + w
    # chi_hat(nu) by direct quadrature (trapezoid), vectorised in chunks
    out = np.empty(len(nu), complex)
    for i in range(0, len(nu), 2000):
        ph = np.exp(-1j * np.outer(nu[i:i + 2000], tau))
        out[i:i + 2000] = np.trapezoid(ph * chi[None, :], tau, axis=1)
    integrand = Gfun(w) * np.abs(out) ** 2 / TWO_PI
    return float(np.trapezoid(integrand, w))


# ---------------------------------------------------------------- stationary rates by the subtraction formula
from scipy.special import sici


def _tail_inv_sq(Omega, X):
    """int_X^inf cos(Omega x) / x^2 dx (exact)."""
    si, _ = sici(Omega * X)
    return np.cos(Omega * X) / X - Omega * (np.pi / 2 - si)


def rate_general(Omega, sigma2, c_tail, Dmax=200.0):
    """c_tail = lim_{D->inf} D^2 (1/sigma2 - 1/D^2); the remainder beyond Dmax is O(1/D^4) or exponentially small."""
    def f(D):
        D = max(D, 2e-3)          # integrand is smooth at D -> 0; avoid cancellation error
        s2 = sigma2(D)
        if not np.isfinite(s2):
            return -1.0 / D ** 2
        return 1.0 / s2 - 1.0 / D ** 2
    val, err = integrate.quad(f, 0.0, Dmax, weight="cos", wvar=Omega, limit=8000, epsabs=1e-14, epsrel=1e-10)
    val += c_tail * _tail_inv_sq(Omega, Dmax)
    return -val / (2 * np.pi ** 2), err / (2 * np.pi ** 2)


def sigma2_accel(a):
    return lambda D: (4.0 / a ** 2) * np.sinh(min(a * D / 2.0, 300.0)) ** 2


def sigma2_circular(R, v):
    g = 1.0 / np.sqrt(1 - v ** 2)
    wc = v / R
    return lambda D: (g * D) ** 2 - 4 * R ** 2 * np.sin(wc * g * D / 2.0) ** 2


def sigma2_inertial_moving(v):
    g = 1.0 / np.sqrt(1 - v ** 2)
    return lambda D: (g * D) ** 2 - (v * g * D) ** 2   # = D^2 exactly
