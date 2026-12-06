"""
(group7) Privacy budget of DP-BREM, Theorem 1 (Eq. 15-16) of the USENIX Security '25 paper:

    mu_i    = q * p_i * sqrt( T * (exp(1 / (2 sigma_i^2)) - 1) )
    sigma_i = sigma * max( R / (2C), p_i * |D_i| )
    delta   = Phi(-eps/mu + mu/2) - exp(eps) * Phi(-eps/mu - mu/2)

Defaults are the paper's MNIST setting (Appendix E): T=1000, q=1, p=0.05, |D_i|=600, R0=10, C0=1, delta=1e-6.
(R and C both decay to 0.3x of their initial value, so the ratio R/(2C) and sigma_i stay constant.)

Usage:
    python privacy_calc.py                       # the paper's MNIST table: sigma 0.15 / 0.06 / 0.029
    python privacy_calc.py --sigma 0.06          # eps for one sigma
    python privacy_calc.py --eps 3               # sigma that gives this eps
"""
import argparse

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def mu_gdp(sigma, T, q, p, D, R, C):
    sigma_i = sigma * max(R / (2 * C), p * D)
    return q * p * np.sqrt(T * np.expm1(1.0 / (2 * sigma_i ** 2)))


def delta_of(eps, mu):
    # exp(eps) * Phi(.) evaluated in log-space to avoid overflow for large eps
    return norm.cdf(-eps / mu + mu / 2) - np.exp(eps + norm.logcdf(-eps / mu - mu / 2))


def eps_of_sigma(sigma, T, q, p, D, R, C, delta):
    mu = mu_gdp(sigma, T, q, p, D, R, C)
    upper = mu ** 2 + 10 * mu + 10  # eps(mu-GDP) < mu^2/2 + mu*sqrt(2 log(1/delta)) for delta >= 1e-20
    return mu, brentq(lambda e: delta_of(e, mu) - delta, 0.0, upper)


def sigma_of_eps(eps, T, q, p, D, R, C, delta):
    return brentq(lambda s: eps_of_sigma(s, T, q, p, D, R, C, delta)[1] - eps, 0.01, 10.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigma", type=float, default=None)
    ap.add_argument("--eps", type=float, default=None)
    ap.add_argument("-T", type=int, default=1000)
    ap.add_argument("-q", type=float, default=1.0)
    ap.add_argument("-p", type=float, default=0.05)
    ap.add_argument("-D", type=int, default=600, help="local dataset size |D_i|")
    ap.add_argument("-R", type=float, default=10.0)
    ap.add_argument("-C", type=float, default=1.0)
    ap.add_argument("--delta", type=float, default=1e-6)
    a = ap.parse_args()
    cfg = (a.T, a.q, a.p, a.D, a.R, a.C)

    if a.eps is not None:
        s = sigma_of_eps(a.eps, *cfg, a.delta)
        print(f"eps={a.eps} -> sigma={s:.4f}")
    else:
        for s in ([a.sigma] if a.sigma is not None else [0.15, 0.06, 0.029]):
            mu, e = eps_of_sigma(s, *cfg, a.delta)
            print(f"sigma={s} -> mu={mu:.4f}, eps={e:.3f} (delta={a.delta})")
