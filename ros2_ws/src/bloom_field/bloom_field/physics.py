# -*- coding: utf-8 -*-
"""physics.py — mass-conservative advection-diffusion + wind-driven circulation.

Ported from the VLMship project (lake_sim/physics.py, lake_sim/hydro.py,
(C:\mutianwei\VLMship), keeping the numerics identical:

- step_masked: finite-volume advection (first-order upwind) + diffusion
  (five-point Fick) with no-flow (Neumann) boundaries realized by zeroing
  every water-land face flux. Total mass is conserved to machine precision;
  bloom hitting the shore accumulates instead of vanishing or wrapping.
- cfl_dt: explicit-scheme stability limit (diffusion & advection).
- circulation: divergence-free basin gyre from a stream-function Poisson
  solve (psi = 0 at the shore => flow never crosses land), scaled by wind
  speed. All scalar fields are advected by this one flow field, so the bloom
  drift and (later) the current disturbance on the boat stay consistent.
"""

import numpy as np

try:
    from scipy.sparse import lil_matrix, csr_matrix
    from scipy.sparse.linalg import spsolve
    HAVE_SCIPY = True
except Exception:                                    # pragma: no cover
    HAVE_SCIPY = False


def cfl_dt(D: float, umax: float, vmax: float, dx: float,
           safety: float = 0.4) -> float:
    """Safe explicit time step from the CFL conditions."""
    if D <= 0.0 and abs(umax) + abs(vmax) == 0.0:
        raise ValueError('D=0 and zero flow: no dynamics, CFL undefined')
    dt_diff = dx * dx / (4.0 * D + 1e-30)
    dt_adv = dx / (abs(umax) + abs(vmax) + 1e-30)
    return safety * min(dt_diff, dt_adv)


def step_masked(c: np.ndarray, u: np.ndarray, v: np.ndarray,
                mask: np.ndarray, D: float, dt: float, dx: float,
                source: np.ndarray | None = None) -> np.ndarray:
    """One finite-volume step of  dc/dt = -div(v c) + D lap(c) + s."""
    m = (np.asarray(mask) > 0).astype(np.float64)

    # faces between two water cells (water-land faces carry zero flux)
    wface_x = m[:, :-1] * m[:, 1:]
    wface_y = m[:-1, :] * m[1:, :]

    # diffusion fluxes (Fick)
    Fd_x = D * (c[:, 1:] - c[:, :-1]) / dx * wface_x
    Fd_y = D * (c[1:, :] - c[:-1, :]) / dx * wface_y

    # advection fluxes (first-order upwind, velocities on faces)
    uf = 0.5 * (u[:, :-1] + u[:, 1:])
    vf = 0.5 * (v[:-1, :] + v[1:, :])
    Fa_x = uf * np.where(uf > 0.0, c[:, :-1], c[:, 1:]) * wface_x
    Fa_y = vf * np.where(vf > 0.0, c[:-1, :], c[1:, :]) * wface_y

    dc = np.zeros_like(c)
    dc[:, :-1] += Fd_x * (dt / dx)
    dc[:, 1:] -= Fd_x * (dt / dx)
    dc[:-1, :] += Fd_y * (dt / dx)
    dc[1:, :] -= Fd_y * (dt / dx)
    dc[:, :-1] -= Fa_x * (dt / dx)
    dc[:, 1:] += Fa_x * (dt / dx)
    dc[:-1, :] -= Fa_y * (dt / dx)
    dc[1:, :] += Fa_y * (dt / dx)

    if source is not None:
        dc += source * m * dt

    return c + dc


def total_mass(c: np.ndarray, dx: float) -> float:
    return float(c.sum()) * dx * dx


def _solve_torsion(mask: np.ndarray, dx: float) -> np.ndarray:
    """Solve lap(phi) = -1 with phi=0 on land (torsion function shape)."""
    H, W = mask.shape
    water = mask > 0
    wr, wc = np.where(water)
    N = len(wr)
    if N == 0:
        return np.zeros((H, W))
    if HAVE_SCIPY:
        idx = -np.ones((H, W), dtype=int)
        idx[wr, wc] = np.arange(N)
        A = lil_matrix((N, N))
        b = np.full(N, -dx * dx, dtype=float)
        for k in range(N):
            r, c = wr[k], wc[k]
            A[k, k] = -4.0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W and water[rr, cc]:
                    A[k, idx[rr, cc]] += 1.0
        phi_w = spsolve(csr_matrix(A), b)
        phi = np.zeros((H, W))
        phi[water] = phi_w
        return phi
    # Jacobi fallback
    phi = np.zeros((H, W))
    for _ in range(4000):
        nb = np.zeros((H, W))
        nb[1:, :] += phi[:-1, :]
        nb[:-1, :] += phi[1:, :]
        nb[:, 1:] += phi[:, :-1]
        nb[:, :-1] += phi[:, 1:]
        new = (nb + dx * dx) / 4.0
        new[~water] = 0.0
        if np.abs(new - phi)[water].max() < 1e-6:
            phi = new
            break
        phi = new
    return phi


def circulation(mask: np.ndarray, dx: float, wind: 'tuple[float, float]',
                gain: float = 4.0) -> 'tuple[np.ndarray, np.ndarray]':
    """Divergence-free, shore-hugging basin circulation (u, v) in m/s."""
    phi = _solve_torsion(mask, dx)
    wspeed = float(np.hypot(wind[0], wind[1]))
    psi = gain * wspeed * phi
    gy, gx = np.gradient(psi, dx)
    u = gy
    v = -gx
    u[~(mask > 0)] = 0.0
    v[~(mask > 0)] = 0.0
    return u, v
