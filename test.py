import numpy as np
from math import sqrt

import lib.etc.artery_utillities as jmod        # <-- module that defines `splitting` and imports nrluls
splitting = jmod.splitting

RHO = 1060.0

def make_artery(A0, beta, An=None, Un=0.0, u0=0.0, rho=RHO):
    """(state, properties) tuple in the format splitting() expects."""
    return ({'An': A0 if An is None else An, 'Un': Un},
            {'A0': A0, 'u0': u0, 'beta': beta, 'rho': rho})

def c_of(A, A0, beta, rho=RHO):
    return sqrt(beta / (2 * rho * A0)) * A**0.25

# --- spy: capture junction/jacobian/args from the nested definitions ---
captured = {}
_real_nrluls = jmod.nrluls
def _spy(junction, jacobian, x0, args=(), **kw):
    captured.update(junction=junction, jacobian=jacobian, x0=list(x0), args=args)
    return _real_nrluls(junction, jacobian, x0, args=args, **kw)
jmod.nrluls = _spy

def solve(a1, a2, a3):
    """Fresh solve (cache cleared) -> (As_a, Us_a, As_b, Us_b, As_c, Us_c)."""
    splitting.__defaults__[-1].clear()      # clear the module-level _cache
    out = splitting(a1, a2, a3, ids=('p', 'd1', 'd2'))   # ids must be given: see note below
    return np.array([v for pair in out for v in pair])

#%%
def test_quiescent():
    a1 = make_artery(3e-4, 4e5)
    a2 = make_artery(2e-4, 5e5)
    a3 = make_artery(2e-4, 5e5)
    x = solve(a1, a2, a3)
    expected = np.array([3e-4, 0, 2e-4, 0, 2e-4, 0])
    print("quiescent max err:", np.abs(x - expected).max())
    assert np.allclose(x, expected, rtol=1e-8, atol=1e-10)

#%% 
def test_jacobian(seed=0):
    rng = np.random.default_rng(seed)
    jf, jac, args = captured['junction'], captured['jacobian'], captured['args']
    x0 = np.array(captured['x0'], float)
    A0s = np.array(args[6:12:2])                       # A0a, A0b, A0c
    x = x0.copy()
    x[0::2] *= 1 + 0.05 * rng.standard_normal(3)       # perturb areas by ~5%
    x[1::2] += 0.3 * rng.standard_normal(3)            # perturb velocities by ~0.3 m/s

    J = np.array(jac(x, *args))
    Jfd = np.zeros_like(J)
    scale = np.array([A0s[0], 1, A0s[1], 1, A0s[2], 1])
    for j in range(6):
        h = 1e-6 * scale[j]
        xp, xm = x.copy(), x.copy()
        xp[j] += h; xm[j] -= h
        Jfd[:, j] = (np.array(jf(xp, *args)) - np.array(jf(xm, *args))) / (2 * h)

    np.set_printoptions(precision=3, linewidth=140)
    err = np.abs(J - Jfd) / (np.abs(Jfd).max(axis=1, keepdims=True) + 1e-300)
    print("max row-relative Jacobian error:\n", err.max(axis=1))
    print("worst entry (row, col):", np.unravel_index(err.argmax(), err.shape))
    assert err.max() < 1e-5

#%%
def test_symmetry():
    rng = np.random.default_rng(1)
    for _ in range(20):
        a1 = make_artery(3e-4, 4e5, An=3e-4*(1+0.02*rng.standard_normal()), Un=0.5*rng.standard_normal())
        An_d = 2e-4*(1+0.02*rng.standard_normal()); Un_d = 0.5*rng.standard_normal()
        a2 = make_artery(2e-4, 5e5, An=An_d, Un=Un_d)
        a3 = make_artery(2e-4, 5e5, An=An_d, Un=Un_d)
        x = solve(a1, a2, a3)
        assert abs(x[2]-x[4]) < 1e-14 and abs(x[3]-x[5]) < 1e-12, x
    print("symmetry OK")

#%%
def reflection_test(A0a, ba, A0b, bb, A0c, bc, eps=1e-3):
    ca0 = c_of(A0a, A0a, ba)
    # forward-only pulse in the parent: Wb = 0  ->  U = 4 (c - c0)
    An = A0a * (1 + eps)
    Un = 4 * (c_of(An, A0a, ba) - ca0)
    a1 = make_artery(A0a, ba, An=An, Un=Un)
    a2 = make_artery(A0b, bb)
    a3 = make_artery(A0c, bc)
    x = solve(a1, a2, a3)
    As, Us = x[0], x[1]
    cs = c_of(As, A0a, ba)
    Wf = Us + 4 * (cs - ca0)
    Wb = Us - 4 * (cs - ca0)
    R_num = -Wb / Wf

    Y = lambda A0, b: A0 / (RHO * c_of(A0, A0, b))
    Ya, Yb, Yc = Y(A0a, ba), Y(A0b, bb), Y(A0c, bc)
    R_th = (Ya - Yb - Yc) / (Ya + Yb + Yc)
    print(f"R numeric = {R_num:+.5f}   R theory = {R_th:+.5f}   diff = {R_num-R_th:+.2e}")
    return R_num, R_th

def test_reflection():
    reflection_test(3e-4, 4e5, 2e-4, 5e5, 2e-4, 5e5)      # unmatched
    reflection_test(3e-4, 4e5, 1.5e-4, 4e5, 1.5e-4, 4e5)  # approx. matched for equal beta (tune A0 to get R~0)
    reflection_test(3e-4, 4e5, 3e-4, 4e5, 3e-4, 4e5)      # R should be strongly negative (-1/3)

#%%
def check_solution(x, tol=1e-9):
    jf, args = captured['junction'], captured['args']
    F = np.array(jf(x, *args))
    A0s = args[6:12:2]; betas = args[12:15]; rhos = args[15:18]
    print("raw residual F:", F)
    for i, (A0, b, rho) in enumerate(zip(A0s, betas, rhos)):
        A, u = x[2*i], x[2*i+1]
        c = c_of(A, A0, b, rho)
        print(f"vessel {i}: A/A0={A/A0:.4f}  u={u:+.4f}  c={c:.3f}  |u|/c={abs(u)/c:.3f}")
        assert A > 0 and abs(u) < c, f"vessel {i} not subcritical"

#%%
if __name__ == "__main__":
    test_quiescent()
    test_jacobian()
    test_symmetry()
    test_reflection()
    check_solution(solve(make_artery(3e-4, 4e5, An=3.02e-4, Un=0.3),
                         make_artery(2e-4, 5e5), make_artery(2e-4, 5e5)))