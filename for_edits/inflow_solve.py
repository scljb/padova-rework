import math

def inflow_rate(artery, Qin, tol=1e-12, max_iter=50, u0=0.0):
    """
    Impose inlet flow Qin using the backward Riemann invariant from the interior.

    Solves  Qin = A*u  and  Wb(A, u) = Wb(AR, uR),  where
        Wb(A, u) = (u - u0) - 4*(c(A) - c0),   c(A) = k * A**0.25.

    Valid on the subcritical branch (u + c > 0, Qin > 0).
    Returns (As, us, uR).
    """

    # # Current solution
    AR, uR = artery.Un(0)

    # ? wave speed
    k  = math.sqrt(artery.beta / (2 * artery.rho * artery.A0i))
    c0 = k * artery.A0i**0.25 # wave speed at reference area
    u0 = artery.u0

    # ? backward invariant carried from the interior node
    cR = k * AR**0.25
    Wb = (uR - u0) - 4 * (cR - c0)

    def velocity(A, c):
        # u* = u0 + Wb + 4 (c* - c0)
        return u0 + Wb + 4 * (c - c0)

    As = AR     # initial guess
    scale = max(abs(Qin), 1e-30)

    for _ in range(max_iter):
        cs = k * As**0.25
        us = velocity(As, cs)
        R  = Qin - As * us      # R(A*) = Qin - A* u*(A*)

        if abs(R) < tol * scale:
            return As, us, uR

        dQdA = u0 + Wb - 4 * c0 + 5 * cs    # = u* + c*
        if dQdA <= 0:
            raise RuntimeError(
                f"Non-subcritical state at inlet (u+c={dQdA:.3e}); "
                f"Qin={Qin}, As={As}"
            )

        # # Newton: A -= R/(dR/dA) = A + R/dQdA
        step = R / dQdA

        # Backtrack: keep area positive and |R| decreasing
        lam = 1.0
        while True:
            A_new = As + lam * step
            if A_new > 0:
                c_new = k * A_new**0.25
                R_new = Qin - A_new * velocity(A_new, c_new)
                if abs(R_new) < abs(R) or lam < 1e-4:
                    break
            lam *= 0.5

        As = A_new

    raise RuntimeError(
        f"Inlet Newton did not converge: Qin={Qin}, AR={AR}, uR={uR}, R={R:.3e}"
    )