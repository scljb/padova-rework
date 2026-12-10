import math

def inflow_rate(artery, Qin, tol=1e-12, max_iter=50):
    """
    Impose inlet flow Qin using the backward Riemann invariant from the interior.

    Solves  Qin = A*u  and  Wb(A, u) = Wb(AR, uR),  where
        Wb(A, u) = (u - u0) - 4*(c(A) - c0),   c(A) = k * A**0.25.

    Valid on the subcritical branch (u + c > 0). Q(A) is increasing and
    convex there, so undamped Newton converges monotonically after the
    first step and no line search is needed.
    `tol` is relative to |Qin|. Returns (As, us, uR).
    """

    # ? Interior state and wave speed c(A) = k * A**0.25
    AR, uR = artery.Un(0)
    k = math.sqrt(artery.beta / (2 * artery.rho * artery.A0i))
    c0 = k * artery.A0i**0.25
    u0 = artery.u0

    # ? Backward invariant, fixed by the interior
    Wb = (uR - u0) - 4 * (k * AR**0.25 - c0)

    # ? Q(A) = Wp*A + 4k*A**1.25, with Wp the constant part of u*
    Wp = u0 + Wb - 4 * c0

    As = AR                     # initial guess
    scale = max(abs(Qin), 1e-30)

    for _ in range(max_iter):
        cs = k * As**0.25
        us = u0 + Wb + 4 * (cs - c0)  # u* from the invariant
        R = Qin - As * us

        if abs(R) < tol * scale:
            return As, us, uR

        dQdA = Wp + 5 * cs  # = u* + c*, must be > 0
        if dQdA <= 0:
            raise RuntimeError(
                f"Non-subcritical state at inlet (u+c={dQdA:.3e}); "
                f"Qin={Qin}, As={As}"
            )

        As += R / dQdA  # full Newton step

        # ? No root on the subcritical branch: step left the valid region
        if As <= 0:
            raise RuntimeError(
                f"Newton step gave non-positive area: Qin={Qin}, AR={AR}, uR={uR}"
            )

    raise RuntimeError(
        f"Inlet Newton did not converge: Qin={Qin}, AR={AR}, uR={uR}, R={R:.3e}"
    )