
from scipy.optimize import brentq

def newton_inflow_2(artery, Qin, tol=1e-12, max_iter=1000):

    Ar, Ur = artery.Un(0,)

    k = (artery.beta / (2 * artery.rho * artery.A0i))**0.5
    W2 = Ur - 4.0 * Ar**0.25 * k

    def residual(A):
        c = k * A**0.25
        U = W2 + 4.0 * c
        return Qin - A * U

    # Sonic critical area
    if W2 < 0.0:
        Acrit = (-W2 / (5.0 * k))**4
    else:
        Acrit = 0.0

    # Subcritical branch requires A > Acrit
    Alo = max(Acrit * (1.0 + 1e-10), 1e-14)

    # Find an upper bracket
    Ahi = max(Ar, 2.0 * Alo, artery.A0i)

    for _ in range(max_iter):
        if residual(Ahi) < 0.0:
            break
        Ahi *= 2.0
    else:
        raise RuntimeError("Could not find upper bracket.")

    if residual(Alo) * residual(Ahi) > 0.0:
        raise RuntimeError(
            "No subcritical root exists for this prescribed flow."
        )

    As = brentq(
        residual,
        Alo,
        Ahi,
        xtol=tol,
        maxiter=max_iter
    )

    Us = W2 + 4.0 * k * As**0.25

    # print(f"Qin       = {Qin:.6e} m3/s")
    # print(f"As        = {As:.6e} m2")
    # print(f"Us        = {Us:.6f} m/s")
    # print(f"cAs       = {k * As**0.25:.6f} m/s")
    # print(f"Us + cAs  = {Us + k * As**0.25:.6f} m/s")
    # print(f"As / Ar   = {As / Ar:.6f}")

    # print("Ar / A0:", Ar / artery.A0i)
    # print("Ur:", Ur)
    # print("W2:", W2)
    # print("Qin / (Ar*Ur):", Qin / (Ar*Ur))


    return As, Us, Ur
