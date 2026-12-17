def netwon_inflow(artery, Qin, tol=1e-12, max_iter=1000):
    """
    Approach to employ a flow condition based on Alastruey, et al. (2012).

    Compute the unique state (As, Us) where Qin=As*Us and Wb(As,Us)=Wb(Ar,Ur).
    """

    # # CURRENT CONDITIONS
    Ar, Ur = artery.Un(0,)
    As = Ar                         # initial guess for area

    # ? constants
    # c0 = artery.c0(0,)
    # u0 = artery.u0
    beta = artery.beta0(0,)
    A0   = artery.A0(0,)
    k  = pow(beta / 2 / artery.rho / A0, 0.5)
    W2 = Ur - 4 * pow(Ar, 0.25) * k

    # # SAFE-GUARDED NEWTON STEPPING
    for _ in range(max_iter):
        cAs  = pow(As, 0.25) * k
        # dcdA = 0.25 * pow(As, -0.75) * k
        Us   = W2 + 4.0 * cAs

        R = Qin - As * Us
        if abs(R) < tol:
            return As, Us, Ur

        # Note: R(As) = Qin - As*Us, 
        # so -dR/dAs = Us + As*(dUs/dAs) = Us + 4*As*dcdA = Us + cAs
        neg_dRdA = Us + cAs  
        # Simplifies algebraically since 4 * As * (0.25 * As^-0.75 * k) = cAs!
        if neg_dRdA <= 0.0:
            raise RuntimeError("Sonic/supercritical state encountered at inlet (Us + c <= 0).")

        dA = R / neg_dRdA

        # Prevent negative or >50% area drop in a single Newton step
        if As + dA <= 0.5 * As:
            As *= 0.5
        else:
            As += dA


    raise RuntimeError(f'Proximal Conditions: Newton loop did not converge.')