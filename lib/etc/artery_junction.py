from numpy import sqrt, array, linalg, abs, zeros, all, isfinite, maximum, inf
from scipy.linalg import lu_factor, lu_solve


# # ############################################################################
# # JUNCTION
# # ############################################################################


def junction(a1, a2, a3, ids=None, _cache={}):
    """
    Junction solver for a splitting arterial junction:
    Parent artery (a1) → Daughter arteries (a2, a3).
    Solves for the areas and velocities (A*, U*) at the junction.
    """

    # * EQUATIONS
    def P_e(A, A0, b, P_ext=0.0):
        """Tube law (pressure–area relationship)."""
        return P_ext + (b / A0) * (sqrt(A) - sqrt(A0))

    def wave_speed(A, A0, b, rho):
        """Wave speed at area A."""
        return sqrt(b / (2.0 * rho * A0)) * A**0.25

    def wave_speed_ref(A0, b, rho):
        """Wave speed at reference configuration."""
        return sqrt(b / (2.0 * rho * A0)) * A0**0.25

    def W_f(A, U, A0, U0, b, rho):
        """Forward Riemann invariant."""
        c  = wave_speed(A, A0, b, rho)
        c0 = wave_speed_ref(A0, b, rho)
        return (U - U0) + 4.0 * (c - c0)

    def W_b(A, U, A0, U0, b, rho):
        """Backward Riemann invariant."""
        c  = wave_speed(A, A0, b, rho)
        c0 = wave_speed_ref(A0, b, rho)
        return (U - U0) - 4.0 * (c - c0)


    # * ANALYTICAL JACOBIAN
    def jacobian(
        vars,
        An_a, Un_a, An_b, Un_b, An_c, Un_c,
        A0a, U0a, A0b, U0b, A0c, U0c,
        ba, bb, bc,
        rhoa, rhob, rhoc
    ):
        
        As_a, Us_a, As_b, Us_b, As_c, Us_c = vars

        # Pressure derivatives
        dPe_a = ba / (2*A0a*sqrt(As_a))
        dPe_b = bb / (2*A0b*sqrt(As_b))
        dPe_c = bc / (2*A0c*sqrt(As_c))

        # Wave speeds
        c_a = sqrt(ba / (2*rhoa*A0a)) * As_a**0.25
        c_b = sqrt(bb / (2*rhob*A0b)) * As_b**0.25
        c_c = sqrt(bc / (2*rhoc*A0c)) * As_c**0.25

        dc_a = c_a / (4*As_a)
        dc_b = c_b / (4*As_b)
        dc_c = c_c / (4*As_c)

        J = zeros((6,6))

        # Mass
        J[0,0] = Us_a
        J[0,1] = As_a
        J[0,2] = -Us_b
        J[0,3] = -As_b
        J[0,4] = -Us_c
        J[0,5] = -As_c

        # Bernoulli f2
        J[1,0] = dPe_a
        J[1,1] = rhoa*Us_a
        J[1,2] = -dPe_b
        J[1,3] = -rhob*Us_b

        # Bernoulli f3
        J[2,0] = dPe_a
        J[2,1] = rhoa*Us_a
        J[2,4] = -dPe_c
        J[2,5] = -rhoc*Us_c

        # Characteristic f4 (parent Wf)
        # J[3,0] = dc_a / (dc_a / (c_a/As_a))
        J[3,0] = 4*dc_a
        J[3,1] = 1

        # Characteristic f5 (daughter b Wb)
        J[4,2] = -4*dc_b
        J[4,3] = 1

        # Characteristic f6 (daughter c Wb)
        J[5,4] = -4*dc_c
        J[5,5] = 1

        return J

    # * RESIDUAL FUNCTION
    def residual(
        vars, 
        An_a, Un_a, An_b, Un_b, An_c, Un_c, 
        A0a, U0a, A0b, U0b, A0c, U0c, 
        ba, bb, bc, 
        rhoa, rhob, rhoc
    ):
        As_a, Us_a, As_b, Us_b, As_c, Us_c = vars

        # Mass conservation
        f1 = As_a * Us_a - As_b * Us_b - As_c * Us_c

        # Bernoulli energy between parent and each daughter
        f2 = (P_e(As_a, A0a, ba) + 0.5 * rhoa * Us_a**2) - \
                (P_e(As_b, A0b, bb) + 0.5 * rhob * Us_b**2)
        f3 = (P_e(As_a, A0a, ba) + 0.5 * rhoa * Us_a**2) - \
                (P_e(As_c, A0c, bc) + 0.5 * rhoc * Us_c**2)

        # Characteristic matching
        f4 = W_f(As_a, Us_a, A0a, U0a, ba, rhoa) - W_f(An_a, Un_a, A0a, U0a, ba, rhoa)
        f5 = W_b(As_b, Us_b, A0b, U0b, bb, rhob) - W_b(An_b, Un_b, A0b, U0b, bb, rhob)
        f6 = W_b(As_c, Us_c, A0c, U0c, bc, rhoc) - W_b(An_c, Un_c, A0c, U0c, bc, rhoc)

        return [f1, f2, f3, f4, f5, f6]
    
    
    # * REFERENCE AND PREVIOUS STEP STATES
    (s1, p1), (s2, p2), (s3, p3) = a1, a2, a3

    A0a, U0a, betaa, rhoa = p1['A0'], p1['u0'], p1['beta'], p1['rho']
    An_a, Un_a            = s1['An'], s1['Un']

    A0b, U0b, betab, rhob = p2['A0'], p2['u0'], p2['beta'], p2['rho']
    An_b, Un_b            = s2['An'], s2['Un']

    A0c, U0c, betac, rhoc = p3['A0'], p3['u0'], p3['beta'], p3['rho']
    An_c, Un_c            = s3['An'], s3['Un']

    # ! the cache key stores the solutions of the pevious solve
    # ! use this as the first initial guess.
    # ! if it fails, fall back on using the currect step as the IC

    # build cache key from artery reference areas (unique per junction)
    cache_key = ids if ids is not None else (a1['A0'], a2['A0'], a3['A0'])
    x0_cold = [An_a, Un_a, An_b, Un_b, An_c, Un_c]
    x0 = _cache.get(cache_key, x0_cold)

    # * SOLVE
    args = (
        An_a, Un_a, An_b, Un_b, An_c, Un_c,
        A0a, U0a, A0b, U0b, A0c, U0c,
        betaa, betab, betac,
        rhoa, rhob, rhoc,
    )
    assert all(isfinite(args)), "NaN/inf in junction inputs"

    # ? try first with cached values
    # try:
    #     solution = nrluls( junction, jacobian, x0, args=args )
    # except ValueError:
    #     if x0 is x0_cold:
    #         raise
        
    solution = nrluls( residual, jacobian, x0_cold, args=args )


    As_a, Us_a, As_b, Us_b, As_c, Us_c = solution
    _cache[cache_key] = list(solution)

    return ( [As_a, Us_a], [As_b, Us_b], [As_c, Us_c] )



# # ############################################################################
# # NEWTON-RAPHSON ITERATIVE LU SOLVER WITH LINE-SEARCH
# # ############################################################################


def nrluls(junction, jacobian, x0, args=(), tol=1e-9, max_iter=50):

    x = array(x0, dtype=float)

    if not all(isfinite(x)):
        raise ValueError(f'Non-finite initial guess: {x}')
    
    area_idx = [0, 2, 4]

    for itr in range(max_iter):

        F = array(junction(x, *args), dtype=float)
        J = array(jacobian(x, *args), dtype=float)

        if not (all(isfinite(F)) and all(isfinite(J))):
            raise ValueError(
                f'Non-finite residual/Jacobian at iter {itr}, x={x}'
            )

        # row-equilibrate so no single equation dominates the merit function
        r = 1.0 / maximum(abs(J).max(axis=1), 1e-300)
        Fs, Js = F * r, J * r[:, None]

        Fnorm = linalg.norm(Fs, inf)
        if Fnorm < tol:
            return x

        delta = lu_solve(lu_factor(Js), -Fs)

        # backtracking line search (Armijo)
        alpha = 1.0
        for _ in range(30):
            
            x_new = x + alpha * delta
            
            if all(x_new[k] > 0 for k in area_idx):
                Fn = array(junction(x_new, *args), dtype=float) * r
                
                if all(isfinite(Fn)) and \
                   linalg.norm(Fn) <= (1 - 1e-4 * alpha) * linalg.norm(Fs):
                    
                    break

                
            alpha *= 0.5

        else:
            raise ValueError(
                f'Line search failed at iter {itr}; |F|={Fnorm:.3e}, x={x}'
            )

        
        x = x_new

    raise ValueError(
        f'No convergence in {max_iter} iters; |F|={Fnorm:.3e}, x={x}'
    )