from numpy import array, isfinite, maximum, abs as nabs
from numpy.linalg import norm
from scipy.linalg import lu_factor, lu_solve

def nrluls(
        junction, jacobian, x0, args=(), tol=1e-9, 
        outer_iter=50, inner_iter=30,
        area_idx=(0,2,4), c_armijo=1e-4
):
    '''
    Damped Newton solver for the junction system F(x) = 0.

    x = [A1, u1, A2, u2, A3, u3]; areas (area_idx) are kept > 0.

    junction(x, *args) -> F (n,);  jacobian(x, *args) -> J (n, n).

    Rows are scaled by their largest |J| entry, so `tol` applies to the
    scaled residual, not the physical one.

    Returns x on convergence; raises RuntimeError if the Jacobian is
    singular, the line search fails, or max_iter is reached.
    '''

    # ? Initial guess: reject NaN/inf before doing any work
    x = array(x0, dtype=float)
    if not isfinite(x).all():
        raise ValueError(f'Non-finite initial guess: {x}')

    for itr in range(outer_iter):

        # ? Evaluate residual and Jacobian at the current iterate
        F = array(junction(x, *args), dtype=float)
        J = array(jacobian(x, *args), dtype=float)

        # Non-finite values usually mean an area hit zero or went negative
        if not (isfinite(F).all() and isfinite(J).all()):
            raise ValueError(f'Non-finite residual/Jacobian at iter {itr}, x={x}')

        # ? Row equilibration
        # Scale each equation by its largest Jacobian entry so that mass,
        # pressure and characteristic equations (different units) carry
        # comparable weight in the norm and the line search.
        # floor avoids 0 on empty rows.
        r = 1.0 / maximum(nabs(J).max(axis=1), 1e-300)
        Fs, Js = F * r, J * r[:, None]

        # ? Convergence test (scaled residual)
        Fnorm = norm(Fs)
        if Fnorm < tol:
            return x

        # ? Newton step: solve Js * delta = -Fs
        delta = lu_solve(lu_factor(Js), -Fs)
        if not isfinite(delta).all():   # singular Jacobian gives inf/nan
            raise RuntimeError(f'Singular Jacobian at iter {itr}, x={x}')

        # ? Backtracking line search
        # Halve the step until: 
        # * all areas stay positive, since  c = k*A**0.25 is undefined otherwise
        # * the residual decreases sufficiently (Armijo condition)
        alpha = 1.0
        for _ in range(inner_iter):

            x_new = x + alpha * delta
            if all(x_new[k] > 0 for k in area_idx):
                # same r as Fs
                Fn = array(junction(x_new, *args), dtype=float) * r
                if isfinite(Fn).all() and \
                        norm(Fn) <= (1 - c_armijo * alpha) * Fnorm:
                    break

            alpha *= 0.5
            
        else:
            raise RuntimeError(
                f'Line search failed at iter {itr}; |F|={Fnorm:.3e}, x={x}'
            )

        # ? Accept step
        x = x_new

    raise RuntimeError(
        f'No convergence in {outer_iter} iters; |F|={Fnorm:.3e}, x={x}'
    )