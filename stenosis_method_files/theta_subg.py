def theta_subg(self, dx, A, u, An, un, psi_a, psi_u):
    """
    Theta / Crank-Nicolson time scheme with SUPG stabilisation.
    Includes the local Seeley-Young stenosis momentum loss.
    """
    c2 = self.beta0 / (2.0 * self.rho * self.A0)
    alpha = (self.gamma + 2.0) / (self.gamma + 1.0)

    def spatial_A(A_s, u_s):
        return grad(A_s * u_s)[0]

    def spatial_u(A_s, u_s):
        advection = alpha * u_s * grad(u_s)[0]
        pressure = (
            c2 / pow(A_s + DOLFIN_EPS, 0.5)
        ) * grad(A_s)[0]
        viscous = self.Kr * u_s / (A_s + DOLFIN_EPS)

        ref_area = (
            (self.beta0 / self.rho)
            * (
                1.0 / (2.0 * pow(self.A0, 1.5))
                - pow(A_s + DOLFIN_EPS, 0.5) / pow(self.A0, 2)
            )
            * self.dA0
        )

        material = (
            1.0 / (self.rho * self.A0)
            * (
                pow(A_s + DOLFIN_EPS, 0.5)
                - pow(self.A0, 0.5)
            )
            * self.dbeta0
        )

        # Steele / Seeley-Young loss. K is defined using upstream
        # velocity Q/S0, so use Q = A_s*u_s and the stored S0.
        if self.stenosis is not None:
            q_ref = (A_s * u_s) / self.stenosis['S0']
            stenosis = (
                self.stenosis_mask
                * self.Ksten / (2.0 * self.Lsten)
                * q_ref
                * pow(q_ref*q_ref + 1e-12, 0.5)
            )
        else:
            stenosis = 0.0

        return (
            advection + pressure + viscous
            + ref_area + material + stenosis
        )

    # Strong PDE residuals
    R_A = (
        (A - An) / self.dt
        + self.theta * spatial_A(A, u)
        + (1.0 - self.theta) * spatial_A(An, un)
    )
    R_u = (
        (u - un) / self.dt
        + self.theta * spatial_u(A, u)
        + (1.0 - self.theta) * spatial_u(An, un)
    )

    # Standard Galerkin weak form
    AF = self.dt * R_A * psi_a * dx
    uF = self.dt * R_u * psi_u * dx

    # SUPG stabilisation: freeze wave speed and tau at previous step
    c_sq = c2 * pow(An + DOLFIN_EPS, 0.5)
    u_mag = pow(pow(un, 2) + 1e-8, 0.5)
    lambda_max = (
        0.5 * (1.0 + alpha) * u_mag
        + pow(pow(0.5 * (alpha - 1.0) * un, 2) + c_sq, 0.5)
    )

    h = CellDiameter(self.mesh)
    tau = pow(
        pow(2.0 / self.dt, 2)
        + pow(2.0 * lambda_max / h, 2),
        -0.5
    )

    A_th = self.theta * A + (1.0 - self.theta) * An
    u_th = self.theta * u + (1.0 - self.theta) * un

    J_T_psi_A = (
        u_th * grad(psi_a)[0]
        + (c2 / pow(A_th + DOLFIN_EPS, 0.5)) * grad(psi_u)[0]
    )
    J_T_psi_u = (
        A_th * grad(psi_a)[0]
        + alpha * u_th * grad(psi_u)[0]
    )

    supg = self.dt * tau * (
        J_T_psi_A * R_A + J_T_psi_u * R_u
    ) * dx

    return AF + uF + self.subg_coef * supg
