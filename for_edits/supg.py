def theta_subg(self, dx, A, u, An, un, psi_a, psi_u):
    """
    Variational form using a Theta / Crank-Nicholson time scheme with SUPG stabilization.
    """
    # # Helper expressions for spatial operators at a given state (A_s, u_s)
    c2 = self.beta0 / (2.0 * self.rho * self.A0)
    alpha = (self.gamma + 2.0) / (self.gamma + 1.0)

    def spatial_A(A_s, u_s):
        return grad(A_s * u_s)[0]

    def spatial_u(A_s, u_s):
        advection = alpha * u_s * grad(u_s)[0]
        pressure  = (c2 / pow(A_s + DOLFIN_EPS, 0.5)) * grad(A_s)[0]
        viscous   = self.Kr * u_s / (A_s + DOLFIN_EPS)
        ref_area  = (
            (self.beta0 / self.rho)
            * ((1.0 / (2.0 * pow(self.A0, 1.5))) - (pow(A_s + DOLFIN_EPS, 0.5) / pow(self.A0, 2)))
            * self.dA0
        )
        material  = (
            (1.0 / (self.rho * self.A0))
            * (pow(A_s + DOLFIN_EPS, 0.5) - pow(self.A0, 0.5))
            * self.dbeta0
        )
        return advection + pressure + viscous + ref_area + material

    # # Strong PDE Residuals (divided by dt so units match PDE residual)
    R_A = (A - An) / self.dt + self.theta * spatial_A(A, u) + (1.0 - self.theta) * spatial_A(An, un)
    R_u = (u - un) / self.dt + self.theta * spatial_u(A, u) + (1.0 - self.theta) * spatial_u(An, un)

    # # Standard Galerkin Weak Form (identical to your original AF + uF)
    AF = self.dt * R_A * psi_a * dx
    uF = self.dt * R_u * psi_u * dx

    # # SUPG Stabilization Term
    # Evaluate Jacobian & wave speed at theta-weighted state
    A_th = self.theta * A + (1.0 - self.theta) * An
    u_th = self.theta * u + (1.0 - self.theta) * un

    # Maximum characteristic wave speed |lambda_max|
    c_wave = sqrt(c2 * pow(A_th + DOLFIN_EPS, 0.5))
    lambda_max = 0.5 * (1.0 + alpha) * abs(u_th) + sqrt(pow(0.5 * (alpha - 1.0) * u_th, 2) + pow(c_wave, 2))

    # Stabilization parameter tau (factor 0.5 accounts for CG2 midpoint node spacing)
    h = CellDiameter(self.mesh)
    tau = 0.5 * h / (lambda_max + DOLFIN_EPS)

    # Transpose flux Jacobian applied to test function gradients: J^T * grad(psi)
    J_T_psi_A = u_th * grad(psi_a)[0] + (c2 / pow(A_th + DOLFIN_EPS, 0.5)) * grad(psi_u)[0]
    J_T_psi_u = A_th * grad(psi_a)[0] + alpha * u_th * grad(psi_u)[0]

    # Multiply by self.dt to match scaling of AF and uF
    supg = self.dt * tau * (J_T_psi_A * R_A + J_T_psi_u * R_u) * dx

    return AF + uF + supg
