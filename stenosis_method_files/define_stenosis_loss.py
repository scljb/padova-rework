def define_stenosis_loss(self, Q_ref=None):
    """
    Calculate the Seeley-Young loss coefficient used by Steele et al.

    Q_ref is the reference volumetric flow [m^3/s]. If omitted, the
    initial flow estimate self.u0 * S0 is used. A non-zero reference
    flow is required because the empirical coefficient uses Re0.
    """
    if self.vessel['state'] != 'stenotic':
        self.Ksten = 0.0
        self.Lsten = 1.0
        self.stenosis = None
        return

    rp = self.vessel['rmax']
    rd = self.vessel['rmin']
    xp = self.vessel['xp']
    Ls = self.vessel['lp']
    rr = self.vessel['rr']

    if Ls <= 0:
        raise ValueError("Stenosis length lp must be positive.")
    if not 0.0 <= rr < 1.0:
        raise ValueError("Stenosis radial reduction rr must be in [0, 1).")

    x0 = xp * self.L

    # Unstenosed radius at the stenosis centre, including the
    # artery's existing longitudinal taper.
    r0 = rp * (rd / rp)**(x0 / self.L)
    S0 = pi * r0**2
    S1 = pi * (r0 * (1.0 - rr))**2
    D0 = 2.0 * r0

    if Q_ref is None:
        Q_ref = self.u0 * S0

    Re0 = self.rho * abs(Q_ref) * D0 / self.mu
    if Re0 <= 0.0:
        raise ValueError(
            "A non-zero reference flow is required to calculate the "
            "Seeley-Young coefficient. Supply Q_ref to "
            "define_stenosis_loss(Q_ref=...)."
        )

    Kv = 32.0 * (Ls / D0) * (S0 / S1)**2
    Kt = 1.52

    K = (
        2.0
        * (Kv / Re0 + 0.5 * Kt * (S0 / S1 - 1.0)**2)
        * (S1 / S0)**2
    )

    self.Ksten = float(K)
    self.Lsten = float(Ls)
    self.stenosis = {
        'x0': x0,
        'Ls': Ls,
        'a1': x0 - Ls / 2.0,
        'a2': x0 + Ls / 2.0,
        'S0': S0,
        'S1': S1,
        'D0': D0,
        'Re0': Re0,
        'Kv': Kv,
        'Kt': Kt,
        'K': K
    }
