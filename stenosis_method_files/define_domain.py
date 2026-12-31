def define_domain(self):
    # CREATE MESH
    Nx = int(ceil(self.L / self.dx))
    self.mesh = IntervalMesh(self.comm, Nx, 0, self.L)

    # FINITE ELEMENT SPACES
    El = FiniteElement('CG', self.mesh.ufl_cell(), self.plyodr)
    self.V = FunctionSpace(self.mesh, El * El)
    self.W = FunctionSpace(self.mesh, El)

    # GEOMETRY & MATERIALS
    rmax = self.vessel['rmax']
    rmin = self.vessel['rmin']

    if self.vessel['state'] == 'healthy':
        deg = 3
        r0 = Expression(
            'Rp * pow(Rd/Rp, x[0]/L)',
            degree=deg, Rp=rmax, Rd=rmin, L=self.L,
            mpi_comm=self.comm
        )
        dr0 = Expression(
            'logRdRp / L * r0',
            degree=deg, logRdRp=log(rmin/rmax), L=self.L,
            r0=r0, mpi_comm=self.comm
        )
        self.beta0 = Expression(
            'beta0', degree=1, beta0=self.beta, mpi_comm=self.comm
        )
        self.dbeta0 = Expression('0.0', degree=1, mpi_comm=self.comm)

    elif self.vessel['state'] == 'stenotic':
        deg = 4
        rp = self.vessel['rmax']
        rd = self.vessel['rmin']
        L = self.L
        xp = self.vessel['xp']
        lp = self.vessel['lp']
        rred = self.vessel['rr']
        kappa = self.vessel['kappa']
        delta = self.vessel['delta']

        x0 = xp * L
        wp = lp / 2.0
        a1 = x0 - wp
        a2 = x0 + wp

        k = log(rd/rp) / L

        r0 = Expression(
            'rp * pow(rd/rp, x[0]/L) '
            '* (1 - rred*exp(-pow((x[0]-x0)/wp, 4)))',
            degree=deg, rp=rp, rd=rd, L=L, x0=x0, wp=wp,
            rred=rred, mpi_comm=self.comm
        )
        dr0 = Expression(
            'rp * pow(rd/rp, x[0]/L) * ('
            'k * (1 - rred*exp(-pow((x[0]-x0)/wp, 4)))'
            '+ rred*exp(-pow((x[0]-x0)/wp, 4))'
            '* 4*pow((x[0]-x0)/wp, 3)/wp'
            ')',
            degree=deg, rp=rp, rd=rd, L=L, k=k, x0=x0, wp=wp,
            rred=rred, mpi_comm=self.comm
        )

        self.beta0 = Expression(
            "x[0] < a1 - delta ? beta0 : "
            "x[0] < a1 + delta ? beta0 + (kappa*beta0-beta0) * "
            "(3*pow((x[0]-a1+delta)/(2*delta),2) "
            "- 2*pow((x[0]-a1+delta)/(2*delta),3)) : "
            "x[0] < a2 - delta ? kappa*beta0 : "
            "x[0] < a2 + delta ? beta0 + (kappa*beta0-beta0) * "
            "(1 - (3*pow((x[0]-a2+delta)/(2*delta),2) "
            "- 2*pow((x[0]-a2+delta)/(2*delta),3))) : beta0",
            degree=3, beta0=self.beta, kappa=kappa,
            a1=a1, a2=a2, delta=delta, mpi_comm=self.comm
        )
        self.dbeta0 = Expression(
            "x[0] < a1 - delta ? 0.0 : "
            "x[0] < a1 + delta ? "
            "(kappa*beta0-beta0) * "
            "(6*((x[0]-a1+delta)/(2*delta)) "
            "- 6*pow((x[0]-a1+delta)/(2*delta),2))/(2*delta) : "
            "x[0] < a2 - delta ? 0.0 : "
            "x[0] < a2 + delta ? "
            "-(kappa*beta0-beta0) * "
            "(6*((x[0]-a2+delta)/(2*delta)) "
            "- 6*pow((x[0]-a2+delta)/(2*delta),2))/(2*delta) : 0.0",
            degree=2, beta0=self.beta, kappa=kappa,
            a1=a1, a2=a2, delta=delta, mpi_comm=self.comm
        )

    else:
        raise ValueError(
            f"'{self.vessel['state']}' is not a supported artery state."
        )

    # Reference area at diastolic pressure
    self.A0 = Expression(
        'pi * pow(r0, 2)', degree=deg, r0=r0, mpi_comm=self.comm
    )
    self.dA0 = Expression(
        '2*pi*r0*dr0', degree=deg, r0=r0, dr0=dr0,
        mpi_comm=self.comm
    )

    # Initialise the empirical stenosis loss. K is referenced to
    # the unobstructed upstream velocity Q/S0.
    if self.vessel['state'] == 'stenotic':
        self.define_stenosis_loss()
        self.stenosis_mask = Expression(
            'x[0] >= a1 && x[0] <= a2 ? 1.0 : 0.0',
            degree=0,
            a1=self.stenosis['a1'],
            a2=self.stenosis['a2'],
            mpi_comm=self.comm
        )
    else:
        self.Ksten = 0.0
        self.Lsten = 1.0
        self.stenosis = None
        self.stenosis_mask = Constant(0.0)

    # Initial wave speed
    self.c0 = Expression(
        'pow(beta / 2 / rho, 0.5) / pow(A0, 0.25)',
        degree=deg, beta=self.beta0, rho=self.rho, A0=self.A0,
        mpi_comm=self.comm
    )

    # Initial boundary states
    self.A0i = self.A0(0,)
    self.A0o = self.A0(self.L,)
    self.beta0i = self.beta0(0,)
    self.beta0o = self.beta0(self.L,)
    self.c0i = self.c0(0,)
    self.c0o = self.c0(self.L,)
