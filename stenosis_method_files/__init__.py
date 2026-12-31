def __init__(
    self,
    ii, jj,
    fluid, vessel, outflow, sol,
    is_root, is_terminal, pass_through,
    comm
):
    if comm is None:
        raise ValueError("no comm, no run")

    self.comm = comm
    self.artery_id = ii
    self.pass_through = pass_through

    # SOLUTION PARAMETERS
    self.dt = sol['dt'][0]
    self.plyodr = int(sol['plyodr'][0])
    self._variational_form = self.theta_subg
    self.theta = sol['theta'][0]
    self.subg_coef = sol['subg_coef'][0]

    # FLUID PARAMETERS
    self.u0 = fluid['u0'][0]
    self.gamma = fluid['gamma'][0]
    self.rho = fluid['rho'][0]
    self.pd = fluid['pd'][0]
    self.mu = fluid['mu'][0]

    self.Kr = 2 * (self.gamma + 2) * pi * self.mu / self.rho

    # VESSEL MATERIAL
    E = vessel['e'][ii]
    h = vessel['h'][ii]
    nu = vessel['nu'][0]
    self.beta = E * h * pow(pi, 0.5) / (1 - nu**2)

    # VESSEL GEOMETRY
    self.L = vessel['l'][ii]
    self.dx = float(sol['dx'][0])

    keys = [
        'rmax', 'rmin', 'state', 'c', 'x0', 'kappa', 'delta',
        'a1', 'a2', 'lp', 'xp', 'rr'
    ]
    self.vessel = {}
    for key, values in vessel.items():
        if key not in keys:
            continue
        try:
            self.vessel[key] = float(values[ii])
        except (ValueError, TypeError):
            self.vessel[key] = values[ii]

    # Stenosis defaults: safe for healthy arteries.
    self.Ksten = 0.0
    self.Lsten = 1.0
    self.stenosis = None

    # OUTFLOW PARAMETERS
    self.is_root = is_root
    self.is_terminal = is_terminal

    if self.is_terminal:
        self.outflow_model = outflow['type'][jj]
        if self.outflow_model == 'reflective':
            self.Rt = outflow['rt'][jj]
    else:
        self.outflow_model = 'junction'
