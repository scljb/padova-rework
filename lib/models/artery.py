"""
auth: L. J. Barratt
Created on 07/05/25

Class housing methods to solve 1D Navier-Stokes solver for flow in compliant tubes using FEniCS.
"""

#%% PACKAGES

# * EXTERNAL LIBRARIES
from fenics import IntervalMesh, near, DOLFIN_EPS, NonlinearVariationalSolver, \
                   FunctionAssigner
from fenics import FiniteElement, FunctionSpace, Expression, Measure,          \
                   Function, split, TestFunction, Constant, DirichletBC,       \
                   derivative, grad, NonlinearVariationalProblem, CellDiameter
from numpy import pi, log, sqrt, ceil
from numpy import array, sum as npsum, diff as npdiff, sort, cumsum, append,   \
                  interp

sol_dtype  = [ ('An', 'd'), ('Un', 'd') ]
prop_dtype = [ ('A0', 'd'), ('u0', 'd'), ('beta', 'd'), ('rho', 'd') ]

# ! i added mpi_comm=self.comm to all Expressions I could find. might cause problems?
# * seems to work fine and fixed the bug :)


#%% CLASS

class Artery:

    def __init__(
            self, 
            ii, jj, 
            fluid, vessel, outflow, sol, 
            is_root, is_terminal, pass_through,
            comm
        ):

        if comm is None:
            raise ValueError('no comm, no run')


        self.comm = comm

        self.artery_id = ii
        self.pass_through = pass_through

        # # SOLUTION PARAMETERS
        self.dt     = sol['dt'][0]          # Time Step [s]
        self.plyodr = int(sol['plyodr'][0]) # Poly. order of finite elements

        # self._variational_form = self.theta_scheme
        self._variational_form = self.theta_subg
        self.theta = sol['theta'][0]        # Theta-scheme parameter [-]

        # # FLUID PARAMETERS
        self.u0    = fluid['u0'][0]     # Initial condition for velocity [m/s]
        self.gamma = fluid['gamma'][0]  # Flow Parameter [-]
        self.rho   = fluid['rho'][0]    # Fluid Density [kg/m3]
        self.pd    = fluid['pd'][0]     # Diastole Pressure [Pa]
        mu         = fluid['mu'][0]     # Fluid Viscosity [Pa s]

        # ? flow resistance coefficient
        self.Kr = 2*(self.gamma+2)*pi*mu/self.rho

        # # VESSEL MATERIAL
        E  = vessel['e'][ii]            # Young's Modulus [Pa]
        h  = vessel['h'][ii]            # Vessel Thickness [m]
        nu = vessel['nu'][0]            # Poisson's Ratio [-]

        # ? material coefficient [kg/s2/cm2]
        self.beta = E*h*pow(pi,0.5)/(1-nu**2)

         # # VESSEL GEOMETRY
        self.L  = vessel['l'][ii]       # Vessel Length [m] 
        self.dx = float(sol['dx'][0])   # Cell size [m]

        # ? store the rest in a dict for later
        keys = [
            'rmax', 'rmin', 'state', 'c', 'x0', 'kappa', 'delta', 'a1', 'a2',
            'lp', 'xp', 'rr'
        ]
        self.vessel = {}
        for key, values in vessel.items():
            if key not in keys:
                continue

            try:
                self.vessel[key] = float(values[ii])

            except ValueError:
                self.vessel[key] = values[ii]


        # # OUTFLOW PARAMETERS
        self.is_root     = is_root
        self.is_terminal = is_terminal

        if self.is_terminal:
            self.outflow_model = outflow['type'][jj]

            if self.outflow_model == 'reflective':
                self.Rt = outflow['rt'][jj]

        else: 
            self.outflow_model = 'junction'


# # ########################### ################# ###########################
# # ########################### NUMERICAL  SYSTEM ###########################
# # ########################### ################# ###########################


    def define_domain(self):

        # # CREATE MESH
        Nx = int( ceil( self.L / self.dx ) )
        self.mesh = IntervalMesh(self.comm, Nx, 0, self.L)

        # # DEFINE FINITE ELEMENT TYPE
        El = FiniteElement('CG', self.mesh.ufl_cell(), self.plyodr)

        # # DEFINE FUNCTION SPACES
        # ? Mixed scaler space: area, velocity
        self.V = FunctionSpace(self.mesh, El*El)

        # ? Scaler space: pressure
        self.W = FunctionSpace(self.mesh, El)

        # # DEFINE GEOMETRY & MATERIALS
        # ? variables
        rmax = self.vessel['rmax']
        rmin = self.vessel['rmin']

        # Reference Radius
        if self.vessel['state'] == 'healthy':
            deg = 3

            r0  = Expression(
                    'Rp * pow(Rd/Rp, x[0]/L)', 
                    degree=deg,
                    Rp=rmax, 
                    Rd=rmin, 
                    L=self.L, 
                    mpi_comm=self.comm
            )
            
            dr0 = Expression('logRdRp / L * r0', 
                    degree=deg, 
                    logRdRp=log(rmin/rmax), 
                    L=self.L, 
                    r0=r0, 
                    mpi_comm=self.comm
            )

            self.beta0 = Expression(
                'beta0', degree=1, beta0=self.beta, mpi_comm=self.comm
            )

            self.dbeta0 = Expression(
                '0.0',
                degree=1, mpi_comm=self.comm
            )
            
        elif self.vessel['state'] == 'stenotic': 
            deg = 4

            rp = self.vessel['rmax']
            rd = self.vessel['rmin']
            L  = self.L

            xp = self.vessel['xp']
            lp = self.vessel['lp']
            rred = self.vessel['rr']

            kappa = self.vessel['kappa']
            delta = self.vessel['delta']

            # derived
            x0 = xp*L
            wp = lp/2
            a1 = x0-wp
            a2 = x0+wp

            # alpha = 10000
            # g_s  = ( alpha*self.vessel['c'] ) / self.L**4
            # g   = Expression(
            #         'exp(-g_s*pow(x[0]-x0,4))', 
            #         degree=deg,
            #         g_s=g_s, 
            #         x0=self.vessel['x0'], 
            #         mpi_comm=self.comm
            # )
            
            # dg  = Expression(
            #         '-4*g_s*pow(x[0]-x0,3)*g', 
            #         degree=deg, 
            #         g_s=g_s, 
            #         x0=self.vessel['x0'], 
            #         g=g, 
            #         mpi_comm=self.comm
            # )
            
            k = log(rd/rp) / L      # taper rate [1/m], 0 if rd == rp

            r0 = Expression(
                'rp * pow(rd/rp, x[0]/L) * (1 - rred*exp(-pow((x[0]-x0)/wp, 4)))',
                degree=deg, rp=rp, rd=rd, L=L, x0=x0, wp=wp, rred=rred,
                mpi_comm=self.comm
            )

            dr0 = Expression(
                'rp * pow(rd/rp, x[0]/L) * ('
                '    k * (1 - rred*exp(-pow((x[0]-x0)/wp, 4)))'
                '  + rred * exp(-pow((x[0]-x0)/wp, 4)) * 4*pow((x[0]-x0)/wp, 3)/wp'
                ')',
                degree=deg, rp=rp, rd=rd, L=L, k=k, x0=x0, wp=wp, rred=rred,
                mpi_comm=self.comm
            )

            self.beta0    = Expression(
                "x[0] < a1 - delta ? beta0 : "
                "x[0] < a1 + delta ? beta0 + ( kappa*beta0 - beta0 ) * ( 3*pow((x[0]-a1+delta)/(2*delta),2) - 2*pow((x[0]-a1+delta)/(2*delta),3) ) :"
                "x[0] < a2 - delta ? kappa * beta0 : "
                "x[0] < a2 + delta ? beta0 + ( kappa*beta0 - beta0 ) * ( 1 - ( 3*pow((x[0]-a2+delta)/(2*delta),2) - 2*pow((x[0]-a2+delta)/(2*delta),3) ) ) :"
                "beta0",
                degree=3, beta0=self.beta, kappa=kappa, a1=a1, a2=a2, delta=delta, mpi_comm=self.comm
            )

            self.dbeta0 = Expression(
                "x[0] < a1 - delta ? 0.0 : "
                "x[0] < a1 + delta ? "
                "(kappa*beta0 - beta0) * (6*((x[0]-a1+delta)/(2*delta)) - 6*pow((x[0]-a1+delta)/(2*delta),2)) / (2*delta) : "
                "x[0] < a2 - delta ? 0.0 : "
                "x[0] < a2 + delta ? "
                "-(kappa*beta0 - beta0) * (6*((x[0]-a2+delta)/(2*delta)) - 6*pow((x[0]-a2+delta)/(2*delta),2)) / (2*delta) : "
                "0.0",
                degree=2, beta0=self.beta, kappa=kappa, a1=a1, a2=a2, delta=delta, mpi_comm=self.comm
            )
            
        else: 
            raise ValueError(f'\'{self.vessel['state']}\' is not a supported artery state.')

        
        # ? reference area at diastole
        self.A0  = Expression(
            'pi * pow(r0, 2)', 
            degree=deg, r0=r0, 
            mpi_comm=self.comm
        )
        self.dA0 = Expression(
            '2*pi*r0*dr0', 
            degree=deg, r0=r0, dr0=dr0, 
            mpi_comm=self.comm
        )


        # # INITIAL WAVE SPEED
        self.c0 = Expression(
            'pow( beta / 2 / rho, 0.5 ) / pow( A0, 0.25 )',
            degree=deg, beta=self.beta0, rho=self.rho, A0=self.A0, 
            mpi_comm=self.comm
        )

        # import matplotlib.pyplot as plt
        # from fenics import plot
        # plot(self.beta0, mesh=self.mesh)
        # plt.show()
        # plot(self.A0, mesh=self.mesh)
        # plt.show() 
        
        # # INITIAL BOUNDARY STATES
        self.A0i = self.A0(0,)              # Inlet reference area
        self.A0o = self.A0(self.L,)         # Outlet reference area
        self.beta0i = self.beta0(0,)        # Inlet reference beta
        self.beta0o = self.beta0(self.L,)   # Outlet reference beta
        self.c0i = self.c0(0,)              # Inlet reference wave speed
        self.c0o = self.c0(self.L,)         # Outlet reference wave speed


    def define_variational_problem(self, solver_params):
        """
        Define the system of coupled equations using the chosen time scheme.
        """

        # # DEFINE MEASURE
        dx = Measure("dx", domain=self.mesh)

        # # NEW SOLUTION
        self.U = Function(self.V)
        A, u   = split(self.U)

        # # OLD SOLUTION
        self.Un = Function(self.V)
        An, un  = split(self.Un)

        # # INITIAL CONDITION
        self.Un.assign(
            Expression(
                ('A0', 'u0'), 
                degree=2, 
                A0=self.A0, 
                u0=self.u0, 
                mpi_comm=self.comm
            )
        )

        # # PRESSURE SOLUTION
        self.pn = Function(self.W)
        self.pn.assign(
            Expression('pext', degree=2, pext=self.pd, mpi_comm=self.comm)
        )

        # # TEST FUNCTIONS
        psi_a, psi_u = TestFunction(self.V)

        # # VARIATIONAL EQUATION            
        self.vp = self._variational_form(dx, A, u, An, un, psi_a, psi_u)

        # # BOUNDARY CONDITIONS
        def inlet_bdry(x, on_boundary):
            return on_boundary and near(x[0], 0, 1e-14)


        def outlet_bdry(x, on_boundary):
            return on_boundary and near(x[0], self.L, 1e-14)
        

        # * Proximal condition
        # ? all inflows are (currently) velocity-defined boundaries
        # TODO pressure boundaries will apply to the area
        self.inlet = Constant(self.u0)
        bc_inlet   = DirichletBC(self.V.sub(1), self.inlet, inlet_bdry)


        # * distal condition
        if self.is_terminal:
            
            if self.outflow_model == 'reflective':
                # ? outflow is reflective. 
                # ? velocity-defined boundary.

                self.outlet = Constant(self.u0)
                bc_outlet   = DirichletBC(
                    self.V.sub(1), self.outlet, outlet_bdry
                )
            
            else:
                # ? outflow is coupled to a wk model.  
                # ? area-defined boundary.
                        
                self.outlet = Constant(self.A0o)
                bc_outlet   = DirichletBC(
                    self.V.sub(0), self.outlet, outlet_bdry
                )

        else:
            # ? outflow is a junction. 
            # ? area-defined boundary.
                        
            self.outlet = Constant(self.A0o)
            bc_outlet   = DirichletBC(
                self.V.sub(0), self.outlet, outlet_bdry
            )

        self.bcs = [bc_inlet, bc_outlet]

        # # BUILD SOLVER
        Jacobian = derivative(self.vp, self.U)
        problem  = NonlinearVariationalProblem(
            self.vp, 
            self.U, 
            self.bcs, 
            J=Jacobian
        )
        self.solver = NonlinearVariationalSolver(problem)
        self.solver.parameters.update(solver_params)


    def theta_scheme(self, dx, A, u, An, un, psi_a, psi_u):
        """
        Variational form using a Theta time scheme.
        """
        
        # # Continuity Equation
        AF = A*psi_a*dx     \
            - An*psi_a*dx   \
            + self.dt * (
                self.theta       * ( grad(A *u )[0]*psi_a*dx )
                + (1-self.theta) * ( grad(An*un)[0]*psi_a*dx )
            )

        # # Momentum Equation
        c2 = self.beta0/2/self.rho/self.A0 
        # ? not full c2, missing 'sqrt(A)/A' but it is included later

        # Momentum correction coefficient [-]
        alpha = (self.gamma+2)*(self.gamma+1)**-1

        uF = u*psi_u*dx     \
            - un*psi_u*dx   \
            + self.dt * (
                # ? Momentum Advection
                self.theta       * alpha * u  * grad(u)[0]  * psi_u * dx
                + (1-self.theta) * alpha * un * grad(un)[0] * psi_u * dx
                # ? Pressure Forcing
                + self.theta     * ( ( c2 / pow(A +DOLFIN_EPS,0.5) ) * grad(A )[0] * psi_u * dx )
                + (1-self.theta) * ( ( c2 / pow(An+DOLFIN_EPS,0.5) ) * grad(An)[0] * psi_u * dx )
                # ? Viscous Dissipation
                + self.theta     * ( self.Kr * u  / (A +DOLFIN_EPS) ) * psi_u * dx
                + (1-self.theta) * ( self.Kr * un / (An+DOLFIN_EPS) ) * psi_u * dx
                # ? Reference Area Pressure Forcing
                + self.theta     * (
                      ( self.beta0 / self.rho )
                    * ( ( 1 / ( 2 * pow(self.A0,1.5) ) ) - ( pow(A +DOLFIN_EPS,0.5) / pow(self.A0,2) ) )
                    * self.dA0 
                ) * psi_u * dx
                + (1-self.theta) * ( 
                      ( self.beta0 / self.rho )
                    * ( ( 1 / ( 2 * pow(self.A0,1.5) ) ) - ( pow(An+DOLFIN_EPS,0.5) / pow(self.A0,2) ) )
                    * self.dA0 
                ) * psi_u * dx
                # ? Vessel Material Pressure Forcing
                + self.theta     * ( 
                      ( 1 / self.rho / self.A0 ) 
                    * ( pow(A +DOLFIN_EPS,0.5) - pow(self.A0,0.5) ) 
                    * self.dbeta0 
                ) * psi_u * dx
                + (1-self.theta) * ( 
                      ( 1 / self.rho / self.A0 ) 
                    * ( pow(An+DOLFIN_EPS,0.5) - pow(self.A0,0.5) ) 
                    * self.dbeta0 
                ) * psi_u * dx
            )
        
        return AF + uF


# # ############################ ############### ############################
# # ############################ SOLVER  METHODS ############################
# # ############################ ############### ############################


    def solve(self):
        """
        Solve the non-linear system built in define_variational_problem().
        """

        self.solver.solve()
    

    def update_solution(self):
        """
        Update the previous solution.
        """

        self.Un.assign(self.U)


    def update_pressure(self):
        """
        Update the pressure based on the previous solution.
        """
        self.pn.assign(
            Expression(
                'p0 + ( beta / Ai ) * ( sqrt(A) - sqrt(Ai) )',
                degree=2, p0=self.pd, beta=self.beta0, A=self.Un.sub(0), Ai=self.A0
            )
        )


    def probe_spatial_solutions(self, x):
        '''
        Evaluates vessel solutions at the specified location, x.
        '''

        An, Un = self.Un(x,)

        assert An > 0, 'negative area is no real'

        return array( (
                An,
                Un
            ),
            dtype=sol_dtype
        )


    def probe_spatial_properties(self, x):
        '''
        Evaluates vessel properties at the specified location, x.
        '''

        return array( (
                self.A0(x,),
                self.u0,        # ! u0 may not be constant
                self.beta0(x,),
                self.rho
            ),
            dtype=prop_dtype
        )


# # ############################# ############# #############################
# # ############################# STEADY  STATE #############################
# # ############################# ############# #############################


    def _nodes(self):
        if not hasattr(self, '_xs'):
            self._xs = sort(self.mesh.coordinates()[:, 0])

        return self._xs


    def _A0_nodes(self):
        if not hasattr(self, '_A0n'):
            self._A0n = array([self.A0(x,) for x in self._nodes()])

        return self._A0n


    def _beta0_nodes(self):
        if not hasattr(self, '_b0n'):
            self._b0n = array([self.beta0(x,) for x in self._nodes()])

        return self._b0n
        

    def resistance(self):
        '''
        Computes the viscous resistance [Pa s/m3] as a sum of the resistance per unit length. Assumes equivilant velocity profile (gamma) as in the transient solver (through self.Kr).

        Kr = 2 * pi * (gamma + 2) * mu / rho
        R  = 2 * pi * (gamma + 2) * mu * integral [ 1 / A0^2 ] dx

        HPL resistance assumes a parabolic profile (gamma=2).
        '''
        
        A0     = self._A0_nodes()
        A_cell = 0.5 * (A0[:-1] + A0[1:])
        return float(
            npsum(self.Kr * self.rho * npdiff(self._nodes()) / A_cell**2)
        )


    def set_steady_state(self, P_out, Q, nitr=10):
        '''
        Set (A, u) to the steady state for outlet pressure P_out and flow Q.
        '''

        xs, A0, b0 = self._nodes(), self._A0_nodes(), self._beta0_nodes()
        kr = self.Kr * self.rho
        A  = A0.copy()

        # # Compute pressurised area and velocity
        # compute pressure along vessel
        for _ in range(nitr):
            A_cell = 0.5 * (A[:-1] + A[1:])
            r_cell = kr * npdiff(xs) / A_cell**2
            R_to_L = append(cumsum(r_cell[::-1])[::-1], 0.0)
            P      = P_out + Q * R_to_L

            # inverted tube law 
            A = (sqrt(A0) + (P - self.pd) * A0 / b0) ** 2


        # compute velocity from flow and area
        U = Q / A

        # at the end of set_steady_state, for the AortaMid node
        Pmid = self.pd + b0/A0*(sqrt(A) - sqrt(A0))
        print(self.artery_id, P_out, P[0], Pmid[len(A)//2], A0[0], A[len(A)//2])

        # ! consistency: tube law should reproduce the HP pressure
        from numpy import allclose
        P_tl = self.pd + (b0 / A0) * (sqrt(A) - sqrt(A0))
        assert allclose(P_tl[-1], P_out, rtol=1e-6)
        assert allclose(A * U, Q)
        # ! testing ^

        # # Assign A/u onto mixed scaler space
        # coordinates of dofs in W scaler space
        X  = self.W.tabulate_dof_coordinates()[:, 0]

        # interpolate numpy arrays onto scaler functions on W
        fA, fU = Function(self.W), Function(self.W)

        # set area in vector
        fA.vector().set_local(interp(X, xs, A))
        fA.vector().apply('insert')

        # set velocity in vector
        fU.vector().set_local(interp(X, xs, U))
        fU.vector().apply('insert')

        # assign scaler functions onto the mixed scaler space V 
        FunctionAssigner(self.V, [self.W, self.W]).assign(self.Un, [fA, fU])
        self.U.assign(self.Un)

        # set boundary conditions
        self.inlet.assign(U[0])
        self.outlet.assign(
            U[-1] if self.outflow_model == 'reflective' 
            else A[-1]
        )


# # ################################ ####### ################################
# # ################################ TESTING ################################
# # ################################ ####### ################################

    def set_zero_flow_state(self):
        '''
        Zero-flow (zero-velocity) initial conditions.

        Initial area is computed assuming a non-zero diastolic pressure and with P-P_e=0 (transmural pressure).

        Equation 16 in Boileau et al. (2015).

        If Pd=0, then Ai=A0.
        '''

        Ai = Expression(
            'Ad * pow(1-sqrt(Ad)*(P_d/beta), 2)', 
            degree=2, 
            Ad=self.A0,         # expression for A0(x)
            P_d=self.pd,        # diastolic pressure
            beta=self.beta0,    # expression for beta(x)
            mpi_comm=self.comm
        )

        # print('ID', self.artery_id)
        # print('A_0', self.A0(self.L/2,))
        # print('r_0', ( self.A0(self.L/2,) / pi )**0.5 )
        # print('A_i', Ai(self.L/2,))
        # print('r_i', ( Ai(self.L/2,) / pi )**0.5 )
        # print('beta', self.beta0(self.L/2,))

        ui = Expression(
            '0', 
            degree=2,
            u0=self.u0, 
            mpi_comm=self.comm
        )

        self.Un.assign(
            Expression(
                ('A0', 'u0'), 
                degree=2, 
                A0=Ai, 
                u0=ui, 
                mpi_comm=self.comm
            )
        )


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

        # # Strong PDE Residuals
        R_A = (A - An) / self.dt + self.theta * spatial_A(A, u) + (1.0 - self.theta) * spatial_A(An, un)
        R_u = (u - un) / self.dt + self.theta * spatial_u(A, u) + (1.0 - self.theta) * spatial_u(An, un)

        # # Standard Galerkin Weak Form
        AF = self.dt * R_A * psi_a * dx
        uF = self.dt * R_u * psi_u * dx

        # # SUPG Stabilization Term (REPLACED BLOCK)
        # 1. Freeze wave speed & tau at previous step (An, un) for smooth Newton Jacobian
        c_sq = c2 * pow(An + DOLFIN_EPS, 0.5)
        u_mag = pow(pow(un, 2) + 1e-8, 0.5)
        lambda_max = 0.5 * (1.0 + alpha) * u_mag + pow(
            pow(0.5 * (alpha - 1.0) * un, 2) + c_sq, 0.5
        )

        # 2. Space-time SUPG parameter tau (accounts for both dt and h)
        h = CellDiameter(self.mesh)
        tau = pow(pow(2.0 / self.dt, 2) + pow(2.0 * lambda_max / h, 2), -0.5)

        # 3. Transpose flux Jacobian applied to test function gradients
        A_th = self.theta * A + (1.0 - self.theta) * An
        u_th = self.theta * u + (1.0 - self.theta) * un

        J_T_psi_A = u_th * grad(psi_a)[0] + (c2 / pow(A_th + DOLFIN_EPS, 0.5)) * grad(psi_u)[0]
        J_T_psi_u = A_th * grad(psi_a)[0] + alpha * u_th * grad(psi_u)[0]

        supg = self.dt * tau * (J_T_psi_A * R_A + J_T_psi_u * R_u) * dx

        return AF + uF + supg
