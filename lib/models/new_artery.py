"""
auth: L. J. Barratt
date: 13/11/26

Class housing methods to solve 1D Navier-Stokes solver for flow in compliant tubes using FEniCS.
"""

#%% PACKAGES

# * EXTERNAL LIBRARIES
from fenics import IntervalMesh, near, DOLFIN_EPS, NonlinearVariationalSolver, \
                   FunctionAssigner
from fenics import FiniteElement, FunctionSpace, Expression, Measure,          \
                   Function, split, TestFunction, Constant, DirichletBC,       \
                   derivative, grad, NonlinearVariationalProblem
from numpy import pi, log, sqrt, ceil, exp
from numpy import array, sum as npsum, diff as npdiff, sort, cumsum, append,   \
                  interp
from lib.etc.fem_solvers import lu as lu_parameters

sol_dtype   = [ ('An', 'd'), ('Un', 'd') ]
prop_dtype  = [ ('A0', 'd'), ('u0', 'd'), ('beta', 'd'), ('rho', 'd') ]

vessel_keys = [ 'rmax', 'rmin', 'state', 'c', 'x0', 'kappa', 
                'delta', 'a1', 'a2' ]


#%% CLASS

class Artery:

    def __init__(self, ii, sol, fluid, vessel, comm):
        '''
        Stores solver parameters, computes simple coefficents, unit conversion.
        '''

        if comm is None:
            raise ValueError('Artery() needs a comm. Even if just a MPI_SELF.')


        self.comm = comm
        self.artery_id = ii

        # # SOLUTION PARAMETERS
        self.dt     = sol['time_step']
        self.plyodr = int( sol['polynomial_order'] )
        self.theta  = sol['theta']

        # TODO working on adding a taylor-galerkin version (should be drop-in)
        self._variational_form  = self.crank_nicholson_scheme

        # # FLUID PARAMETERS
        self.u0    = fluid['initial_velocity']      # [m/s], constant
        self.gamma = fluid['profile_coefficient']   # [-]
        self.rho   = fluid['fluid-density']         # [kg/m3]
        self.pd    = fluid['diastole_pressure']     # [Pa]
        mu         = fluid['fluid_viscosity']       # [Pa s]

        # ? flow resistance coefficient
        self.Kr = 2*(self.gamma+2)*pi*mu/self.rho

        # * Vessel geometry
        self.L  = vessel['length']              # [m] 
        self.dx = float( sol['cell_length'] )   # [m]

        # ? storing the rest for later
        # TODO maybe store all of them, check what else is in vessel

        self.vessel = {}
        for key, values in vessel.items():
            if key not in vessel_keys:
                continue

            try:
                self.vessel[key] = float(values[ii])

            except ValueError:
                self.vessel[key] = values[ii]


    def initialise_solver(self, solver_parameters):
        '''
        Creates solver objects and set methods.
        '''

        self.define_domain(self)
        self.define_problem(self, solver_parameters)


    def define_domain(self):
        '''
        Creates FEniCS FEM objects (mesh, elements, spaces) and defines expressions for reference states (area, beta, wave speed).
        '''
        
        # # FEM OBJECTS
        # * Mesh
        Nx = int( ceil( self.L / self.dx ) ) # num of cells from cell size
        self.mesh = IntervalMesh(self.comm, Nx, 0, self.L)

        # * Finite elements
        El = FiniteElement('CG', self.mesh.ufl_cell(), self.plyodr)

        # * Functions spaces
        # ? Mixed scaler space: area, velocity
        self.V = FunctionSpace(self.mesh, El*El)

        # ? Scaler space: pressure
        self.W = FunctionSpace(self.mesh, El)

        # # REFERENCE STATE EXPRESSIONS
        state = 0 if self.vessel['state'] == 'healthy' else 1
        deg   = 3 if state == 1 else 4 

        # ? expressions for area
        # radius
        g = Expression( 'state * h * -exp(-L/w*pow(x[0]-x0*L,4)) + 1', 
            degree=deg,
            state=state,
            h=self.vessel['h'], 
            w=self.vessel['w'], 
            x0=self.vessel['x0'], 
            L=self.L,
            mpi_comm=self.comm
        )

        r0 = Expression( 'Rp * pow(Rd/Rp, x[0]/L) * g', 
            degree=deg,
            Rp=self.vessel['rp'], 
            Rd=self.vessel['rd'], 
            L=self.L, 
            g=g,
            mpi_comm=self.comm
        )

        # derivative of radius
        dg  = Expression( 'state * 4 * h * (L/w) * pow(x[0]-x0,3) * g', 
            degree=deg,
            state=state,
            h=self.vessel['h'], 
            w=self.vessel['w'], 
            x0=self.vessel['x0'], 
            L=self.L,
            mpi_comm=self.comm
        )

        dr0 = Expression( '', 
            mpi_comm=self.comm                      # TODO STUFF HERE
        )

        # area
        self.A0 = Expression( 'pi * pow(r0, 2)', 
            degree=deg, r0=r0, mpi_comm=self.comm
        )

        # derivative of area
        self.dA0 = Expression( '2*pi*r0*dr0', 
            degree=deg, r0=r0, dr0=dr0, mpi_comm=self.comm
        )

        # ? expressions for material coefficient
        # average radius from prox. and dist. radius
        ravg = ( self.vessel['rp'] + self.vessel['rd'] ) / 2

        # use olufsen's relation to compute Eh from radius
        Eh = self.compute_vessel_stiffness(ravg)

        # base material coefficient
        nu = 0.5  # assumes incompressible vessel wall
        self.beta = Eh*pow(pi,0.5)/(1-nu**2)

        # constants in beta functions
        kappa = self.vessel['kappa'] # multiplier for beta
                                     # coef. inside stenotic region
        a1 = self.vessel['a1']       # start of region
        a2 = self.vessel['a2']       # end of region
        delta = self.vessel['delta'] # half length for transition window

        # c1 piece-wise polynomial for beta(x)
        # constant in x for healthy vessels
        self.beta0    = Expression(
            "x[0] < a1 - delta ? beta0 : "
            "x[0] < a1 + delta ? beta0 + ( kappa*beta0 - beta0 ) * ( 3*pow((x[0]-a1+delta)/(2*delta),2) - 2*pow((x[0]-a1+delta)/(2*delta),3) ) :"
            "x[0] < a2 - delta ? kappa * beta0 : "
            "x[0] < a2 + delta ? beta0 + ( kappa*beta0 - beta0 ) * ( 1 - ( 3*pow((x[0]-a2+delta)/(2*delta),2) - 2*pow((x[0]-a2+delta)/(2*delta),3) ) ) :"
            "beta0",
            degree=3, beta0=self.beta, kappa=kappa, a1=a1, a2=a2, delta=delta, mpi_comm=self.comm
        )

        # derivative of beta(x)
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

        # ? expressions for wave speed
        self.c0 = Expression( 'pow( beta/2/rho, 0.5 ) / pow( A0, 0.25 )',
            degree=deg,
            beta=self.beta0,
            rho=self.rho,
            A0=self.A0, 
            mpi_comm=self.comm
        )

        # * reference parameters at the boundaries
        self.A0i = self.A0(0,)              # Inlet reference area
        self.A0o = self.A0(self.L,)         # Outlet reference area
        self.beta0i = self.beta0(0,)        # Inlet reference beta
        self.beta0o = self.beta0(self.L,)   # Outlet reference beta
        self.c0i = self.c0(0,)              # Inlet reference wave speed
        self.c0o = self.c0(self.L,)         # Outlet reference wave speed


    def define_problem(self, solver_parameters=lu_parameters):
        '''
        Creates FEniCS FEM functions for area (A) and velocity (u), the corresponding test-functions, and the variational form with boundary conditions, Jacobian, and solver object attribute (used to solve). 
        '''

        # # DEFINE MEASURE
        dx = Measure("dx", domain=self.mesh)

        # # NEW SOLUTION
        self.U = Function(self.V)
        A, u   = split(self.U)

        # # OLD SOLUTION
        self.Un = Function(self.V)
        An, un  = split(self.Un)

        # # INITIAL CONDITION
        self.Un.assign( Expression(
                ('A0', 'u0'), 
                degree=2, 
                A0=self.A0, 
                u0=self.u0, 
                mpi_comm=self.comm
        ) )

        # # PRESSURE SOLUTION
        self.pn = Function(self.W)
        self.pn.assign( Expression(
            'pext', degree=2, pext=self.pd, mpi_comm=self.comm
        ) )

        # # TEST FUNCTIONS
        psi_a, psi_u = TestFunction(self.V)

        # # VARIATIONAL EQUATION            
        self.vp = self._variational_form(dx, A, u, An, un, psi_a, psi_u)

        # # BOUNDARY CONDITIONS
        def inlet_bdry(x, on_boundary):
            return on_boundary and near(x[0], 0, 1e-14)

        def outlet_bdry(x, on_boundary):
            return on_boundary and near(x[0], self.L, 1e-14)

        # ? Proximal condition
        self.inlet = Constant(self.u0)
        bc_inlet   = DirichletBC(self.V.sub(1), self.inlet, inlet_bdry)

        # ? Distal condition
        if self.is_terminal and ( self.outflow_model == 'reflective' ):
            # ? velocity-defined boundary.
            self.outlet = Constant(self.u0)
            bc_outlet   = DirichletBC(self.V.sub(1), self.outlet, outlet_bdry)

        else:
            # ? outflow is a wk model or junction.  
            # ? area-defined boundary.
            self.outlet = Constant(self.A0o)
            bc_outlet   = DirichletBC(self.V.sub(0), self.outlet, outlet_bdry)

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
        self.solver.parameters.update(solver_parameters)


# # #########################################################################
# # Steady state methods.
# # #########################################################################


    def set_mean_flow_state(self):
        '''
        Set (A, u) to mean-flow steady state for outlet pressure P_out and flow Q computed from mean-flow state for an arterial network. 
        '''
        raise NotImplementedError


    def set_zero_flow_state(self):
        '''
        Set (A, u) to zero-flow state. 

        Initial area is computed assuming a non-zero diastolic pressure and with P-P_e=0 (transmural pressure).

        Equation 16 in Boileau et al. (2015).
        '''
        
        Ai = Expression(
            'Ad * pow( 1 - sqrt(Ad)*(P_d/beta) ), 2)', 
            degree=2, 
            Ad=self.A0,         # expression for A0(x)
            P_d=self.pd,        # diastolic pressure
            beta=self.beta0,    # expression for beta(x)
            mpi_comm=self.comm
        )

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


# # #########################################################################
# # Transient solver methods
# # #########################################################################


    def solve(self):
        '''
        Solve the non-linear system built in define_problem().
        '''
        self.solver.solve()
    

    def update_solution(self):
        '''
        Update the previous solution.
        '''
        self.Un.assign(self.U)


    def crank_nicholson_scheme(self, dx, A, u, An, un, psi_a, psi_u):
        """
        Variational form using a Crank-Nicholson time scheme.
        """
        
        # Area Equation
        AF = A*psi_a*dx     \
            - An*psi_a*dx   \
            + self.dt * (
                self.theta       * ( grad(A *u )[0]*psi_a*dx )
                + (1-self.theta) * ( grad(An*un)[0]*psi_a*dx )
            )

        # Momentum Equation
        c2 = self.beta0/2/self.rho/self.A0 
        # ? not full c2, missing 'sqrt(A)/A' but it is included later

        # Momentum correction coefficient [-]
        alpha = (self.gamma+2)*(self.gamma+1)**-1

        uF = u*psi_u*dx     \
            - un*psi_u*dx   \
            + self.dt * (
                #? Momentum Advection
                self.theta       * alpha * u  * grad(u)[0]  * psi_u * dx
                + (1-self.theta) * alpha * un * grad(un)[0] * psi_u * dx
                #? Pressure Forcing
                + self.theta     * ( ( c2 / pow(A +DOLFIN_EPS,0.5) ) * grad(A )[0] * psi_u * dx )
                + (1-self.theta) * ( ( c2 / pow(An+DOLFIN_EPS,0.5) ) * grad(An)[0] * psi_u * dx )
                #? Viscous Dissipation
                + self.theta     * ( self.Kr * u  / (A +DOLFIN_EPS) ) * psi_u * dx
                + (1-self.theta) * ( self.Kr * un / (An+DOLFIN_EPS) ) * psi_u * dx
                #? Reference Area Pressure Forcing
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
                #? Vessel Material Pressure Forcing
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


# # #########################################################################
# # Additional compute methods.
# # #########################################################################


    def update_pressure(self):
        '''
        Update the pressure based on the previous solution.

        Not reqiuired for solution.
        '''
        self.pn.assign(
            Expression(
                'p0 + ( beta / Ai ) * ( sqrt(A) - sqrt(Ai) )',
                degree=2, p0=self.pd, beta=self.beta, 
                A=self.Un.sub(0), Ai=self.A0
            )
        )


    def evaluate_pressure_at_x(self, x):
        '''
        Evaluates the pressure at a specified location, x=[0,1], using the tube law.
        '''

        return (
            self.pd + ( self.beta0p(x,) / self.A0p(x,) ) * (
                sqrt(self.Un(x,)[0]) - sqrt(self.A0p(x,))
            )
        )


    def compute_vessel_stiffness(self, radius):
        '''
        Computes vessel stiffness using the empirical relation from 
        Olufsen, et al. (1999).

        Returns
        -------
        Eh : float
            Young's Modulus multiplied by the vessel thickness.
        '''

        # ? constants for radius in metres
        k1 = 2e6        # Pa  (kg / m / s2)
        k2 = -2253      # 1/m
        k3 = 8.65e4     # Pa  (kg / m / s2)

        # ? threshold check
        # relations has a singularity near with small radii
        radius = 5e-4 if radius < 5e-4 else radius

        # return Eh
        return ( k1 * exp(k2 * radius) + k3 ) * radius


    def resistance(self):
        '''
        Computes the viscous resistance [Pa s/m3] as a sum of the resistance per unit length. Assumes equivilant velocity profile (gamma) as in the transient solver (through self.Kr) instead of a parabolic profile in HPL (gamma=2).

        Kr = 2 * pi * (gamma + 2) * mu / rho
        R  = 2 * pi * (gamma + 2) * mu * integral [ 1 / A0^2 ] dx
        '''
        
        A0     = self._A0_nodes()
        A_cell = 0.5 * (A0[:-1] + A0[1:])
        return float(
            npsum(self.Kr * self.rho * npdiff(self._nodes()) / A_cell**2)
        )
    

# # #########################################################################
# # Helper methods.
# # #########################################################################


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