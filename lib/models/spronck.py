import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit


#%% CLASS
class SpronckRegulation:

    def __init__(self, R_near, length):

        # inputs:
        # R_near -> characterisitic impedances of feed artery (can be 0)
        # R_cap  -> capillary resistance, computed here (can be 0)
                #   estimated from r_cap

        # p_ex   -> keijsers uses this to simulate muscle contraction 
                #   can be 0, like in Secomb et al.
                # ? during exercise this would change within the muscle.

        # K_V and K_R are set by initialisation.

        self.dt = 0.01

        # # Fluid parameters.
        mu = 4.0e-5 # Fluid viscosity

        self.R_near = R_near
        self.R_cap  = 0.0

        # # Geometry parameters.
        self.length = length    # [m]

        self.r_m = 0.0          # radius of maximal muscle force [m]
        self.r_t = 0.0          # muscle tension curve width parameter [m]
        self.r_0 = 7.5e-5       # unstressed radius [m]
        self.h_0 = 0.0          # unstressed wall thickness [m]

        # # Calibration parameters.
        self.K_V = np.pi * self.length
        self.K_R = 8.0 * mu * length / np.pi

        # # Initial Pressures
        self.pin  = 0.0
        self.pout = 0.0
        self.p_ex = 0.0

        # # Activation gain terms.
        self.G_myo   = 3.5      # Myogenic activation gain [-]
        self.G_shear = -2.5     # Shear stress activation gain [-]
        self.G_meta  = 0.0      # Metabolic activation gain [-]

        self.tau_theta = 60.0   # Activation time constant [s]

        # # Tensile parameters.
        self.sigma_e0 = 1490    # Elastic stress parameter [Pa]
        self.sigma_ec = 5510    # Elastic stress parameter [Pa]
        self.K_sigma = 4.5      # Elastic stress exponent [-]

        self.n_m = 1.75         # Muscle tension curve exponent [-]

        self.eta = 6370         # Wall viscosity [Pa.s]

        # # Myogenic activation parameters.
        self.T_max0 = 5.0       # Basal muscle tension [Pa]
        self.T_myo0 = 0.0       # Tension in initial state.
        self.T_myoS = 0.2*self.T_max0 # Normalising tension [Pa.cm]

        # # Shear activation parameters.
        self.K_shear = 0.0      # Set in baseline, such that A_shear == 0. 

        # # Metabolic activation parameters.
        self.M_oxy0    = 0.0    # Blood oxygen in initial state.
        self.M_oxy     = 0.0    # Blood oxygen in current state.

        # # Reference activation.
        self.K_initial = 0.0    # Activation in initial state.


# # #########################################################################
# # Steady state methods.
# # #########################################################################


    def steady_state_solve(self):
        '''
        Solves the steady state system for the set boundary conditions. 
        '''

        pass


# # #########################################################################
# # Transient methods.
# # #########################################################################


    def solve(self):
        '''
        Solves the transient system for the set boundary conditions. 
        '''
        sol = solve_ivp(
            self._coupled_rates, 
            (0.0, self.dt), 
            [self.r, self.theta],
            method='Radau', 
            rtol=1e-6, 
            atol=[1e-9, 1e-9]
        )
        if not sol.success:
            raise RuntimeError(f'solve_ivp failed: {sol.message}')

        self.r, self.theta = float(sol.y[0, -1]), float(sol.y[1, -1])


    def _coupled_rates(self, y):
        r     = max(y[0], 1.0e-6) # maintain a positive radius
        theta = y[1]

        # # Radius ODE
        drdt = self._radius_rate(r, theta)

        # # Activation ODE
        S_tone   = self._compute_stimulus(r, theta, drdt)
        dthetadt = (expit(2.0 * S_tone) - theta) / self.tau_theta
        
        return np.array([drdt, dthetadt])


    def _radius_rate(self, r, theta):
        '''
        dr/dt, equation A4.
        '''

        Ra = self._compute_resistance(r)
        R1 = self.get_inlet_resistance(r, Ra)
        R2 = self.get_outlet_resistance(r, Ra)
        h  = self._compute_wall_thickness(r)
        S  = self._compute_static_tension(r, theta)

        numerator   = self.r_0*( (self.pin*R2 + self.pout*R1)*r - (R1 + R2)*S ) 
        denominator = 2.0*self.K_V*self.r_0*r**2*R1*R2 + self.eta*h*(R1 + R2)

        return numerator / denominator



# # #########################################################################
# # Boundary update methods.
# # #########################################################################


    def update_inflow_pressure(self, pressure):
        '''Inlet pressure through R1.'''
        self.pin = pressure


    def update_outflow_pressure(self, pressure):
        '''Outlet pressure.'''
        self.pout = pressure


    def update_metabolic_signal(self, oxygen):
        '''Blood oxygen from coupled model.'''
        self.M_oxy = oxygen


# # #########################################################################
# # Outputs.
# # #########################################################################


    def get_inlet_resistance(self, r=None, Ra=None):
        '''
        Resistance between inlet and pressure node:
            R_1 = R_near + R_a/2
        '''
        r  = self.r if r is None else r
        Ra = self._compute_resistance(r) if Ra is None else Ra

        return self.R_near + 0.5*Ra


    def get_outlet_resistance(self, r=None, Ra=None):
        '''
        Resistance between pressure node and outlet:
            R_2 = R_cap + R_a/2
        '''
        r  = self.r if r is None else r
        Ra = self._compute_resistance(r) if Ra is None else Ra
        
        return self.R_cap + 0.5*Ra


    def get_lumped_parameters(self, r=None, theta=None):
        '''
        Nodal pressure (P_a), inflow (q_in), and outflow (q_out).
        '''
        r     = self.r     if r     is None else r
        theta = self.theta if theta is None else theta
        rdot  = self._compute_radius_rate(r, theta)

        p_a   = self._compute_node_pressure(r, theta, rdot)
        R_a   = self._compute_resistance(r)
        R_1   = self.get_inlet_resistance(r, R_a)
        R_2   = self.get_outlet_resistance(r, R_a)

        q_in  = (self.pin - p_a)  / R_1
        q_out = (p_a - self.pout) / R_2
        
        return p_a, q_in, q_out


# # #########################################################################
# # Parameter compute methods.
# # #########################################################################
# ? not for access outside this class
# ? used during solver methods 


    def _compute_resistance(self, r):
        return self.K_R / r**4


    def _compute_wall_thickness(self, r):
        '''Wall thickness at constant wall cross-section (paper Eq. 8).'''
        return np.sqrt(r**2 + 2.0 * self.r0 * self.h0 + self.h0**2) - r


    def _compute_external_tension(self, r):
        return self.p_ex * (r + self._compute_wall_thickness(r))


    def _compute_elastic_tension(self, r):
        '''Elastic wall tension (paper Eq. 5).'''
        eps     = (r - self.r0) / self.r0
        sigma_e = self.sigma_e0 * (np.exp(self.K_sigma * eps)-1) + self.sigma_ec
        return self._compute_wall_thickness(r) * sigma_e


    def _compute_muscular_tension(self, r, theta):
        '''Muscular wall tension (paper Eq. 6 & 9).'''
        T_max = self.T_max0 * (1 - theta)
        x     = np.abs((r - self.r_m) / (self.r_t - self.r_m))
        return T_max * np.exp(-x**self.n_m)

#
    def _compute_viscous_tension(self, r, drdt):
        '''Viscous wall tension (paper Eq. 7).'''
        return self.eta * self._compute_wall_thickness(r) * drdt / self.r0


    def _compute_static_tension(self, r, theta):
        elastic  = self._compute_elastic_tension(r)
        muscular = self._compute_muscular_tension(r, theta)
        external = self._compute_external_tension(r)

        return elastic + muscular + external


    def _compute_total_tension(self, r, theta, drdt):
        '''Equal to  fluid tension.'''
        static = self._compute_static_tension(r, theta)
        viscous = self._compute_viscous_tension(r, drdt)

        return static + viscous


    def _compute_wall_tension(self, r, theta, drdt):
        '''Equal to fluid tension (pr) - external tension (p_ex*(r+h)).'''
        elastic  = self._compute_elastic_tension(r)
        muscular = self._compute_muscular_tension(r, theta)
        viscous  = self._compute_viscous_tension(r, drdt)

        return elastic + muscular + viscous


    def _compute_node_pressure(self, r, theta, drdt):
        return self._compute_total_tension(r, theta, drdt) / r


    def _compute_stimulus(self, r, theta, drdt):
        '''
        S_tone = myogenic + shear + metabolic + basal + ...
        '''

        # ? myogenic activation
        T     = self._compute_total_tension(r, theta, drdt)
        A_myo = ( T - self.T_myo0 ) / self.T_myoS

        # ? shear stress activation
        pa, qin, qout = self.get_lumped_parameters(r, theta)
        qa = 0.5 * (qin + qout)
        A_shear = self.K_shear * qa / r**3 - 1

        # ? metabolic activation
        A_meta = self.M_oxy0 - self.M_oxy 

        return (
            self.G_myo   * A_myo
          + self.G_shear * A_shear
          + self.G_meta  * A_meta
          + self.K_initial
        )



# # #########################################################################
# # Setters & getters.
# # #########################################################################


    @property
    def p_ex(self):
        return self._p_ex

    @p_ex.setter
    def p_ex(self, pressure):
        self._p_ex = pressure