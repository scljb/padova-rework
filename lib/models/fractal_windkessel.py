"""
auth: L. J. Barratt
date: 30/09/26

Windkessel with properties determined from a symmetric fractal.

R1  (near resistance) == constant = rho*c0/A0  
C   (compliance)      == constant (estimated from fractal)
R2  (total post-capacitor resistance) == Rm + Rf(t) + Re

Rf represents the arteriolar resistances, can be scaled by a value lmbda=r/r0.
"""

#%% PACKAGES
from numpy import sqrt, log, pi, ones, exp
from numpy import arange, asarray, sum, cumsum, any, broadcast_to, concatenate

from lib.models.base_windkessel import BaseWindkessel

#%% CLASS

class FractalWindkessel(BaseWindkessel):
    
    def __init__(self, dt, root, fluid, fractal, wkid=0):

        self.windkessel_id = wkid   # matches the terminal id of the artery

        self.dt = dt    # time step [s]

        # # Properties of the feed artery
        r0 = root.get('r0')             # radius of root artery [m]
        c0 = root.get('c0')             # wave speed in root artery [m/s]

        # near resistance (fixed)
        self.R1 = root.get('z0')        # characeristic impedance of root

        # # Fluid properties
        self.mu   = fluid.get('mu')     # fluid viscosity
        self.rho  = fluid.get('rho')    # fluid density

        self.pin  = 0.0     # inlet pressure
        self.pout = 0.0     # outlet pressure

        # initial state
        self.pcap = 0.0
        self.qin  = 0.0
        self.qout = 0.0

        # # Fractal properties
        self.lrr0 = fractal.get('lrr0')         # root length-radius ratio

        # ? radii of vessel types [m]
        # the arerioles can be updated by the radius,
        # in order to adjust their resistance
        self.artery_cutoff    = fractal.get('rmid')
        self.arteriole_cutoff = fractal.get('rfar')
        self.capillary_cutoff = fractal.get('rcut') 

        # ? scaling factors (optional)
        self.psi = fractal.get('psi', sqrt(0.6)) # radius scaling factor
        self.phi = fractal.get('phi', None)      # length scaling factor

        self._build_fractal()


    def _build_fractal(self):
        '''
        Symmetric bifurcating tree (Alastruey 2006, Sec. 2.8). Generation n has
        2^n identical vessels with R_n = psi^n r0 and l_n = phi^n l0.

        Generation 0 is the 1D terminal artery and is not part of the fractal.
        '''

        r0, lrr0, psi = self.r0, self.lrr0, self.psi        
        self.l0 = lrr0 * r0 # root length
        l0      = self.l0

        # # NUMBER OF GENERATIONS (far termination)
        self.Ncut = int(round(log(self.capillary_cutoff / r0) / log(psi)))
        N = self.Ncut # temporary shorthand

        # # LENGTH SCALING
        if self.phi is None:
            self.phi = (N / (N + 1.0)) / (2.0 * psi**2) # eqn:2.183

        phi = self.phi # temporary shorthand

        # # GEOMETRY PER GENERATION
        gen = arange(1, N+1)
        self.gen = gen
        self.radius0 = psi**gen * r0 # baseline radius
        self.length0 = phi**gen * l0 # baseline length

        # # RESISTANCE PER GENERATION
        Rmu0 = 8.0 * self.mu * l0 / (pi * r0**4)
        self.R_gen0 = Rmu0 * (phi / (2.0 * psi**4))**gen    # eqn:2.166-2.168

        # # TOTAL COMPLIANCE
        C0     = pi * r0**2 * l0 / (self.rho * self.c0**2)
        self.C = sum(C0 * (2.0 * phi * psi**3)**gen)        # eqn:2.177-2.178

        # # MID / FAR / END PERIPHERY SPLIT
        # artery / arteriole / capillary
        self.Nmid = int(sum(self.radius0 >= self.artery_cutoff))
        self.Nfar = int(sum(self.radius0 >= self.arteriole_cutoff))

        # * 0 <= Nmid <= Nfar <= Nend
        k1 = self.Nmid
        k2 = self.Nfar
        if not 0 <= k1 < N:
            raise ValueError(f'nmid must satisfy 0 <= n < N (got {k1}, {N}).')
        if not 0 <= k2 <= N:
            raise ValueError(f'nfar must satisfy 0 <= n <= N (got {k2}, {N}).')
        

        self.Rm     = sum(self.R_gen0[:k1])  # artery    (mid) resistance, fixed
        self.R_far0 = self.R_gen0[k1:k2]     # arteriole (far) resistance, ref
        self.Re     = sum(self.R_gen0[k2:])  # capillary (end) resistance, fixed

        self.lmbda  = ones(k2-k1)            # current radius scaling
        self.Rf     = sum(self.R_far0)       # far resistance

        self.update_far_resistance()


# # #########################################################################
# # State update methods.
# # #########################################################################


    def apply_dilation(self, lmbda):
        '''
        Scale the radii of the arterioles by lmbda=r/r0.
        
        Update the resistances accordingly.
        '''

        lmbda = broadcast_to(asarray(lmbda, dtype=float), self.lmbda.shape)
        if any(lmbda <= 0):
            raise ValueError('lmbda must be positive.')

        self.lmbda = lmbda.copy()
        self.Rf    = sum(self.R_far0 / self.lmbda**4)
        self.update_far_resistance()


    def update_far_resistance(self):
        self.R2 = self.Rm + self.Rf + self.Re


# # #########################################################################
# # Additional methods.
# # #########################################################################


    def get_fractal_state(self):
        '''
        Computes the state the arteriolar generations of the fractal according to the lumped properties of the Windkessel.

        Returns dictionary of arrays of length Nfar-Nmid. 
        '''

        # range of generations holding vaso-active vessels
        k1, k2 = self.Nmid, self.Nfar

        s_all = concatenate((ones(k1), self.lmbda, ones(self.Ncut-k2)))
        R_gen = self.R_gen0 / s_all**4      # R_gen0 already holds the baseline
        drop  = self.qout * R_gen           # pressure drop across generation n

        # pressure in-to / out-of / midpoint-of each vessel generation 
        p_out = self.pout + (sum(drop) - cumsum(drop))
        p_in  = p_out + drop
        p_mid = 0.5 * (p_in + p_out)

        Q = self.qout / 2.0**self.gen       # flow per vessel
        r = s_all * self.radius0            # current radius
        t = 4.0 * self.mu * Q / (pi * r**3) # wall shear stress
        T = p_mid * r                       # Laplace, per unit length

        return dict(
            gen     = self.gen, # [-]
            radius  = r,        # [m]
            Q       = Q,        # [m3/s]
            p_in    = p_in,     # [Pa]
            p_out   = p_out,    # [Pa]
            p       = p_mid,    # [Pa]
            tau     = t,        # [Pa]
            tension = T         # [Pa m]
        )



