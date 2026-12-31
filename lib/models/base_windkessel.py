"""
auth: L. J. Barratt
date: 23/12/26

Windkessel with properties given by input file.

R1  (near resistance) == constant  
C   (compliance)      == constant
R2  (far resistance)  == constant
"""

#%% PACKAGES
from numpy  import exp

#%% CLASS

class BaseWindkessel:

    def __init__(self, dt, properties, wkid=0):

        self.windkessel_id = wkid # matches the terminal id of the artery

        self.dt = dt    # time step [s]

        # # VASCULAR PROPERTIES
        self.R1 = properties.get('r1')
        self.R2 = properties.get('r2')
        self.C  = properties.get('c')

        # # FLUID PROPERTIES
        self.pin  = 0.0     # inlet pressure
        self.pout = 0.0     # outlet pressure

        # initial state
        self.pcap = 0.0
        self.qin  = 0.0
        self.qout = 0.0


# # #########################################################################
# # State update methods.
# # #########################################################################


    def update_root_pressure(self, pressure):
        self.pin = pressure


    def update_outlet_pressure(self, pressure):
        self.pin = pressure


# # #########################################################################
# # Solver methods.
# # #########################################################################


    def initialise_from_values(self, pcap, qin, qout):
        self.pcap = pcap
        self.qin  = qin
        self.qout = qout


    def steady_state_solve(self):
        '''
        At steady state:
            - dp/dt = qin-qout == 0
        '''

        g1, g2 = 1.0 / self.R1, 1.0 / self.R2
        self.pcap = (self.pin * g1 + self.pout * g2) / (g1 + g2)
        self._update_flows()


    def solve(self):
        '''
        C dp/dt = (pin - p)/R1 - (p - pout)/R2 is linear with constant
        coefficients over a step, so p relaxes exponentially to p_inf.
        '''

        g1, g2 = 1.0 / self.R1, 1.0 / self.R2
        p_inf  = (self.pin * g1 + self.pout * g2) / (g1 + g2)
        tau    = self.C / (g1 + g2)
        self.pcap = p_inf + (self.pcap - p_inf) * exp(-self.dt / tau)
        self._update_flows()


    def _update_flows(self):
        self.qin  = (self.pin  - self.pcap) / self.R1
        self.qout = (self.pcap - self.pout) / self.R2


# # #########################################################################
# # Additional methods.
# # #########################################################################


    def get_current_state(self):
        return self.pcap, self.qin, self.qout


    def compute_total_resistance(self):
        return self.R1 + self.R2

    