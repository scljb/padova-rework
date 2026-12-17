

class SpronckRegulation:

    def __init__(self):
        pass


# # #########################################################################
# # Steady state methods.
# # #########################################################################


    def steady_state_solve(self):
        '''
        Solves the steady state system for the set boundary conditions. 
        '''

        pass


# # #########################################################################
# # Steady state methods.
# # #########################################################################


    def solve(self):
        '''
        Solves the transient system for the set boundary conditions. 
        '''

        pass


# # #########################################################################
# # Boundary update methods.
# # #########################################################################
# ? for applying an inflow or outflow pressure value


    def update_inflow_pressure(self, pressure):
        self.pin = pressure


    def update_outflow_pressure(self, pressure):
        self.pout = pressure


# # #########################################################################
# # Parameter compute methods.
# # #########################################################################
# ? not for access outside this class
# ? used during solver methods 


    def _compute_external_pressure(self):
        pass


    def _compute_elastic_tension(self):
        pass


    def _compute_muscular_tension(self):
        pass


    def _compute_viscous_tension(self):
        pass


    def _compute_static_tension(self):
        elastic    = self._compute_elastic_tension()
        muscular   = self._compute_muscular_tension()
        p_external = self._compute_external_pressure()

        return elastic + muscular + p_external


    def _compute_total_tension(self):
        static = self._compute_static_tension()
        viscous = self._compute_viscous_tension()

        return static + viscous


# # #########################################################################
# # ...
# # #########################################################################
    