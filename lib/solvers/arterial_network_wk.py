"""
auth: L. J. Barratt
date: 02/09/26
"""

#%% PACKAGES

#* EXTERNAL LIBRARIES
from scipy.optimize                 import newton
from numpy                          import pow
import sys

#* INTERNAL LIBRARIES
from lib.solvers.arterial_network   import ArterialNetwork
from lib.models.windkessel          import Windkessel


#%% CLASS

class ArterialNetworkWK(ArterialNetwork):

    models = ['Artery', 'Windkessel']

    def create_system(self):

        # # INITIALISE ARTERIAL NETWORK
        super().create_system()

        # # INITIALISE WINDKESSEL MODEL(S)
        # ? get the inputs for this model
        # wk_io = self.io.get_model_data('Windkessel', index=ii)
        wk_io = self.io.model_io['Windkessel']

        # ? require equal time steps. if none present, set equal
        wkdt = wk_io.solution.get('dt', [None])[0]
        if ( wkdt is not None ) and ( wkdt != self.dt ):
            raise ValueError('time steps do not match')
        
        # instance windkessel class for each terminal
        # self.wk_models = list(range(len(self.local_terminals)))
        self.wk_models = {}
        idx = 0 # for indexing the input lists (in order of terminals)
        for ii in self.local_terminals:

            # print(self.arteries[ii].artery_id, self.arteries[ii].is_root, self.arteries[ii].is_terminal, ii)

            # ? check terminal outflow model is a windkessel
            if self.arteries[ii].outflow_model != 'wk':
                raise RuntimeError('all terminals must use a WK model')

            # ? get the inputs for this model
            # wk_io = self.io.get_model_data('Windkessel', indx=ii)
            wk_io = self.io.model_io['Windkessel']

            # ? require equal time steps. if none present, set equal
            wkdt = wk_io.solution.get('dt', [None])[0]
            if ( wkdt is not None ) and ( wkdt != self.dt ):
                raise ValueError('time steps do not match')

            # ? get the inputs for this model
            fluid = self.extract_all_keys(wk_io.fluid)
            vasc = self.extract_all_keys(wk_io.vascular, ii=idx)
            idx += 1

            # ! FOR COMPARISON TO ALASTRUEY
            # * replaces the R1 parameter from the input file to the characteristic impedance of the coupled (feed) artery
            # * e.g. for gaussian pulse with RCR outlet
            # artery = self.arteries[ii]
            # length = artery.L
            # Z0 = artery.rho * artery.c0(length,) / artery.A0(length,)
            # vasc['r1'] = Z0

            # from numpy import pi, sqrt
            # print(
            #     sqrt( artery.A0(length,) / pi ),
            #     artery.c0(length,),
            #     Z0
            # )

            # ? instance class
            self.wk_models[ii] = Windkessel(
                self.dt, 
                0,
                vasc,
                fluid,
                wkid=ii
            )


# # #########################################################################
# # Initialisation.
# # #########################################################################


    def initialise_solver(self, called=False):

        # from lib.etc.artery_zero_state import initialise_zero_flow_state
        # initialise_zero_flow_state(self)

        from lib.etc.artery_zero_state import \
                            initialise_zero_flow_diastole_state
        
        initialise_zero_flow_diastole_state(self)

        # from lib.etc.artery_mean_state import initialise_mean_flow_state
        # initialise_mean_flow_state(self)

        # # Write initial solution as t=0
        if not called:
            self.m_attrs = self.get_model_dict(a=self)
            self.io.write_solutions(-1, 0, **self.m_attrs)


    def initialise_from_file(self):
        
        # initialise arterial network
        super().initialise_from_file()

        # initialise windkessel(s)
        io = self.io.model_io['Windkessel']
        for idx in self.local_terminals:
            wk = self.wk_models[idx]
            time, pcap, qin, qout = io.get_latest_data(idx)
            wk.initialise_from_values(pcap, qin, qout)



# # #########################################################################
# # Boundary conditions.
# # #########################################################################
        

    def update_terminal_condition(self, step):
        ''' 
        Computes new boundary area from previous solution and Windkessel state. 
        '''

        for ii in self.local_terminals:

            # # SOLVE EXPLICIT COUPLING TO RESISTIVE SEGMENT
            artery = self.arteries[ii]
            wk     = self.wk_models[ii]

            # ? solutions at outlet
            Al, Ul = artery.Un(artery.L,)

            # ? reference values at outlet
            A0   = artery.A0(artery.L,)
            rho  = artery.rho
            beta = artery.beta0(artery.L,)
            pd   = artery.pd

            # ? peripheral properties
            r1 = wk.R1
            pc = wk.pcap

            # ? compute new boundary solution
            As = newton(
                func=self._coupling_residual,
                x0=Al,
                tol=1e-10,
                maxiter=100,
                args=(Al,Ul,A0,rho,beta,r1,pd,pc)
            )

            # ? apply condition (velocity is assumed zero-gradient)
            artery.outlet.assign(As)

            # # UPDATE WINDKESSEL MODEL (USING BOUNDARY AREA SOLUTION)
            P_As = pd + ( beta/A0 ) * ( pow(As,0.5) - pow(A0,0.5) )
            wk.update_root_pressure(P_As)
            wk.solve()

            # ? write windkessel solution to file
            self.io.model_io['Windkessel'].write_solution(
                step, self.t, wk
            )


    @staticmethod
    def _coupling_residual(As, Al, Ul, A0, rho, beta, r1, pd, pc):
    
        # # PRESSURE AT BOUNDARY VIA TUBE LAW
        Pe  = pd + ( beta/A0 ) * ( pow(As,0.5) - pow(A0,0.5) )

        # # FORM RESIDUAL FUNCTION
        c = pow(beta/2/rho/A0,0.5)
        cAl = c * pow(Al,0.25)  # Wave speed inside the 1D domain
        cAs = c * pow(As,0.25)  # Wave speed at the boundary
        
        F_1 = r1 * ( Ul + 4 * cAl ) * As
        F_2 = r1 * ( 4 * cAs * As )

        return F_1 - F_2 - Pe + pc




