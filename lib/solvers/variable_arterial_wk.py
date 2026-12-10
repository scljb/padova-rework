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
from lib.models.variable_windkessel import VariableWindkessel


#%% CLASS

class VariableArterialWK(ArterialNetwork):

    models = ['Artery', 'VariableWindkessel']

    def create_system(self):

        # # INITIALISE ARTERIAL NETWORK
        super().create_system()

        # # INITIALISE WINDKESSEL MODEL(S)
        wk_io = self.io.model_io['VariableWindkessel']
        self.wk_models = {}
        
        # instance windkessel class for each terminal
        for ii in self.local_terminals:
            artery = self.arteries[ii]

            # ? check terminal outflow model is a windkessel
            if self.arteries[ii].outflow_model != 'wk':
                raise NotImplementedError('mismatched boundary types are not supported')

            # ? require equal time steps. if none present, set equal
            wkdt = wk_io.solution.get('dt', [None])[0]
            if ( wkdt is not None ) and ( wkdt != self.dt ):
                raise ValueError('time steps do not match')

            # ? get the inputs for this model
            fluid = self.extract_all_keys(wk_io.fluid)
            frctl = self.extract_all_keys(wk_io.fractal)

            # ? get properties of the terminal feed artery
            r0 = artery.vessel['rmin']
            c0 = artery.c0o
            Rn = artery.rho * c0 / artery.A0o

            # ? instance class
            self.wk_models[ii] = VariableWindkessel(
                self.dt, 
                r0, Rn, c0,
                fluid, frctl,
                wkid=ii
            )


    def initialise_solver(self, called=False):

        if self.rank == 0:
            self.rc.plot(t_start=0, t_end=self.tend, show_mean=True)
            self.rc.plot(t_start=0, t_end=self.rc.delta[0], show_mean=True)
        
        # exit()

        # # Compute root artery flow
        Qroot = self.rc.compute_mean_value(t_start=0, t_end=self.rc.delta[0])
        
        # # Compute resistance and pressure out for each windkessel
        R_term, P_term = {}, {}
        for ii, wk in self.wk_models.items():
            R_term[ii] = wk.total_resistance()
            P_term[ii] = wk.pout

        # # Compute flow, pressure in-to, and pressure out-of each artery
        Q, P_in, P_out  = self.mean_state_solve(Qroot, R_term, P_term)
    
        # # Solve steady state in each windkessels
        for ii, wk in self.wk_models.items():
            wk.update_root_pressure(P_out[ii])
            wk.steady_state_solve()
        
        # # Apply initial area and velocity from flow
        super().initialise_solver(Q, P_out, called=True)

        # # Write initial solution as t=0
        if not called:
            self.m_attrs = self.get_model_dict(a=self)
            self.io.write_solutions(-1, 0, **self.m_attrs)


    def time_evolution(self, pbar):

        for step in pbar:

            pbar.set_postfix(t=self._postfix())

            # # UPDATE ROOT CONDITION
            self.update_root_condition(step)

            # # SOLVE ARTERIAL NETWORK
            self.step(step, write=True)

            # # UPDATE JUNCTION & TERMINAL CONDITIONS
            self.update_junction_condition()
            self.update_terminal_condition(step)
        

    def update_terminal_condition(self, step):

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
            r1 = wk.Rn
            pc = wk.pcap

            # ? compute new boundary solution
            As = newton(
                func=self._coupling_residual,
                x0=Al,
                tol=1e-10,
                maxiter=100,
                args=(Al,Ul,A0,rho,beta,r1,pd,pc)
            )

            # ? calculate area of 'ghost node'
            Ar = pow(2*pow(As,0.25) - pow(Al,0.25),4)

            # ? apply condition (velocity is assumed zero-gradient)
            artery.outlet.assign(Ar)

            # # UPDATE WINDKESSEL MODEL (USING BOUNDARY AREA SOLUTION)
            P_As = pd + ( beta/A0 ) * ( pow(As,0.5) - pow(A0,0.5) )
            wk.update_root_pressure(P_As)
            wk.solve()

            # ? write windkessel solution to file
            self.io.model_io['VariableWindkessel'].write_solution(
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




