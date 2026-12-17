# # #########################################################################
# # Zero-flow state.
# # #########################################################################


def initialise_zero_flow_state(self):
        
    # # Set zero-flow state in each artery
    for ii in self.local_arteries:
        self.arteries[ii].set_zero_flow_state()

    # # Steady state solve of each Windkessel
    for ii in self.local_terminals:
        artery = self.arteries[ii]
        wk     = self.wk_models[ii]

        # artery properties
        L    = artery.L
        A0   = artery.A0(L,)
        beta = artery.beta0(L,)
        pd   = artery.pd
        Un   = artery.probe_spatial_solutions(L)
        An   = Un['An']

        # compute boundary pressure at arterial outlet
        P_As = pd + ( beta/A0 ) * ( pow(An,0.5) - pow(A0,0.5) )

        # set inflow pressure, solve steady state
        wk.update_root_pressure(P_As)
        wk.steady_state_solve()