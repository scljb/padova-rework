from mpi4py.MPI import MAX

# # #########################################################################
# # Mean-flow state.
# # #########################################################################


def initialise_mean_flow_state(self):
    '''
    Initialises to a mean-flow state using HP law uses the mean inflow.

    Terminal resistances are computed as R_term = R_1 + R_2. Solves HP law in the arterial network. The new terminal pressures are used to initialise the coupled Windkessel models.

    The mean-state is then set in each artery using the tube-law.   
    '''

    # # Compute root artery flow
    Qroot = self.rc.compute_mean_value(t_start=0, t_end=self.tend)
    
    # # Compute resistance and pressure out for each windkessel
    R_term, P_term = {}, {}
    for ii, wk in self.wk_models.items():
        R_term[ii] = wk.total_resistance()
        P_term[ii] = wk.pout

    # # Compute flow, pressure in-to, and pressure out-of each artery
    Q, P_in, P_out  = hp_network(self, Qroot, R_term, P_term)

    # # Solve steady state in each windkessels
    for ii, wk in self.wk_models.items():
        wk.update_root_pressure(P_out[ii])
        wk.steady_state_solve()
    
    # # Apply initial area and velocity from flow
    for idx in self.local_arteries:
        self.arteries[idx].set_steady_state(P_out[idx], Q[idx])


def hp_network(self, Qroot, R_term, pout):
    '''
    R_term, pout : {terminal id: value} for LOCAL terminals.
    Returns full dicts Q, P_in, P_out.
    '''
    Ra     = _arterial_resistances(self)
    R_term = _gather_dict(self, R_term)
    pout   = _gather_dict(self, pout)

    # resistance and pressure
    Req, Peq       = {}, {}

    # flow, pressure in-to, and pressure out-of of each vessel
    Q, P_in, P_out = {}, {}, {}

    def up(a):
        # ? from terminal to root
        # ? recusively sums the resistance in all branches from the root

        if a in self.terminals:
            # terminal vessel resistance + all peripheral resistance
            Req[a] = Ra[a] + R_term[a]
            # peripheral pressure in 
            Peq[a] = pout[a]
            
        else:
            # loop over each daughter
            ds = self.parents[a]
            for d in ds:
                up(d)

            # resistance/pressure in sub trees
            G      = sum(1.0 / Req[d] for d in ds)
            Req[a] = Ra[a] + 1.0 / G
            Peq[a] = sum(Peq[d] / Req[d] for d in ds) / G


    def down(a, Qa):
        # ? from root to terminal
        # ? compute the flow and pressure in/out of each vessel

        Q[a]     = Qa
        P_in[a]  = Peq[a] + Qa * Req[a]
        P_out[a] = P_in[a] - Qa * Ra[a]

        # ? loop over each daughter
        if a not in self.terminals:
            for d in self.parents[a]:
                # junction pressure drives each daughter
                down(d, (P_out[a] - Peq[d]) / Req[d])   

    # ? recursive solve from each root
    for r in self.roots:
        up(r)
        down(r, Qroot)


    return Q, P_in, P_out


# # #########################################################################
# # Helper methods.
# # #########################################################################


def _gather_dict(self, local):
    '''
    Merge per-rank dicts into one full dict, available on every rank.
    Collective: every rank must call it, including ranks with an empty dict.
    '''
    comm = self.comm
    if comm is None or comm.Get_size() == 1:
        return dict(local)

    merged = {}
    for part in comm.allgather(local):
        merged.update(part)
    return merged


def _global_max(self, value):
    '''Max across ranks (collective). Pass 0.0 from ranks with no work.'''

    comm = self.comm
    if comm is None or comm.Get_size() == 1:
        return value

    return comm.allreduce(value, op=MAX)


def _arterial_resistances(self):
    '''
    Series viscous resistance of every artery, available on every rank.

    Geometry only, so it is computed once from the local arteries, gathered,
    and cached. The first call is collective.
    '''
    if not hasattr(self, '_Ra'):
        local    = {
            a: self.arteries[a].resistance()
            for a in self.local_arteries
        }
        self._Ra = _gather_dict(self, local)

    return self._Ra