"""
auth: L. J. Barratt
Created on 12/05/25

Cass housing methods for generating an arterial network.
"""

#%% PACKAGES

# * EXTERNAL LIBRARIES
from os     import makedirs
from mpi4py.MPI import MAX

# * INTERNAL LIBRARIES
from lib.solvers.base_solver     import BaseSolver
from lib.models.artery           import Artery
from lib.etc                     import fem_solvers as fems

from lib.etc.artery_inlet_brentq import newton_inflow_2 as root_solver
from lib.etc.artery_utillities   import splitting as junction_solve
from lib.etc.artery_utillities   import check_stability


#%% CLASS

class ArterialNetwork(BaseSolver):

    models = ['Artery']

    def configure_mpi(self, comm):

        super().configure_mpi(comm)

        if comm is not None:
            from lib.mpi.artery_mpi import ArteryMPI
            self.mpi = ArteryMPI(comm)

        else:
            self.mpi = None


    def create_system(self):

        io = self.io.model_io['Artery']

        # # STORE PARAMETERS        
        # * Solver options
        self.solver_params = fems.lu  
        # ! mumps, {lu}, gmres, bicgstab
        
        # * Time Parameters
        self.t    = 0                               # initial time [s]
        self.dt   = io.solution['dt'][0]            # time step size [s]
        self.start_step = 0
        self.Nt   = int(round(self.tend/self.dt))+1 # number of steps

        # * Network Parameters
        # number of arteries in network
        self.nart      = int(io.network['number_of_arteries'][0])

        # list of arteries by id 
        # ? this will hold the Artery instances
        self.arteries  = list(range(self.nart))

        # list of root and terminal ids
        self.roots     = io.network['roots']
        self.terminals = io.network['terminals']

        # dictionary mapping parent to daughter ids
        self.parents   = io.network['parents']

        # reverse mapping of daughters to parents
        self.daughters = {}
        for p, daughters in self.parents.items():
            for d in daughters:
                self.daughters.setdefault(d, []).append(p)


        # # RANK DISTRIBUTION
        if self.mpi is not None:
            # distribute arteries to ranks
            self.local_arteries, rank_to_arteries = \
                    self.mpi.distribute_arteries(self.nart)

        else:
            indices = list(range(len(self.arteries)))
            self.local_arteries = indices
            rank_to_arteries    = {0: indices}

        
        # map artery ids to owner rank
        self.arteries_to_rank = {
            a: r
            for r, arteries in rank_to_arteries.items()
            for a in arteries
        }

        # store owned artery ids by groups
        self.local_roots     = []
        self.local_parents   = {}
        self.local_daughters = {}
        self.local_terminals = []

        for idx in self.local_arteries:

            if idx in self.roots:
                self.local_roots.append(idx)

            if idx in self.parents:
                self.local_parents[idx] = self.parents[idx]

            if idx in self.daughters:
                self.local_daughters[idx] = self.daughters[idx]

            if idx in self.terminals:
                self.local_terminals.append(idx)


        # # CREATE NETWORK
        self.generate_network()


    def generate_network(self):

        io = self.io.model_io['Artery']

        for idx in self.local_arteries:

            # ? vessel type
            is_root     = idx in self.roots
            is_parent   = idx in self.parents
            is_terminal = idx in self.terminals

            if not (is_root or is_parent or is_terminal):
                raise ValueError(f'Artery {idx} cannot be classified '
                                  'as root, parent, or terminal.')

            # ? junction type: pass-through or split/merge
            is_pass = is_parent and ( len( self.parents[idx] ) == 1 )

            # ? get terminal index
            terminal_idx = None
            if is_terminal:
                terminal_idx = self.terminals.index(idx)


            # ? create per artery comm for arterial instance
            if self.mpi is not None:
                comm_self = self.comm.Split(color=self.rank, key=0)

            else: 
                from mpi4py.MPI import COMM_SELF
                comm_self = COMM_SELF


            # ? create instance
            self.arteries[idx] = Artery(
                idx,
                terminal_idx,
                io.fluid,
                io.vessel,
                io.outflow,
                io.solution,
                is_root,
                is_terminal,
                is_pass,
                comm_self
            )

            # ? define finite element system
            self.arteries[idx].define_domain()
            self.arteries[idx].define_variational_problem(
                self.solver_params
            )

            # ? create folder for output
            if self.io.continue_from_previous is None:
                output = self.io.output_dir / f'artery_{idx}'
                makedirs(output, exist_ok=False)


# # ############################## ########### ##############################
# # ############################## SOLVER INIT ##############################
# # ############################## ########### ##############################


    def initialise_solver(self, called=False):
        if called:
            self.m_attrs = self.get_model_dict(a=self)
            self.io.write_solutions(-1, 0, **self.m_attrs)


    def initialise_from_file(self):
        io = self.io.model_io['Artery']

        # get spatial area and velocity, update each artery.Un
        for idx in self.local_arteries:
            artery = self.arteries[idx]
            time, A, u = io.get_latest_data(idx)
            artery.set_solution_from_array(A, u)

        # reset time to end of previous sim plus the time step
        self.t = time + self.dt

        # update the starting step
        self.start_step = round(time / self.dt)



# # ############################# ############# #############################
# # ############################# TIME STEPPING #############################
# # ############################# ############# #############################


    def time_evolution(self, pbar):

        for step in pbar:

            pbar.set_postfix(t=self._postfix())

            # # UPDATE ROOT, JUNCTION, & TERMINAL CONDITIONS
            self.update_root_condition(step)
            self.update_junction_condition()
            self.update_terminal_condition(step)

            # # SOLVE ARTERIAL NETWORK
            self.step(step, write=True)


    def step(self, step, write=False):

        # # SOLVE EACH ARTERIAL SYSTEM
        for idx in self.local_arteries:
        
            # ? solve
            artery = self.arteries[idx]
            artery.solve()

            # ? output to file
            # Output on the first and final (firnal) step plus every write step
            firnal = ( step==0 ) or ( step==self.Nt )
            if ( firnal or not step % self.io.write_increment ) and write:
                self.io.model_io['Artery'].write_arterial_solution(
                    artery, self.t
                )

            # ? update old solution
            artery.update_solution()

            # ? check stability
            check_stability(idx, artery, self.dt, disp=False)

        # # UPDATE TIME
        self.t += self.dt


# # ########################## ################### ##########################
# # ########################## BOUNDARY CONDITIONS ##########################
# # ########################## ################### ##########################


    def update_root_condition(self, step):
        '''
        Updates the root inlet condition for the network.

        Compute the unique state (As, Us) using appropriate function.
        Then compute the velocity at a 'ghost' node outside the domain,
        applying this new value to the root, assuming Ar=Al.
        '''

        for ii in self.local_roots:

            # ? compute new value
            Qin = self.rc.compute_value(self.t + self.dt)

            # ? call newton-raphson solver to compute A and U for given Qin
            As0, Us0, Ur = root_solver(self.arteries[ii], Qin)

            # ? apply condition
            self.arteries[ii].inlet.assign(Us0)


    def update_junction_condition(self):

        for pid, dids in self.parents.items():
                        
            p_rank  = self.arteries_to_rank[pid]
            d_ranks = [self.arteries_to_rank[d] for d in dids]

            # ? skip when this rank is not involved
            if not ( (self.rank == p_rank) or (self.rank in d_ranks) ):
                continue

            # ? ranks owning the parent: receive -> solve -> send/apply
            if self.rank == p_rank:
                self.junction_parent_solver(pid, dids, d_ranks)
                continue

            # ? ranks owning daughter(s): send -> receive -> apply
            owned = [did for did, rid in zip(dids, d_ranks) if rid == self.rank]

            for did in owned:
                self.junction_daughter_send(did, p_rank)

            for did in owned:
                self.junction_daughter_apply(did, p_rank)


    def junction_parent_solver(self, pid, dids, d_ranks):

        # # GET INFLOW SOLUTIONS FOR DAUGHTER(S)
        daughters = [None] * len(dids)
        for i, (did, rid) in enumerate( zip(dids, d_ranks) ):

            if rid == self.rank:
                # Local daughter
                ddx = self.arteries[did].dx
                daughters[i] = (
                    self.arteries[did].probe_spatial_solutions(ddx),
                    self.arteries[did].probe_spatial_properties(0.0)
                )

            else:
                # Remote daughter
                daughters[i] = self.comm.recv(source=rid, tag=did)


        # # GET OUTFLOW DATA FOR PARENT
        pdx = self.arteries[pid].dx
        L   = self.arteries[pid].L
        parent = (
            self.arteries[pid].probe_spatial_solutions(L-pdx),
            self.arteries[pid].probe_spatial_properties(L)
        )

        # # SOLVE JUNCTION
        solution = junction_solve(
            parent, 
            *daughters,
            ids=(pid, *dids)
        )
        p_sol, *d_sol = solution

        # # APPLY SOLUTIONS
        # ? apply area solution to parent
        A_sol = p_sol[0]
        self.arteries[pid].outlet.assign(A_sol) #p_sol[0]


        # ? velocity solutions to daughter(s). zip truncates to len(dids), so a
        # ? pass-through junction ignores any padding entry from junction_solve
        for sol, did, rid in zip(d_sol, dids, d_ranks):
            # velocity is None, the daughter does not exist
            vel = None if sol is None else sol[1]
            if vel is None: continue

            if rid == self.rank:
                # Local apply
                self.arteries[did].inlet.assign(vel)
            else:  
                # Send to daughter
                self.comm.send(vel, dest=rid, tag=did)


    def junction_daughter_send(self, did, p_rank):
        dx = self.arteries[did].dx
        data = (
            self.arteries[did].probe_spatial_solutions(dx),
            self.arteries[did].probe_spatial_properties(0.0)
        )
        self.comm.send(data, dest=p_rank, tag=did)


    def junction_daughter_apply(self, did, p_rank):
        vel = self.comm.recv(source=p_rank, tag=did)
        self.arteries[did].inlet.assign(vel)


    def update_terminal_condition(self, step):
        '''
        Boundary velocity defined by the defined reflection (Rt) of the forward propagating wave.
        '''

        for ii in self.local_terminals:

            artery = self.arteries[ii]
            end    = artery.L

            # ? boundary solution
            Un = artery.probe_spatial_solutions(end,)
            Al, Ul = Un['An'], Un['Un']

            # ? source terms
            p = artery.probe_spatial_properties(end,)
            A0, u0, beta, rho = p['A0'], p['u0'], p['beta'], p['rho']
            c0 = artery.c0(end,)

            # ? compute new boundary solution
            c  = pow(beta/2/rho/A0,0.5)*pow(Al,0.25)  # wave speed
            Wf = Ul - u0 + 4 * (c - c0)               # forward characteristic
            Ur = Wf * (1 - artery.Rt) - Ul            # boundary velocity

            # ? apply condition
            artery.outlet.assign(Ur)  # Area is assumed zero-gradient


# ! #########################################################################
# ! #########################################################################
# ! #########################################################################


    def compute_junction_variables(self, artery, is_parent):
        '''
        Compute the solution at the foot of the outgoing characteristic.
         
        Returns these solutions and the boundary properties.

        # ! Needs further testing. the application of the result seems to break this method. if i could apply the boundary conditions though the characteristics, this may work better. or maybe dampen the step between the previous solution and the applied condition.
        # ! or, more likely, compute a more appropriate A/U after the junction solve using characteristics (linear extrapolation?) 
        '''

        from numpy import sqrt

        if is_parent:
            xb = artery.L
        else:
            xb = 0.0


        prop  = artery.probe_spatial_properties(x=xb)
        s_end = artery.probe_spatial_solutions(x=xb)

        # characteristic speed at the junction end
        c   = sqrt( prop['beta'] / (
                2.0 * prop['rho'] * prop['A0']
            )
        ) * s_end['An']**0.25

        if is_parent:
            lam = c + s_end['Un']
        else:
            lam = s_end['Un'] - c

        d = min(max(lam * self.dt, 0.0), artery.dx)

        if is_parent:
            x_foot = artery.L - d
        else:
            x_foot = d

        return ( artery.probe_spatial_solutions(x=x_foot), prop )