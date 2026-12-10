"""
auth: L. J. Barratt
date: 02/09/26
"""

#%% PACKAGES

#* EXTERNAL LIBRARIES
from scipy.optimize import newton
from numpy          import pow, max as npmax, abs
from mpi4py.MPI     import COMM_SELF
from sys            import exit

#* INTERNAL LIBRARIES
from lib.solvers.arterial_network import ArterialNetwork
from lib.solvers.windkessel_tone  import WindkesselTone


#%% CLASS

class ArterialWindkesselTone(ArterialNetwork):

    models = [
        'Artery', 
        'VariableWindkessel',
        'VectorisedToneRegulation'
    ]

    def create_system(self):

        # # INITIALISE ARTERIAL NETWORK
        super().create_system()

        # # INITIALISE WINDKESSEL+TONE MODEL(s)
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

            # ? get properties of the terminal feed artery
            r0     = artery.vessel['rmin']
            c0     = artery.c0o
            Rn     = artery.rho * c0 / artery.A0o

            # ? instance class
            self.wk_models[ii] = WindkesselTone(
                comm=COMM_SELF,
                io=self.io,
                tend=self.tend,
                extras=(self.dt, r0, c0, Rn, ii)
            )

    def test_init(self):
        import numpy as np

        P_ROOTS = [3e3, 6e3, 9e3, 12e3, 18e3, 24e3, 30e3]   # also try 3e4

        for P_ROOT in P_ROOTS:

            for ii, wkt in self.wk_models.items():
                wk, tone = wkt.wk, wkt.tone
                k1 = wk.Nmid
                k2 = wk.Nfar

                wk.update_root_pressure(P_ROOT)
                wk.apply_dilation(1.0)
                wk.steady_state_solve()
                st = wk.generation_state()

                T_cur = st['tension'][k1:k2] * 1e3            # Pa m -> dyn/cm
                grid  = np.linspace(0.2, 1.2, 1001)
                f = np.array([
                    T_cur - (tone._Tpassive(np.full(tone.n, g))
                            + 0.5 * tone._Tactive(np.full(tone.n, g)))
                    for g in grid
                ]).T

                print('-'*50)
                print(f'ROOT PRESSURE: {P_ROOT}')
                print(
                    f'term {ii}: r0={wk.r0:.3e} Rn={wk.Rn:.3e} Rm={wk.Rm:.3e} '
                    f'Rf={wk.Rf:.3e} N={wk.Ncut} Nmid={k1} Nfar={k2}'
                )
                print(
                    f'{"gen":>4} {"r[um]":>7} {"p[mmHg]":>8} {"T_cur":>8} {"f(1)":>8} '
                    f'{"root(s)":>12}'
                )
                
                for j, g in enumerate(tone.gen):
                    s = np.sign(f[j])
                    idx = np.where(s[:-1] * s[1:] <= 0)[0]
                    roots = ', '.join(f'{grid[i]:.3f}' for i in idx) or 'NONE'
                    print(
                        f'{g:4d} {st["radius"][k1+j]*1e6:7.1f} '
                        f'{st["p"][k1+j]/133.322:8.1f} {T_cur[j]:8.1f} '
                        f'{f[j, np.argmin(abs(grid-1))]:8.1f} {roots:>12}'
                    )


    def initialise_solver(
            self, 
            maxiter=100,
            lsiter=100,
            tol=1e-6,
            called=False
    ):

        # self.test_init()


        print(f'{self.wk_models[0].wk.total_resistance():.3e}')
        print(f'{self.arteries[0].resistance():.3e}')



        exit()

        self.rc.plot(t_start=0, t_end=self.tend)

        # ? mean flow over cycle
        Qroot = self.rc.compute_mean_value(t_start=0, t_end=self.tend)

        # current lmbda
        lmbda = {
            ii: wkt.tone.lmbda.copy() 
            for ii, wkt in self.wk_models.items()
        }

        # # ITERATION LOOP
        targets, res, Q, P_in, P_out = self.steady_state_solve(lmbda, Qroot)
        
        for itr in range(maxiter):

            # ? check residual across all distributed systems
            if res < tol:
                break

            # ? line search on the global residual
            alpha = 1.0
            for lsitr in range(lsiter):
                trial = {
                    ii: lmbda[ii] + alpha * (targets[ii] - lmbda[ii])
                    for ii in lmbda
                }

                t_targets, t_res, t_Q, t_P_in, t_P_out = \
                    self.steady_state_solve(trial, Qroot)

                
                print(f'{itr}({lsitr})', t_P_out, t_targets)

                if t_res < res:
                    break

                alpha *= 0.5

            else:
                raise ValueError(
                    f"line search failure at iteration {itr}({lsitr}): "
                    f"||F||={res:.3e}"
                )

            # ? accept: the trial evaluation becomes the new base point
            lmbda                 = trial
            targets, res          = t_targets, t_res
            Q, P_in, P_out        = t_Q, t_P_in, t_P_out

        else:
            # ? the loop ran out of iterations; check tolerance of last step
            if res >= tol:
                raise RuntimeError(
                    f"no convergence in {maxiter} iterations: res={res:.3e}"
                )

        # # FINALISE INITIALISATION
        for ii, wkt in self.wk_models.items():
            wkt.tone.lmbda = lmbda[ii].copy()
            wkt.tone.set_basal_state()


        super().initialise_solver(Q=Q, P_out=P_out, called=True)
        
        # ? write initial solution
        if not called:
            self.m_attrs = self.get_model_dict(a=self)
            self.io.write_solutions(-1, 0, **self.m_attrs)


    def steady_state_solve(self, lmbda, Qroot):

        # ? peripheral resistance at the trial dilation
        R_local, P_local = {}, {}
        for ii, wkt in self.wk_models.items():
            wkt.wk.apply_dilation(lmbda[ii])
            R_local[ii] = wkt.wk.total_resistance()
            P_local[ii] = wkt.wk.pout

        # ? mean flow and pressure on the whole tree
        Q, P_in, P_out  = self.mean_state_solve(Qroot, R_local, P_local)

        # ? each terminal's wk+tone steady state at its own pressure
        targets = {
            ii: wkt.steady_state_solve(lmbda[ii], P_out[ii])
            for ii, wkt in self.wk_models.items()
        }

        # ? global residual (ranks with no terminals contribute 0)
        local_res = max(
            (npmax(abs(targets[ii] - lmbda[ii])) for ii in targets),
            default=0.0
        )
        res = self._global_max(local_res)

        return targets, res, Q, P_in, P_out


    def time_evolution(self, pbar):

        for step in pbar:

            pbar.set_postfix(t=self._postfix())

            # # SOLVE ARTERIAL NETWORK
            # ? update root & junction condition
            self.update_root_condition(step)
            self.update_junction_condition()

            # ? update network solution
            self.step(step, write=True)

            # # SOLVE TERMINAL SUB-SYSTEMS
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

            # # SOLVE WINDKESSEL + TONE MODEL
            # ? compute boundary pressure
            P_As = pd + ( beta/A0 ) * ( pow(As,0.5) - pow(A0,0.5) )
            
            # ? step system 
            wk.step(step, P_As)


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




