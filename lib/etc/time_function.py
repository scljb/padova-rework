"""
auth: L. J. Barratt
date: 25/09/26
"""

#%% PACKAGES
from numpy import exp, pi, sin, abs as npabs, maximum
from numpy import arange, sum as npsum, asarray, atleast_1d, linspace, array, \
                  trapezoid, diff
import matplotlib.pyplot as plt

#%% CLASS

class TimeFunction:

    _FORMS = {
        'exponential', 
        'gaussian', 
        'sinusoidal', 
        'step', 
        'box',
        'constant',
        'fourier',
        'expfourier', # this is very slow
        'boileau',
        'file'
    }

    def __init__(self, params):

        self.form = params['form'][0]
        if self.form not in self._FORMS:
            raise ValueError(f"'{self.form}' is not a recognised form. "
                              f"Available: {sorted(self._FORMS)}")


        # # SETUP TIME-DEPENDENT FUNCTION
        setup = getattr(self, f'_setup_{self.form}')
        setup(params)

        # ? set updater
        self._updater = getattr(self, f'_eval_{self.form}')


    def compute_value(self, t):
        return self._updater(t)


    def compute_mean_value(self, t_start, t_end, n_points=1001):
        '''
        Mean value of the time function over [t_start, t_end], estimated with the trapezoidal rule.
        '''

        if t_end <= t_start:
            raise ValueError('t_end must be greater than t_start.')

        t = linspace(t_start, t_end, n_points)
        y = array([self.compute_value(ti) for ti in t], dtype=float)

        return trapezoid(y, t) / (t_end - t_start)


    def plot(self, t_start, t_end, n_points=1001, ax=None, show_mean=False):
        """
        Plot the time function over [t_start, t_end].

        Parameters
        ----------
        t_start, t_end : float
            Bounds of the time window.
        n_points : int
            Number of sample points.
        ax : matplotlib Axes, optional
            Draw on an existing axes (useful for subplots/overlays).
            If None, a new figure is created.
        show_mean : bool
            If True, draw the mean over the window as a dashed line.

        Returns
        -------
        ax : matplotlib Axes
        """

        if t_end <= t_start:
            raise ValueError('t_end must be greater than t_start.')

        t = linspace(t_start, t_end, n_points)
        y = array([self.compute_value(ti) for ti in t], dtype=float)

        if ax is None:
            _, ax = plt.subplots()

        ax.plot(t, y, label=self.form)

        if show_mean:
            mean = self.compute_mean_value(t_start, t_end, n_points)
            ax.axhline(mean, linestyle='--', color='grey',
                    label=f'mean = {mean:.4g}')

        ax.set_xlabel('t')
        ax.set_ylabel('value')
        ax.set_title(f'TimeFunction: {self.form}')
        ax.legend()
        plt.show()

        return ax

    
# # ######################### #################### #########################
# # ######################### EXPONENTIAL FUNCTION #########################
# # ######################### #################### #########################


    def _setup_exponential(self, params):
        self.y1    = params['initial'][0]
        self.dy    = atleast_1d(asarray(params['change'], dtype=float))
        self.delta = atleast_1d(asarray(params['delta'], dtype=float))
        self.tau   = atleast_1d(asarray(params['tau'], dtype=float))

        if not (self.dy.shape == self.delta.shape == self.tau.shape):
            raise ValueError('Given lists of non-equal lengths.')
        

    def _eval_exponential(self, t):
        alpha = t >= self.delta

        return self.y1 + npsum(
            alpha * self.dy * (1.0 - exp(-(t - self.delta) / self.tau))
        )


# # ########################## ################## ##########################
# # ########################## GUASSIAN  FUNCTION ##########################
# # ########################## ################## ##########################


    def _setup_gaussian(self, params):
        self.amp   = params['amplitude'][0]
        self.sigma = params['sigma'][0]
        ncycles    = params['ncycles'][0]
        HR         = params['hr'][0]

        # frequency of wave
        freq       = HR / 60

        # gaussian centres
        self.c     = 3 * self.sigma + arange(ncycles) / freq


    def _eval_gaussian(self, t):
        return self.amp * npsum(
            exp(-((t - self.c) / self.sigma) ** 2)
        )


# # ######################### #################### #########################
# # ######################### SINUSOIDAL  FUNCTION #########################
# # ######################### #################### #########################


    def _setup_sinusoidal(self, params):
        self.mean = params['mean'][0]
        self.amp  = params['amplitude'][0]
        HR        = params['hr'][0]

        # frequency of wave
        self.freq = HR / 60.0


    def _eval_sinusoidal(self, t):
        return self.mean + self.amp * sin(2 * pi * self.freq * t)


# # ############################ ############## ############################
# # ############################ STEP  FUNCTION ############################
# # ############################ ############## ############################


    def _setup_step(self, params):
        self.y1    = params['value1'][0]
        self.y2    = params['value2'][0]
        self.delta = params['delta'][0]


    def _eval_step(self, t):
        alpha = t >= self.delta

        return self.y1 + alpha*( self.y2-self.y1 )


# # ############################# ############ #############################
# # ############################# BOX FUNCTION #############################
# # ############################# ############ #############################


    def _setup_box(self, params):
        self.y1     = params['y1'][0]
        self.dy     = atleast_1d(asarray(params['dy'], dtype=float))
        self.delta1 = atleast_1d(asarray(params['delta1'], dtype=float))
        self.delta2 = atleast_1d(asarray(params['delta2'], dtype=float))


    def _eval_box(self, t):
        active = (t >= self.delta1) & (t < self.delta2)

        return self.y1 + (active * self.dy).sum()

    
# # ############################### ######## ###############################
# # ############################### CONSTANT ###############################
# # ############################### ######## ###############################


    def _setup_constant(self, params):
        self.y = params['value'][0]


    def _eval_constant(self, t):
        return self.y

    
# # ################# #################################### #################
# # ################# FOURIER  WITH EXPONENTIAL TRANSITION #################
# # ################# #################################### #################


    def _setup_expfourier(self, params):
        self.q0    = atleast_1d(asarray(params['q0'],        dtype=float))
        self.hr    = atleast_1d(asarray(params['hr'],        dtype=float))
        self.A     = atleast_1d(asarray(params['amplitude'], dtype=float))
        self.delta = atleast_1d(asarray(params['delta'],     dtype=float))
        self.tau_q = atleast_1d(asarray(params['tau_mean'],  dtype=float))
        self.tau_a = atleast_1d(asarray(params['tau_amp'],   dtype=float))
        self.tau_h = atleast_1d(asarray(params['tau_hr'],    dtype=float))

        n = len(self.q0)
        if not (len(self.hr) == len(self.A) == n):
            raise ValueError("'q0', 'hr' and 'amplitude' must have equal lengths.")
        
        if not (self.delta.shape == self.tau_q.shape == self.tau_a.shape
                == self.tau_h.shape == (n - 1,)):
            raise ValueError("'delta' and the 'tau_*' lists need one entry per "
                            "transition (number of states - 1).")
        
        if (self.delta[1:] <= self.delta[:-1]).any():
            raise ValueError("'delta' must be strictly increasing.")

        # step changes between consecutive states
        self.dq  = diff(self.q0)
        self.dhr = diff(self.hr)
        self.dA  = diff(self.A)

        # normalised cardiac waveform: sum of harmonics
        self._wN   = atleast_1d(
            asarray(params.get('wave_harmonics', [1, 2, 3]), dtype=float)
        )
        self._wamp = atleast_1d(
            asarray(params.get('wave_amps', [1.0, 0.30, 0.10]), dtype=float)
        )
        self._wphi = atleast_1d(
            asarray(params.get('wave_phases', [0.0, -0.5, -1.0]), dtype=float)
        )

        grid  = linspace(0, 2 * pi, 2000, endpoint=False)
        shape = npsum(
            self._wamp[:, None] * sin(
                self._wN[:, None] * grid + self._wphi[:, None]
            ), 
            axis=0
        )   
        # remove mean, normalise to +/-1
        self._wnorm = npabs(shape - shape.mean()).max()


    def _eval_expfourier(self, t):
        # time since each transition started (0 before it starts, so it has no effect yet)
        dt = maximum(t - self.delta, 0.0)

        # mean flow and amplitude: exponential approach to each new state
        mean = self.q0[0] + npsum(self.dq * (1.0 - exp(-dt / self.tau_q)))
        amp  = self.A[0]  + npsum(self.dA * (1.0 - exp(-dt / self.tau_a)))

        # cardiac phase = 2*pi * integral of HR(t)/60 dt, in closed form
        hr_integral = self.hr[0] * t + npsum(
            self.dhr * (dt - self.tau_h * (1.0 - exp(-dt / self.tau_h)))
        )
        phase = 2 * pi * hr_integral / 60.0
        wave = npsum(
            self._wamp * sin(self._wN * phase + self._wphi)
        ) / self._wnorm

        return mean + amp * wave

    
# # ########################### ################ ###########################
# # ########################### FOURIER FUNCTION ###########################
# # ########################### ################ ###########################


    def _setup_fourier(self, params):
        self.q0 = params['q0'][0]
        self.f  = params['hr'][0] / 60.0
        self.A  = params['amplitude'][0]
        self.nh = int(params['harmonics'][0])

        # harmonic numbers, amplitudes and phases (independent of t)
        self._N     = arange(1, self.nh + 1)
        self._A_n   = self.A / self._N ** 1.3
        self._phi_n = -(pi / 12) * (self._N - 1)


    def _eval_fourier(self, t):
        return self.q0 + npsum(
            self._A_n * sin(2 * pi * self._N * self.f * t + self._phi_n)
        )

    
# # ################### ################################ ###################
# # ################### Aortic Inflow Function (Boileau) ###################
# # ################### ################################ ###################


    def _setup_boileau(self, params):
        self.PI = 3.141592653589793
        self.T  = 1.1
        self.ML_S_TO_M3_S = 1e-6


    def _eval_boileau(self, t):
        T  = self.T
        PI = self.PI

        return (
            self.ML_S_TO_M3_S * 10e5 * ( 
                7.9853e-06
              + 2.6617e-05 * sin(  2 *PI*t/T + 0.29498 )
              + 2.3616e-05 * sin(  4 *PI*t/T - 1.1403  )
              - 1.9016e-05 * sin(  6 *PI*t/T + 0.40435 )
              - 8.5899e-06 * sin(  8 *PI*t/T - 1.1892  )
              - 2.436e-06  * sin( 10 *PI*t/T - 1.4918  )
              + 1.4905e-06 * sin( 12 *PI*t/T + 1.0536  )
              + 1.3581e-06 * sin( 14 *PI*t/T - 0.47666 )
              - 6.3031e-07 * sin( 16 *PI*t/T + 0.93768 )
              - 4.5335e-07 * sin( 18 *PI*t/T - 0.79472 )
              - 4.5184e-07 * sin( 20 *PI*t/T - 1.4095  )
              - 5.6583e-07 * sin( 22 *PI*t/T - 1.3629  )
              + 4.9522e-07 * sin( 24 *PI*t/T + 0.52495 )
              + 1.3049e-07 * sin( 26 *PI*t/T - 0.97261 )
              - 4.1072e-08 * sin( 28 *PI*t/T - 0.15685 )
              - 2.4182e-07 * sin( 30 *PI*t/T - 1.4052  )
              - 6.6217e-08 * sin( 32 *PI*t/T - 1.3785  )
              - 1.5511e-07 * sin( 34 *PI*t/T - 1.2927  )
              + 2.2149e-07 * sin( 36 *PI*t/T + 0.68178 )
              + 6.7621e-08 * sin( 38 *PI*t/T - 0.98825 )
              + 1.0973e-07 * sin( 40 *PI*t/T + 1.4327  )
              - 2.5559e-08 * sin( 42 *PI*t/T - 1.2372  )
              - 3.5079e-08 * sin( 44 *PI*t/T + 0.2328  )
            )
        )

    
# # ############################## ########## ##############################
# # ############################## FROM  FILE ##############################
# # ############################## ########## ##############################


    def _setup_file(self, params):
        return NotImplementedError


    def _eval_file(self, t):
        return NotImplementedError



