"""
auth: L. J. Barratt
date: 22/09/26
"""

#%% PACKAGES


#%% CLASS

class BaseModel:

    def __init__(self):
        '''
        Stores solver parameters, computes simple coefficents, unit conversion.
        '''
        raise NotImplementedError


    def initialise_solver(self):
        '''
        Creates solver objects and set methods.
        '''
        raise NotImplementedError


    def steady_state_solve(self):
        '''
        Solves steady state or simplified equations to produce a steady solution.
        '''
        raise NotImplementedError


    def solve(self):
        '''
        Solves time-dependent equations once.
        '''
        raise NotImplementedError
