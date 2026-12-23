"""
auth: L. J. Barratt
date: 25/02/26

Runner script to call PADOVA solvers.
"""

#%% PACKAGES

#* EXTERNAL LIBRARIES
import mpi4py
mpi4py.rc.finalize = False

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="ufl")
from argparse import ArgumentParser

import gc
import sys
import os

#* INTERNAL LIBRARIES
from lib.ova import OVA as ova


#%% MAIN

if __name__ == "__main__":
    
    parser = ArgumentParser(
        description='PADOVA numerical solver.'
    )
    parser.add_argument(
        '-c', '--case_name', type=str, required=True,
        help='name of case directory which includes ova input files in .cfg format'
    )
    parser.add_argument(
        '-v', '--verbose', action='store_true', default=False,
        help='enable detailed terminal output'
    )
    parser.add_argument(
        '-p', '--progress_bar', action='store_true', default=False,
        help='enable progress bar during simulation'
    )
    parser.add_argument(
        '--cont', type=str, required=False,
        help='continue a previous simulation from directory inside the case directory'
    )
    parser.add_argument(
        '--plot', type=int, default=-1,
        help='switch action to plot data for given iteration in case directory. takes integer input as the output iteration to plot'
    )
    parser.add_argument(
        '--parallel', action='store_true', default=False,
        help='enable parallelisation using mpi4py. reads from [MPI] section in settings.cfg in case directory'
    )
    args = parser.parse_args()

    # Call OVA startup class
    sim = ova(
        args
    )

    # Garbage collection
    del sim
    gc.collect()
    sys.stdout.flush()
    sys.stderr.flush()

    if args.parallel:
        from mpi4py import MPI
        MPI.COMM_WORLD.Barrier()
        if not MPI.Is_finalized():
            MPI.Finalize()

        os._exit(0)
