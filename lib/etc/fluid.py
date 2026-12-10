"""
auth: L. J. Barratt
date: 10/10/26
"""

#%% CLASS

class Fluid:   
    ''' NOT IMPLEMENTED YET, JUST A PLANNED CHANGE''' 
    
    _FLUIDS = {
        'blood'
    }

    def __init__(self, fluid):

        self.fluid = fluid
        if self.fluid not in self._FLUIDS:
            raise ValueError(
                f'{self.form} is not a recognised bluid.'
                f'Available: {sorted(self._FLUIDS)}'
            )

        # set attributes for fluid type
        setup = getattr(self, f'_setup_{self.form}')
        setup()


    def get_properties(self):
        return (
            self.density,
            self.viscosity,
        )


    def _setup_blood(self):
        self.density   = 1060
        self.viscosity = 0.004
