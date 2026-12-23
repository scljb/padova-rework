SOLVER_REGISTRY = {

    'ArterialNetwork': {
        'class':  [ 
            'lib.solvers.arterial_network',  
            'ArterialNetwork' 
        ]
    },

    'NewArterialNetwork': {
        'class':  [ 
            'lib.solvers.new_arterial_network',  
            'NewArterialNetwork' 
        ]
    },
    
    'ArterialNetworkWK': {
        'class':  [ 
            'lib.solvers.arterial_network_wk',  
            'ArterialNetworkWK' 
        ]
    },
    
    'VariableArterialWK': {
        'class':  [ 
            'lib.solvers.variable_arterial_wk',  
            'VariableArterialWK' 
        ]
    },

    'SkeletalMuscle': {
        'class':  [ 
            'lib.solvers.skeletal_muscle',  
            'SkeletalMuscle' 
        ]
    },

    'VariableWKTone': {
        'class':  [ 
            'lib.solvers.variable_wk_tone',  
            'VariableWKTone' 
        ]
    },

}