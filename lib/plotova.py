"""
auth: L. J. Barratt
date: 29/10/26
"""

from pathlib   import Path
from importlib import import_module
from sys import exit

#%% CLASS
class PlotOVA:

    PLOT_REGISTRY = {
        'Artery':             ('lib.plot.plot_artery',     'PlotArtery'),
        'VariableWindkessel': ('lib.plot.plot_windkessel', 'PlotWindkessel'),
        'OxygenTransport':    ('lib.plot.plot_oxygen',     'PlotOxygen'),
        'CellularMetabolism': ('lib.plot.plot_metabolism', 'PlotMetabolism'),
        'ToneRegulation':     ('lib.plot.tone_io',         'PlotTone'),
    }

    def __init__(self, case_dir, output_itr):

        # # inputs case_dir (directory) and output_itr (iteration)
        self.case_dir = Path(case_dir)
        self.output_dir = self.case_dir / f'out_{output_itr}'
        self.plot_dir = self.output_dir / 'plots'

        # check if the output directory exists
        if not self.output_dir.is_dir():
            raise FileNotFoundError(
                f'Output directory not found: {self.output_dir}'
            )
        
        print('file found')

        # # call plotters
        self.plotters = self._init_plotters()

        # TODO check which models are present
        # TODO initialise each plotter class
        # TODO call plot functions 
            # ? for now, call all functions in each class
            # ? eventually will have inputs to choose which plots should be called 

        # TODO classes 
        # class PlotOxygen
            # vo2m
        # class PlotWindkessel
            # tension
            # shear
            # resistance
            # compliance
        # class PlotTone
            # lambda
            # theta


    def _load_classes(self):
        classes = {}
        for model, (module_name, class_name) in self.PLOT_REGISTRY.items():
            try:
                classes[model] = getattr(import_module(module_name), class_name)
            except (ImportError, AttributeError) as e:
                print(f"[PlotOVA] skipping {model}: {e}")


        return classes

    def _init_plotters(self):
        classes = self._load_classes()
        plotters, unmatched = {}, []

        for entry in sorted(self.output_dir.iterdir()):
            for model, cls in classes.items():
                idx = cls.match(entry.name)
                if idx is not None:
                    plotters[f"{model}_{idx}"] = cls(
                        entry, idx, network=self.network, plot_dir=self.plot_dir)
                    break
            else:
                unmatched.append(entry.name)

        # case/, runtime.txt, wk_0_prop.txt, plots/ etc. land here; informational only
        print(f"[PlotOVA] {len(plotters)} plotters; ignored: {unmatched}")

        return plotters