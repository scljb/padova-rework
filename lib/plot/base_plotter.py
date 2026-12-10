
import matplotlib.pyplot as plt


class BasePlotter:
    """Shared formatting for every model's plotter."""

    STYLE = {
        "figure.figsize": (8, 5),
        "font.size": 12,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2,
        "legend.frameon": False,
    }

    def __init__(self, model):
        self.model = model


    def plot(
            self, x, ys, 
            xlabel, ylabel, title=None, labels=None, 
            ax=None, save_path=None, **line_kwargs
        ):
        '''
        Create a plot with the shared format.

        x      : 1D array
        ys     : a 1D array, or a list of 1D arrays for multiple lines
        labels : legend labels, one per line in ys
        ax     : pass an existing axes to overlay/compare on the same plot
        
        '''

        if not isinstance(ys, (list, tuple)):
            ys = [ys]
        labels = labels or [None] * len(ys)

        with plt.rc_context(self.STYLE):

            if ax is None:
                fig, ax = plt.subplots()
            else:
                fig = ax.figure

            for y, label in zip(ys, labels):
                ax.plot(x, y, label=label, **line_kwargs)

            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            if title: ax.set_title(title)
            if any(labels): ax.legend()

            fig.tight_layout()
            if save_path:
                fig.savefig(save_path, dpi=300)

        return fig, ax