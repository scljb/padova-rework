from lib.plot.base_plotter import BasePlotter


class PlotArtery(BasePlotter):

    def area(self, **kw):
        m = self.model
        return self.plot(m.t, m.A, "Time [s]", "Area [cm²]",
                          title="Cross-sectional area", **kw)

    def velocity(self, **kw):
        m = self.model
        return self.plot(m.t, m.u, "Time [s]", "Velocity [cm/s]",
                          title="Velocity", **kw)

    def pressure(self, **kw):
        m = self.model
        return self.plot(m.t, m.p, "Time [s]", "Pressure [mmHg]",
                          title="Pressure", **kw)

    def flow(self, **kw):
        m = self.model
        return self.plot(m.t, m.q, "Time [s]", "Flow [mL/s]",
                          title="Flow", **kw)
