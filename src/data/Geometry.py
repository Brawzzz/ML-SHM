#============================================================================================================================#
#---------------------------------------------------------- IMPORT ----------------------------------------------------------#
#============================================================================================================================#
import numpy as np

from dataclasses import dataclass, field


#============================================================================================================================#
#---------------------------------------------------------- CLASS -----------------------------------------------------------#
#============================================================================================================================#
@dataclass
class Geometry:

    """
    Geometry of a monitored plate : needed by every localization method.

    Attributes
    ----------
    size        : (tuple) plate dimensions (width, height) in mm
    transducers : (dict) {transducer id : (x, y)} in mm -- ids as in the dataset documentation (T1 = 1)
    pairs       : (list[tuple]) (actuator id, sensor id) of each channel of GWDataset.X, in the same order
                  e.g. channel 0 of X is the path T1 -> T2 : pairs[0] = (1, 2)
    """

    #---------------------------------------------
    size        : tuple
    transducers : dict
    pairs       : list = field(default_factory=list)

    #================================================================================#
    @property
    def scale(self) -> float:

        """
        Normalization length of the localization error (largest plate dimension)
        """

        return float(max(self.size))

    #================================================================================#
    def channel_of(self, actuator: int, sensor: int, reciprocal: bool = True) -> int | None:

        """
        Channel index of the path actuator -> sensor (or sensor -> actuator if reciprocal), None if absent
        """

        #---------------------------------------------
        pairs = [tuple(int(t) for t in p) for p in self.pairs]

        if (actuator, sensor) in pairs:
            return pairs.index((actuator, sensor))

        if reciprocal and (sensor, actuator) in pairs:
            return pairs.index((sensor, actuator))

        return None

    #================================================================================#
    def select(self, channels) -> "Geometry":

        """
        Geometry restricted to some channels of X (same order as `channels`)
        """

        #---------------------------------------------
        channels = np.atleast_1d(channels).astype(int)

        return Geometry(size=self.size, transducers=self.transducers, pairs=[self.pairs[c] for c in channels])

    #================================================================================#
    def path_coords(self) -> tuple[np.ndarray, np.ndarray]:

        """
        Coordinates of the actuator and of the sensor of each channel -- 2 arrays of shape (P, 2)
        """

        #---------------------------------------------
        actuators = np.array([self.transducers[int(a)] for (a, _) in self.pairs], dtype=float)
        sensors   = np.array([self.transducers[int(s)] for (_, s) in self.pairs], dtype=float)

        return (actuators, sensors)
