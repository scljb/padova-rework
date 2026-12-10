import numpy as np

class MovingAverage:
    '''Sliding-window mean over the last k samples (truncated at the start).'''

    def __init__(self, k, shape):
        self.k   = k          # sample size
        self.buf = np.zeros((k,) + tuple(shape))
        self.sum = np.zeros(shape)
        self.idx = 0          # next write position
        self.n   = 0          # samples currently in stored (<= k)


    def push(self, x):
        '''
        Add a new value to the averaging window. If the window is full (n==k), remove the first value.
        '''

        # check current sample length, n, against maximum sample window, k
        if self.n == self.k:
            # adjust sum of sample window to remove first value
            self.sum -= self.buf[self.idx]
        else:
            self.n += 1

        # add new value to the sum
        self.buf[self.idx] = x
        self.sum += x
        self.idx = (self.idx + 1) % self.k


    @property
    def mean(self):
        '''
        Returns the mean value in the window. 
        
            currently uses n (the number of samples)
        # ! should use the number of samples within a window of a number of heart cycles (i.e. for 60bpm, 1 second / dt and for 120 bpm, 2 ) 
        '''
        return self.sum / self.n


    def mean_exact(self):
        '''
        Removes round-off drift from the running sum
        '''
        return (
            self.buf[:self.n].mean(axis=0) 
            if self.n < self.k 
            else self.buf.mean(axis=0)
        )