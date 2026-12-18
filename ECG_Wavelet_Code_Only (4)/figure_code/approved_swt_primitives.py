"""Approved pure SWT primitives, extracted unchanged from archived source; no data I/O."""
import numpy as np
import pywt
N=4000
P=4032
levels=[6,6,5,4,3,2,1]

def masks():
    out = []
    for level in levels:
        lo = -3 * (2 ** level - 1)
        hi = 4 * (2 ** level - 1)
        j = np.arange(P)
        out.append((j + lo >= 100) & (j + hi < 3900))
    return out

def swt(x):
    return pywt.swt(x, 'db4', level=6, norm=True, trim_approx=True, axis=0)

def inverse(c):
    return pywt.iswt(c, 'db4', norm=True, axis=0)
