"""Arithmetic-only extension for the frozen verifier. See amendment.md.

Import before any frozen file that imports converse.blocks. Ordinary inputs
still use exactly that implementation. Above its bound we use Python
integers for the same fraction before the final index conversion.
"""
from pathlib import Path
import runpy
import sys
import numpy as np
import converse as cv

OLD = 1 << 35
NEW = 1 << 61
ORIGINAL = cv.blocks
cv.require(cv.BOUND == OLD and cv.BINS**2 == cv.MESH * 256)


def extended(bins, grid):
    cv.require(0 <= int(bins.min()) <= int(bins.max()) <= NEW)
    cv.require(np.all(bins[1:] >= bins[:-1]))
    if bins[-1] <= OLD:
        yield from ORIGINAL(bins, grid)
        return
    origin, compressed, span, dim = grid
    first = int(np.searchsorted(bins, OLD, side='right'))
    if first:
        for s, idx, mat in ORIGINAL(bins[:first], (origin[:first], compressed[:first], span, dim)):
            yield slice(s.start, min(first, s.stop)), idx, mat
    lut = cv.lookup()
    high = len(lut)-1
    for i in range(first, len(bins), cv.CHUNK):
        seg = slice(i, i+cv.CHUNK)
        def indices(a):
            base = a // cv.STRIDE
            for j in range(base-cv.RADIUS, base+cv.RADIUS+1):
                y = j * cv.STRIDE
                g = max(0, a-y, y-a-1)
                yield min(high, (g*g*(4*a+2*y)) // (256*(a+2*y)))
        ix = np.asarray([list(indices(int(a))) for a in bins[seg]], dtype=np.int64)
        yield seg, compressed[seg, None]+span, lut[ix]


cv.BOUND = NEW
cv.blocks = extended


def check():
    from random import Random
    rng = Random(119302)
    small = [0, 1, 64, 65, OLD-1, OLD] + [rng.randrange(OLD) for _ in range(301)]
    big = [OLD+1, OLD+2, NEW-1, NEW] + [rng.randrange(OLD, NEW) for _ in range(503)]
    count = [0,0]
    for values in (small, small+big, big):
        bins = np.asarray(sorted(set(values)), np.int64)
        grid = cv.map_grid(bins)
        hits = np.zeros(len(bins), np.int64)
        lut = cv.lookup()
        for s, idx, matrix in extended(bins, grid):
            hits[s] += 1
            assert np.array_equal(idx, grid[1][s,None]+grid[2])
            for a,row in zip(map(int,bins[s]),matrix):
                for j,value in enumerate(row):
                    b = (a//cv.STRIDE + j - cv.RADIUS)*cv.STRIDE
                    if b<=0:
                        assert int(value) == 0
                    else:
                        g = max(0,a-b,b-a-1)
                        t = (cv.MESH*g*g*((a+2*b)+3*a))//(cv.BINS**2*(a+2*b))
                        assert int(value) == int(lut[min(t,len(lut)-1)])
                    count[int(a>OLD)] += 1
        assert (hits==1).all()
    print('Kernel entries checked below and above the original range', *count)


if __name__ == '__main__':
    assert __debug__
    action = sys.argv.pop(1)
    if action == 'check':
        check()
    else:
        cv.require(action in ('experiment.py','results.py','selfcheck.py'))
        path = Path(__file__).resolve().parent/action
        sys.argv[0] = str(path)
        runpy.run_path(str(path), run_name='__main__')

