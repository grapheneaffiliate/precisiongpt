"""Finite bounds on the worst discrepancy between two coding problems.

Only the Python standard library is needed. Distortion is a rational total
forward KL target in nats. The upper bound applies to every positive p with
n entries. The lower bound is for the worst p, constructed in note 08.
Neither number predicts the discrepancy of a particular neural network.
"""
from fractions import Fraction as F
import argparse
import json


def need(test, message):
    if not test:
        raise ValueError(message)


def root3(x):
    """Floor of the real cube root, using exact rational comparisons."""
    need(x >= 0, 'nonnegative input required')
    x = int(x)
    lo, hi = 0, 1 << ((x.bit_length()+2)//3)
    while hi-lo > 1:
        j = (lo+hi)//2
        if j**3 <= x:
            lo = j
        else:
            hi = j
    return lo


def bounds(n, D):
    D = F(D)
    need(isinstance(n,int) and n>=2**15 and 0<D<=F(1,100),
         'Use n >= 32768 and total KL in (0, 1/100] nats.')
    r = F(n)/D
    k = root3(r)
    m = min(n//4,k//16)
    s = n-m
    # Explicit controls for the lower construction.
    need(m >= 9 and 4*s >= 3*n and n < 41*(m+1)**3, 'count')
    need(F(s)*(F(1,18)/D-2) > 100*m**3, 'tail has insufficient mass')
    need((16*m)**3 <= r and (4*m<=n), 'too many rare symbols')
    # Price c_s is at least 1/18. Unit label law has floor(s/2) copies of 2.
    # All logs here are dealt with entirely by rational inequalities.
    # log(.9) >= -1/9, log(n/s) <= 1/3, losses <= 2, log(2)<.7
    witness = F(8*m,9)-F(1,3)-2-F(7,10)
    need(witness >= F(m,2), 'witness below simple bound')
    # log n < .7*bit_length(n), sqrt(e)<5/3 and
    # 3*(8*e*log(6))^(1/3)<21/2.
    ln = F(7*n.bit_length(),10)
    cap = min(F(n),1+F(5,3)*ln+F(21,2)*(k+1))
    need(5*ln <= cap, 'prefix allowance')
    need(cap <= 12*min(n,k), 'simple upper bound')
    # Convert lower and upper in nats to bits by using .69 < ln(2) < .7.
    lo = int(witness*10**8/F(7,10)/n)
    hi = -int((-cap*10**8/F(69,100))//n)
    return dict(n=n, target_nats=str(D), large_entries=m, body=s,
                worst_gap_lower_nats=str(witness), worst_gap_upper_nats=str(cap),
                worst_gap_lower_bits_per_entry_rounded_down=lo/10**8,
                worst_gap_upper_bits_per_entry_rounded_up=hi/10**8,
                scope='Worst positive list, fixed multiset versus independent draws. Not a prediction for a given list.')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('n',type=int)
    a.add_argument('D',type=F,help='Decimal or fractional total KL target')
    args=a.parse_args()
    try:print(json.dumps(bounds(args.n,args.D),indent=2))
    except ValueError as e:raise SystemExit(str(e))
