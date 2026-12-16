"""Prove a storage lower bound for a uniformly random relabeling.

Supply a probability vector and the PGR4 record made from it. The source is
a fixed list of values assigned uniformly at random to token positions.
There is no lower bound here for a fixed known label assignment.
"""
from pathlib import Path
import numpy as np
import argparse,hashlib,json,sys
import widen
from converse import prepare,certify,require,price_bound,ALPHA_NUM,ALPHA_DEN,SCALE,LN2,GUARD
from rootgrid import ROOT
sys.path.insert(0,str(ROOT.parent/'norm'))
from cli import loadp

def digest(raw):return hashlib.sha256(raw).hexdigest()

def budget_slice(raw_info,n,length,slack):
    """Conservative line below possible expected KL and a one-event limit."""
    def factor(bits):
        # raw_info is the unclipped lower endpoint of (A-lambda*D)*2^88.
        numerator=ALPHA_NUM*n*SCALE+ALPHA_DEN*(raw_info-bits*(LN2+GUARD))
        return max(0,numerator*10**8//(ALPHA_NUM*n*SCALE))
    mean=factor(length)
    threshold=factor(length+slack)
    return dict(total_budget_bits=length,
        expected_kl_multiplier_floor_1e8=mean,
        expected_kl_multiplier_floor=mean/1e8,
        tail_bits=slack,
        joint_kl_multiplier_threshold_1e8=threshold if threshold else None,
        joint_kl_multiplier_threshold=threshold/1e8 if threshold else None,
        denominator='Exact packet KL upper endpoint. All integer multipliers are scaled by 100000000.',
        condition='Mean bound if expected length <= budget. Probability of both length <= budget and loss <= threshold * endpoint is at most 2^(-tail_bits). A null threshold gives no claim.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('record',type=Path)
    what=parser.add_mutually_exclusive_group()
    what.add_argument('--write',type=Path,help='Write a new proof for offline checks')
    what.add_argument('--proof',type=Path,help='Check a saved proof using only NumPy')
    parser.add_argument('--budget-bits',type=int,help='Total bits, including metadata. Default 7 times the number of entries.')
    parser.add_argument('--tail-bits',type=int,default=20,help='Tail probability exponent. Default 20.')
    opts=parser.parse_args()
    if not __debug__:parser.error('Run with Python assertions enabled')
    if opts.tail_bits<1 or (opts.budget_bits is not None and opts.budget_bits<0):
        parser.error('Use nonnegative total bits and a positive tail exponent')
    p=loadp(opts.source)
    require(opts.record.stat().st_size==len(p)+16,'Record size mismatch')
    packet=opts.record.read_bytes()
    require(packet[:4]==b'PGR4','The rate test requires PGR4')
    src=digest(p.astype('<f8').tobytes())
    record=digest(packet)
    a=prepare(p,packet)
    if opts.proof:
        with np.load(opts.proof,allow_pickle=False)as data:
            require(data['source'].item()==src and data['record'].item()==record,'Digest mismatch')
            units=data['weights']
            require(units.dtype==np.uint32 and units.shape==a[0].shape,'Invalid weight array')
            units=units.astype(np.int64)
    else:
        try:
            from weights import proposal
            units=proposal(a)
        except ImportError as e:
            raise ValueError('Generating proof weights requires SciPy. A saved proof needs only NumPy.')from e
    result=certify(a,units)
    if opts.write:
        with opts.write.open('xb')as f:
            np.savez_compressed(f,source=src,record=record,weights=units.astype('<u4'))
    gap_num=8*len(packet)*10**8-result['rate_floor8']*len(p)
    require(gap_num>=0)
    length=7*len(p) if opts.budget_bits is None else opts.budget_bits
    line=budget_slice(price_bound(a[1],units),len(p),length,opts.tail_bits)
    print(json.dumps(dict(
        comparison=line,
        assumption='Uniform relabeling of this exact list. Decoder has no assignment information for free.',
        metric='Forward KL, exact rational PGR4, expected over the random labeling',
        source_sha256=src,packet_sha256=record,n=len(p),bytes=len(packet),
        kl_lower_numerator=result['kl_floor'],kl_upper_numerator=result['kl_ceiling'],
        kl_denominator=result['den'],kl_approximation=result['kl_ceiling']/result['den'],
        actual_bits_per_entry=8*len(packet)/len(p),
        lower_bits_per_entry=result['rate_floor8']/10**8,
        gap_upper_bits_per_entry=((gap_num+len(p)-1)//len(p))/10**8,
        kernel_bins=result['bins'],scope='Fixed length or prefix-free coding with independent randomness, at this KL target.'),
        indent=2,allow_nan=False))
if __name__=='__main__':
    try:main()
    except (ValueError,ArithmeticError,OSError,KeyError)as exc:raise SystemExit(str(exc))
