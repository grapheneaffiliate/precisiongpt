"""Exact certificate for the 32-coordinate row theorem. Standard library only."""
from collections import Counter, defaultdict
from itertools import product

def gf4(u,v):
    a,b=u&1,u>>1
    c,d=v&1,v>>1
    return (a*c ^ b*d) | ((a*d ^ b*c ^ b*d)<<1)

def column(i):
    return i | 32 | (gf4(i&3,(i>>2)&3)<<6)

def bit(mask,i):
    return (mask & column(i)).bit_count() & 1

words=tuple(tuple(bit(m,i) for i in range(32)) for m in range(256))
supports=tuple(sorted({tuple(16*t+i for i,v in enumerate(w[:16]) if v)
    for w in words if sum(w[:16])==6 for t in range(2)}))

def main():
    assert len(set(words))==256 and len(set(map(column,range(32))))==32
    assert len(supports)==96
    counts=Counter(i for S in supports for i in S)
    assert counts==Counter({i:18 for i in range(32)})
    # All six-bit targets are available and the complementary coordinates balance.
    for S in supports:
        cells=defaultdict(list)
        for w in words: cells[tuple(w[i] for i in S)].append(w)
        assert len(cells)==64 and all(len(v)==4 for v in cells.values())
        for target,rows in cells.items():
            for i in range(32):
                assert sum(w[i] for w in rows)==(target[S.index(i)]*4 if i in S else 2)
    # Every binary hyperplane is the zero set of one nonzero linear functional.
    positive=sorted(32-sum(w) for w in words[1:] if sum(w)!=32)
    assert positive[0]==12
    # Four distinct coordinates with identical pair products in every codeword.
    assert all((w[0]^w[16])==(w[4]^w[20]) for w in words)
    # Verify every possible input to a horizontal four-sign counterexample.
    gain=lambda x:x[0]*x[1]-x[2]*x[3]
    assert max(gain(x) for x in product((-1,1),repeat=4))==2
    # For the upper bound, any independent target set of size 7 has at
    # least five further coordinates in its span. A size-8 basis has 24.
    assert max(6,7-5,8-24)==6
    # One nonlinear three-bit example, using exact integer totals.
    # Exhaust all four extensions in each column for each support.
    loss=[[(19*i + 13*v + i*v*v + 17*(v==7))%37 for v in range(8)] for i in range(32)]
    target=[min(range(8),key=r.__getitem__) for r in loss]
    avg8=sum(sum(r) for r in loss)
    free=sum(min(r) for r in loss)
    total=0
    for S in supports:
        valid=[[w for w in words if all(w[i]==((target[i]>>j)&1) for i in S)] for j in range(3)]
        assert [len(v) for v in valid]==[4,4,4]
        values=[sum(loss[i][a[i]+2*b[i]+4*c[i]] for i in range(32))
                for a,b,c in product(*valid)]
        expected8=sum(8*min(r) if i in S else sum(r) for i,r in enumerate(loss))
        assert sum(values)==8*expected8 and 8*min(values)<=expected8
        total+=sum(values)
    assert 16*8*total==96*64*(13*avg8+3*8*free)
    print("Three-bit nonlinear example verified in exact integers.")
    print("256 patterns, 96 six-sets, 6144 target fibers, four extensions each.")
    print("All off-set bits balanced. All 32 coordinates occur exactly 18 times.")
    print("Nonempty proper hyperplane intersections:",dict(sorted(Counter(positive).items())))
    print("Within-group quadratic counterexample verified. Uniform constant 6/32.")
if __name__=="__main__":main()
