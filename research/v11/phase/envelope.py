"""Rational bounds for all common thresholds, given an actual grid.

Compute the variance of each possible weighted rounding factor. No logs
are evaluated in the variance test. All decisions use integer arithmetic.
"""
from fractions import Fraction as F
from martingale import Q,span,S

def checked(ok):
    if not ok:raise ArithmeticError('Invalid bound')

def width(levels):
    u,v=1,1
    for a,b in zip(levels,levels[1:]):
        checked(a>=b>0)
        if u*b<a*v:u,v=a,b
    return u,v

def per_group(weights,z):
    """For r_i=v_i/(Q*w_i/max w), both KL directions are at most
    Var_w(r)/(2*min(r)^2). Return the smallest verified common upper bound.
    """
    peak=max(weights)
    total=sum(weights)
    u,v=width(z)
    checked(z[0]==Q and z[-1]*peak<=Q*min(weights))
    if peak==min(weights):return F(0),0
    checked(u>v and all(x>y for x,y in zip(z,z[1:])))
    power=total.bit_length()
    step=1<<power
    negative=[-t*peak for t in z]
    from bisect import bisect_right
    A=B=0
    events=[]
    for w in weights:
        a=Q*w
        k=bisect_right(negative,-a)-1
        high=z[k]
        low=z[k+1]if high*peak>a else high
        checked(low*peak<=a<=high*peak)
        # At threshold zero the high choice is active. A switch to low
        # occurs at (a-low*peak)/((high-low)*peak).
        A+=high
        c=(high*high*step+w-1)//w
        B+=c
        if high!=low:
            m=a-low*peak
            n=(high-low)*peak
            checked(0<m<n)
            events.append(((m<<72)//n,m,n,high-low,c-(low*low*step+w-1)//w))
    events.sort()
    # The 72-bit bins accelerate sorting only. Resolve every bin containing
    # multiple events by exact rational comparison.
    i=0
    while i<len(events):
        j=i+1
        while j<len(events)and events[j][0]==events[i][0]:j+=1
        if j>i+1:
            events[i:j]=sorted(events[i:j],key=lambda item:F(item[1],item[2]))
        i=j
    largest=total*B-step*A*A
    prevU,prevV=0,1
    for key,m,n,dx,dy in events:
        checked(prevU*n<=m*prevV)
        prevU,prevV=m,n
        A-=dx;B-=dy
        largest=max(largest,total*B-step*A*A)
    checked(largest>=0)
    var=F(largest*peak*peak*u*u,2*step*Q*Q*total*total*v*v)
    crude=F(span(z)**2,8*S*S)
    return min(var,crude),len(events)

def for_all(groups,levels):
    """Forward and reverse upper bound, with normal binary64 mass rounding."""
    checked(len(groups)==len(levels)and len(groups)>0)
    Y=sum(map(sum,groups))
    cost=F(0)
    cuts=0
    for w,z in zip(groups,levels):
        value,n=per_group(w,z)
        cost+=sum(w)*value
        cuts+=n
    return F(1,1<<100)+(1+F(1,1<<50))*cost/Y,cuts

