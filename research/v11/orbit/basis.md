# A finite rate bound for storing all the probabilities

Let a positive probability vector $p$ have $n$ entries. Give the decoder the entire multiset of probabilities. Hide only which value goes with each token ID, by choosing a uniform permutation $\Pi$ of its labeled entries. Evaluate the expected forward KL from the permuted source to any decoded distribution $Q$. Identical values may occur.

Write $d(x,y)=x\ln(x/y)-x+y$ and use natural logs. Pick any $\lambda>0$ and $0<v_j<1$ satisfying

$$\sup_{y>0} \sum_{j=1}^n v_j \exp(-\lambda d(p_j,y)) \le 1.$$

If a message achieves expected divergence at most $D$, its expected bit length under a prefix-free or fixed-length code obeys

$$ B \ln 2 \ge \ln(n!) - \lambda D + \sum_j \left(1+\frac{\ln v_j}{1-v_j}\right). $$

**Proof.** Fix a decoder output $q$ and write $w_{ij}=v_j \exp(-\lambda d(p_j,q_i))$. Assume finite expected KL, so outputs have positive entries almost surely. Reveal the hidden assignments in an independent uniform random order of the positions. Conditional on the assignments already revealed, the next assignment has some distribution on the unused columns $U$. Its entropy plus its expected log weight is at most $\ln\sum_{j\in U} w_{ij}$ by Gibbs' inequality.

Assign independent uniform priorities in $[0,1]$ and reveal the largest priorities first. Conditional on the entire permutation, the output and the priority $t$ at row $i$, its assigned column $j$ is still available. Every other column is still available with probability $t$. Jensen's inequality bounds the expected log sum above by

$$ \ln(w_{ij}+t\textstyle\sum_{k\ne j}w_{ik})\le \ln(v_j+t(1-v_j)). $$

Integrating over $t$ gives $-1-v_j\ln(v_j)/(1-v_j)$. Sum over rows. Each column appears exactly once. The conditional entropy terms sum to $H(\Pi\mid Q)$ by the chain rule, and the total generalized divergence is the forward KL because both distributions have unit mass. Subtracting from $\ln(n!)$ gives the stated lower bound on mutual information. Data processing and the entropy bound for prefix codes give the length result. Independent common randomness is allowed by conditioning on it. A randomized decoder cannot improve this inequality.

**Interpretation.** This is a finite rate-distortion problem with no independence assumption on positions. It is a conditional comparison at each fixed histogram. A known labeling could be memorized. A prompt, a predictive dictionary correlated with the assignment, or a single reusable permutation across many contexts changes the problem. It cannot be used as an unconditional lower bound on compressing ordinary model outputs.

**Checking the continuum.** For $x_j=\sqrt{\lambda p_j}$, let $F(t)=\sum_j v_j e^{-d(x_j^2,t^2)}$. A positive maximum at $t_*$ has weighted mean of $x_j^2$ equal to $t_*^2$, using the summands there as normalized weights. Jensen's inequality yields $F(s)\ge F(t_*)e^{-d(t_*^2,s^2)}$. On the grid $s=k/16$, $k\ge1$, there is always a node with $d(t_*^2,s^2)\le 1/256$. For $0<t_*<1/16$ choose the first node. Otherwise take a nearest node, use $|t_*-s|\le1/32$ and $t_*/s\le1.5$, and integrate the second derivative of $z\ln z$. Thus bounding all node sums by $1-1/256$ is sufficient. The code charges the omitted tails separately and verifies every sum with integers.

The proof builds on the entropy method of [Radhakrishnan (1997)](https://doi.org/10.1006/jcta.1996.2727) for permanents, and the ordinary variational inequality for entropy. Ordered exposures, scalar prices and square-root coordinates are established ideas. The proposed contribution is the explicit column-sensitive rate bound combined with a finite integer certificate for normalized prediction records. Priority has not been established.
