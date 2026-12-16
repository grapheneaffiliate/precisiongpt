# How much of a fifth bit fits in one byte?

A sharp minimax result for four quadratic Walsh bases. This statement concerns 32 binary choices with additive costs, one scale and 256 possible joint patterns. The measured model comparison is separate.

For $Q$ a polynomial of degree at most two in five binary variables, define a family of 64 sign vectors $(-1)^{Q(x)+a\cdot x+b}$ indexed by a binary five-vector $a$ and a bit $b$. Use the unnormalized Walsh transform $H$. Over sets of four such polynomials, the result is

$$
\boxed{\max_{|\mathcal{B}|=4}\ \inf_{d\ne 0}
\frac{\max_{Q\in\mathcal{B}}\|H((-1)^Q\odot d)\|_\infty}{\|d\|_1}=\frac14 .}
$$

Here $d$ ranges over **all real** 32-vectors. Unweighted Hamming distance considers only signs. Allowing real costs changes the question.

## Why it matters

Let $d_i=e_i^+-e_i^-$ be the loss difference between two scalar choices, after minimizing any freely selectable levels within each choice. Set $L_0=\sum_i(e_i^++e_i^-)/2$. Independent signs give $L_{\rm free}=L_0-\|d\|_1/2$. Substituting a shared sign pattern and optimizing the sign bit gives the numerator of the displayed formula as twice the improvement over $L_0$. With the maximizing design,

$$L_{\rm code}\le L_0-\tfrac18\|d\|_1=\tfrac34 L_0+\tfrac14 L_{\rm free}.$$

This recovers at least one quarter of the improvement available from independent offsets, measured from the average of the two losses. It does not guarantee 25% lower KL, energy, weight error or error relative to a tuned uniform quantizer.

## Upper bound for any design

There are $2^{10}=1024$ alternating polar forms in five dimensions over $\mathbb F_2$. Exactly 155 have rank two. Each is the product $u\wedge v$ of two independent linear forms, determined by their span, and there are $31\cdot30/6=155$ such spans. Including rank zero gives 156 bad forms. For any four prescribed forms, at most $4\cdot156$ common shifts make one of them bad. A common shift exists that makes all four rank four. In fact this argument works through six.

Choose $d$ as the signs of a quadratic realizing that shift. A rank-four quadratic $f$ has Walsh magnitudes 0 or 8. Square its signed sum against a linear character, put $y=x+h$ in the double sum and sum first over $x$. The only surviving shifts $h$ are the two elements of the radical. The square is either 0 or 64. Every transformed peak is therefore 8, while $\|d\|_1=32$.

A separate check in upper.py finds an obstruction supported on just 16 positions. Translate the first quadratic away and change coordinates to one of the three canonical alternating forms for the second. For all $3\cdot1024^2$ remaining cases it finds a 4-dimensional subspace and a quadratic shift making all four restricted forms bent. Direct Walsh sums there have magnitude 4, giving the same ratio. This check is optional.

## Matching lower bound for the selected design

Index positions by $(u,v,t)\in\mathbb F_4^2\times\mathbb F_2$ with $\mathbb F_4=\mathbb F_2[z]/(z^2+z+1)$. Write the two polynomial-basis coordinates of $uv$ as $[uv]$. Use the four functions $Q_\beta=\beta\cdot[uv]$ for binary two-vectors $\beta$.

On the 16 positions $(u,v)$ let $A$ contain the 128 signed Walsh rows from these four quadratics. Define $P=\{h:Ah\le\mathbf1\}$ and $F(S)=\max_{h\in P}\sum_{i\in S}|h_i|$. Split $d=(a,b)$ by $t$. The transformed peak constraint is equivalent to $h=a+b\in P$ and $k=a-b\in P$. Since $(|x+y|+|x-y|)/2=\max(|x|,|y|)$, the largest possible $\|d\|_1$ with peak at most one is

$$\max_{S\subseteq[16]}\big[F(S)+F(S^c)\big]=4.$$

To see the reduction, assign each coordinate to whichever of $|h_i|,|k_i|$ is larger, and then maximize separately. Conversely any pair of maximizers gives a feasible $d$ attaining at least that sum.

The equality to 4 is a finite computer-assisted proof. The replay exhausts all 65,536 subsets, reducing them to 72 classes under explicitly checked permutations preserving $A$. For each representative, the signs of the linear objective on $S$ are exhausted modulo multiplication by rows of $A$. The rows form a group, so multiplication is a symmetry of $P$. The program checks **1,413** signed objectives. Every one has a primal and dual witness with a common positive integer denominator $D$.

$$A x\le D\mathbf1,\qquad y\ge0,\qquad A^\top y=Dv,\qquad v^\top x=\mathbf1^\top y.$$

The objective vector $v$ has the chosen signs on $S$ and zeros elsewhere. Weak duality proves the exact value $v^\top x/D$. The largest complementary sum is 4. An explicit tight example is $d_x=(-1)^{x_0x_4+x_2x_3}$ with the first two bits encoding $u$. Direct substitution gives peak 8. No numerical solver or tolerance is needed to verify the lower bound.

~~~sh
python cover.py
python upper.py
~~~

The first check uses only the Python standard library. The second requires NumPy. SciPy is needed only to propose replacement witnesses via the optional --build flag. Preserve the originals. The quantitative guarantee is specific to the class and objective displayed here. Walsh correlation, decoding affine Boolean functions, quadratic Boolean functions and linear programming duality are classical. The sharp weighted comparison for this specific class is the candidate contribution. Priority remains open.
