# Six protected rows from one byte per column

[Experiment and reproduction](README.md) · [Original one-quarter theorem](../v11/field/geometry.md) · [Exact checks](check.py) · [Softmax extension](SOFTMAX.md)

The original theorem covers 32 independent two-choice costs. This extension allows **arbitrary interactions among all the decisions within a row**. It requires costs to add across rows. It gives a different sharp constant, $6/32=3/16$. The two constants concern different objectives.

## Statement

Arrange 32 rows of $k$ bits. A separate eight-bit index encodes each **column**. The same four binary quadratic polynomials on $\mathbb F_2^5$ are available in each column, with an arbitrary affine function added. The resulting words are

$$
\mathcal C_{\mathcal B}=\{(Q(x)+a\cdot x+b)_{x\in\mathbb F_2^5}: Q\in\mathcal B,\ a\in\mathbb F_2^5,\ b\in\mathbb F_2\}.
$$

Let $L(Y)=\sum_{i=1}^{32}\ell_i(Y_{i,:})$ for **any** finite real functions $\ell_i$ on $k$ bits. Write $L_0$ for the expectation when every bit is independent and fair, $L_*$ for the unrestricted minimum, and $L_{\mathcal B}$ for the best matrix with every column in the code. Then

$$
\boxed{\displaystyle
\max_{|\mathcal B|=4}\ \inf_{k\ge1,\ L_0>L_*}
\frac{L_0-L_{\mathcal B}}{L_0-L_*}
=\frac{3}{16}.}
$$

The infimum ranges over all lengths and all such sums of row losses. It need not be attained at a fixed finite length. When $L_0=L_*$ all choices tie. The same four quadratics as in the original result attain the maximum. A fixed $k$ or a narrower loss family can have a better constant.

### The constructive inequality

For any proposed target $Y^*$, even one obtained by a heuristic, the construction gives

$$
L_{\mathcal B}\le L_0-\max_{S\in\mathcal S}
\sum_{i\in S}\left(\mathbb E\ell_i(U_i)-\ell_i(Y^*_{i,:})\right)
\le \frac{13}{16}L_0+\frac{3}{16}L(Y^*).
$$

Here $\mathcal S$ is an explicit family of 96 six-row sets. Every chosen row can match its target **in every column simultaneously**. The other rows individually have the fair distribution before rounding is made deterministic. They need not be independent of one another. No support index is stored. The final data consist of one ordinary codeword index per column.

## Proof of the construction

Write $x=(u,v,t)$ with $u,v\in\mathbb F_4$, $t\in\mathbb F_2$, and use the basis $1,\omega$ with $\omega^2=\omega+1$. Use all four binary linear functionals $\lambda$ on $\mathbb F_4$ and take $Q_\lambda(x)=\lambda(uv)$. On the 16-point slice without $t$, the words are

$$
f(u,v)=\lambda(uv)+\alpha(u)+\mu(v)+b.
$$

1. **Six-point supports.** The affine subcode has weights 0, 8 and 16. With $\lambda\ne0$, the coefficient of $u$ vanishes for exactly one $v$, since multiplication by any nonzero field element is a bijection. Three rows contribute two ones each. The last contributes zero or four. Thus the other weights are 6 and 10, the dimension is seven, and the minimum nonzero weight is six. Each of the three nonzero $\lambda$ gives 16 weight-six words by pairing complements. There are 48 supports.

2. **Prescribe six arbitrary bits.** Let $S$ be the support of a weight-six word $f$. The kernel of restriction to $S$ contains $0$ and $1+f$. A third kernel word and its sum with $1+f$ would partition the other ten positions into two nonempty supports, each of size at least six. This is impossible. The kernel has dimension one, so all six-bit strings occur. The two equally likely extensions disagree at every point outside $S$ on that slice.

3. **Balance all 26 other positions.** Use either slice $t=t_0$. Lift either extension by adding a fair independent multiple of $t+t_0$. This gives four equally likely extensions for any target on $S$. Every position off $S$ is fair. Translations act transitively on each slice and preserve the family. Duplicating the 48 supports on the two slices gives 96 sets, each row occurring $96\cdot6/32=18$ times.

4. **Repeat independently over columns.** Choose a single $S$. Draw one of the four valid extensions independently for each column. Every row in $S$ equals its complete target. Each row outside $S$ is a sequence of independent fair bits, so its expected loss is exactly its original random baseline for any $\ell_i$. Add expectations, choose the best $S$, and compare it to the uniform average over all 96 sets. This proves both inequalities. Taking the free optimum as the target proves the lower bound.

For a deterministic result, at each column take the best of the four extensions under the conditional expectation of remaining loss. One choice is always at least as good as the average. Evaluating conditional expectations for arbitrary black-box functions can be expensive. Quadratic error and the exponential objective in the [softmax argument](SOFTMAX.md) admit efficient updates.

## Why a larger constant cannot hold for any four quadratic bases

The four polynomials need not form a linear space. Add the first quadratic to **every** allowed word. This is a rowwise bit relabeling, so arbitrary row costs, free optima and the uniform baseline are preserved. The relabeled words lie in the linear span of the six affine generators and three quadratic differences. Call its dimension $r\le9$. Every generator has degree at most two.

Let $g_x\in\mathbb F_2^r$ be the generator column at position $x$. Call a position set $J$ independent and closed if its columns are linearly independent and no other generator column belongs to their span. These are independent flats of the represented binary matroid.

**Lemma.** Such a set has size at most six.

* If $|J|\ge9$, independence and $r\le9$ force the full span, which contains all 32 columns.
* If $|J|=8$, the span has codimension at most one. In codimension zero closure is impossible. In codimension one membership is $f(x)=0$ for a polynomial of degree at most two. The sum over $J$ of every generator coordinate $g_j(x)$ is zero modulo two. Indeed, it is the sum over all 32 points of $(1+f(x))g_j(x)$, a polynomial of degree at most four. Each monomial omits a variable and hence occurs an even number of times. The eight columns sum to zero, contradicting independence.
* If $|J|=7$, membership in the span is cut out by at most two degree-two equations. The indicator is a product of at most two factors $1+f(x)$. Its degree is at most four, so the number of selected points is even. Closure would require exactly seven.

**An explicit family of adversarial losses.** For $k\ge32$, choose 32 independent targets $e_i$ in $\mathbb F_2^k$, and let $U$ be their span. Give row $i$ gain $+1$ at $e_i$, gain $-32$ on all other words of $U$, and zero elsewhere. Use minus gain as loss, adding a constant if nonnegative losses are desired.

Every admissible matrix in the linear span is a linear map applied to the columns $g_i$. The set of exact matches must be independent, since its images are different members of a basis. If it is not closed, another column maps to the span of those matched targets. It is in $U$ and cannot equal its own independent target. That row incurs the penalty $-32$. If it is closed, the lemma allows at most six exact matches. Either way the total gain is at most six.

The free gain is 32. The fair expected **total** gain is

$$
b_k=32\,[1-32(2^{32}-1)]\,2^{-k}.
$$

Thus the recovery fraction is at most $(6-b_k)/(32-b_k)$, tending to $6/32$ as $k$ grows. The bound holds for the larger linear span and therefore for the four original bases. Together with the lower bound this proves the sharp universal constant.

## The general connection

For any binary linear code with a nonzero generator column at each position, the sharp all-length constant for row losses equals

$$
\boxed{\displaystyle
\max_{\pi}\min_i\Pr_{J\sim\pi}(i\in J)
=\min_{w\ge0,\ \sum_i w_i=1}\ \max_{J\ {\rm independent\ flat}}\sum_{i\in J} w_i .}
$$

Here $\pi$ ranges over distributions on independent flats. Finite minimax gives equality. On a flat, any target can be interpolated. Outside it, some functional vanishes on the flat and flips that coordinate. Uniform extensions are therefore fair off the flat. Apply the previous construction to an optimal target, whose per-row gains are nonnegative. Conversely, use the same independent targets with gain $w_i$ for a match, penalty $-1$ for a different word in their span, and zero elsewhere. Nonclosed matched sets have total gain at most zero. The uniform baseline tends to zero with the number of columns, while the free gain is one. This proves the reverse inequality. A zero column can also be handled by assigning its forced bit an adverse cost, but the fair-baseline claim above assumes no zero columns.

## Scope and a counterexample

Costs may couple all input coordinates of one output, as in $\ell_i=\|X\Delta w_i\|_2^2$ with a dense input covariance. Holding the scale and two candidate levels per position fixed makes this a row loss. Nonlinear per-channel penalties also qualify. The grouping runs **across output channels**. The public v1.1.0 fast kernel groups neighboring inputs within a row. It does not implement this layout.

An unrestricted pair interaction within one coded column can destroy the guarantee. For the displayed construction, $s_{u,v,0}s_{u,v,1}$ is the same for all $(u,v)$ in every sign word. The gain $s_0s_{16}-s_4s_{20}$ has fair mean zero and unrestricted maximum two, yet is identically zero on every allowed word. Even a positive-semidefinite quadratic can give the same obstruction after adding a sufficiently large multiple of the identity to its loss matrix, which adds only a constant on signs.

This is a lower bound on available gain over fair choices. It gives no fixed percentage reduction in model KL, task loss, or energy. No claim of priority is made.
