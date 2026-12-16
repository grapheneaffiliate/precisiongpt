# The sharp one-quarter bound

[Full proof as a JPEG](../../../docs/PrecisionGPT-Full-Proof.jpg) · [Original integer proof](theorem.md) · [Optional geometry checks](geometry.py) · [Model experiment](../../../docs/packed/field.pdf)

This direct proof uses the geometry of 16 points. It applies to every real cost vector. It requires no enumeration, optimization software or numerical tolerance.

## Statement

Let $V=\mathbb F_2^5$. Write $H_{a,x}=(-1)^{a\cdot x}$ for the unnormalized Walsh matrix on $V$. For a set $\mathcal B$ of four binary polynomials of degree at most two, define the largest correlation

$$
M_{\mathcal B}(d)
=\max_{Q\in\mathcal B,\ a\in V}
\left|\sum_{x\in V}(-1)^{Q(x)+a\cdot x}d_x\right|.
$$

**Theorem.** For four such modulations, the optimal worst-case fraction is

$$
\boxed{\displaystyle
\max_{|\mathcal B|=4}\ \inf_{0\ne d\in\mathbb R^{32}}
\frac{M_{\mathcal B}(d)}{\lVert d\rVert_1}=\frac14 .
}
$$

In particular, write $x=(u,v,t)$ in $\mathbb F_4^2\times\mathbb F_2$ using the basis $1,\omega$ with $\omega^2+\omega+1=0$. Take all four $\mathbb F_2$-linear functionals $\lambda:\mathbb F_4\to\mathbb F_2$. The four functions $Q_\lambda(u,v,t)=\lambda(uv)$ attain the maximum.

### Interpretation

Fix the scale of a group of 32 weights. Each position $x$ has two local losses $e_x^+$ and $e_x^-$, after any independently selectable levels have been optimized. Let $d_x=e_x^+-e_x^-$ and let $L_{\rm avg}=\frac12\sum_x(e_x^++e_x^-)$. The total cost of choosing signs $\sigma_x$ is $L_{\rm avg}+\sigma^\top d/2$. The one-byte index specifies two bits for the quadratic, five for the Walsh character $a$ and one global sign bit $b$. Minimizing over patterns $(-1)^{Q(x)+a\cdot x+b}$ replaces the signed sum by $-M_{\mathcal B}(d)$. Independent choices instead give $-\lVert d\rVert_1$. Thus for the displayed construction

$$
L_{\rm code}=L_{\rm avg}-\tfrac12 M_{\mathcal B}(d)
\le \tfrac34 L_{\rm avg}+\tfrac14 L_{\rm free},
\qquad L_{\rm free}=L_{\rm avg}-\tfrac12\lVert d\rVert_1 .
$$

When $d=0$, all patterns tie. The quarter applies to the **available gain over fair random choices** for additive costs at the same scale. It does not give a percentage reduction in model KL, energy, or loss against a tuned uniform quantizer. The upper bound concerns four quadratic Walsh bases. An unrestricted menu of 256 arbitrary patterns is a different class.

## 1. A ceiling for every choice of quadratics

The polar form $B_f(x,y)=f(x+y)+f(x)+f(y)+f(0)$ is alternating. All $2^{10}=1,024$ alternating forms are realized by choosing the ten mixed quadratic coefficients. A nonzero alternating form splits off a nonsingular plane and its orthogonal complement, so the ranks in dimension five are 0, 2 and 4.

Each rank-two form is $u(x)v(y)+v(x)u(y)$ for two independent linear forms $u,v$. Its image in the dual space determines their span. Conversely, any ordered basis of that span gives the same form because every invertible binary two-by-two matrix has determinant one. This yields $31\cdot30/6=155$ forms. Including rank zero gives 156 forms below rank four.

For each fixed $Q$, there are just 156 choices of $B_q$ for which $B_q+B_Q$ has rank below four. Since $4\cdot156<1,024$, some common quadratic shift $q$ gives rank four for every $f=q+Q$. Set $d_x=(-1)^{q(x)}$. Squaring a Walsh sum, writing $y=x+h$ and summing over $x$ kills every term for which $B_f(x,h)$ is a nonzero character of $x$. Therefore

$$
\left|\sum_x(-1)^{f(x)+a\cdot x}\right|^2
=32\sum_{h\in\ker B_f}(-1)^{f(h)+f(0)+a\cdot h}.
$$

The radical has two elements, so the right side is at most 64. All four peaks are at most 8, while $\lVert d\rVert_1=32$. This proves the upper bound.

## 2. Reduce the construction to two masses on 16 points

Use the four $Q_\lambda$ in the statement. Let $P=\mathbb F_4^2$. For nonzero $d$, homogeneity and invertibility of the Walsh matrix allow us to normalize $M_{\mathcal B}(d)=1$. Split the 32 real numbers by $t$ into two vectors $a_0,a_1$ on $P$. The character in $t$ chooses their sum $h=a_0+a_1$ or difference $k=a_0-a_1$.

Let $p=|h|$ and $r=|k|$ entrywise. For any mass $w$ on $P$, use $w(S)=\sum_{i\in S}w_i$. The real identity $(|x+y|+|x-y|)/2=\max(|x|,|y|)$ gives

$$
\lVert d\rVert_1=\sum_{i\in P}\max(p_i,r_i)=p(S)+r(P\setminus S),
\qquad S=\{i:p_i\ge r_i\}.
$$

It is enough to show that the last sum is at most four for every subset $S$.

## 3. Every six-point support has mass at most one

On $P$ the binary code consists of the functions

$$
\mathcal C=\{\lambda(uv)+\alpha(u)+\mu(v)+b\},
$$

where all three functionals are binary linear and $b$ is a bit. For either $z=h$ or $z=k$ we have $|\langle(-1)^f,z\rangle|\le1$ for every $f\in\mathcal C$ by the normalization.

When $\lambda\ne0$, the map taking $v$ to the functional $u\mapsto\lambda(uv)$ is injective, since multiplication by any nonzero field element is a bijection. Thus the linear part in $u$ vanishes on exactly one of the four rows. The other three rows have two ones each. Such a word has weight 6 or 10. With $\lambda=0$ the possible weights are 0, 8 and 16. The seven binary parameters are independent because only the zero choice gives the zero function.

Let $T$ be the support of a weight-six word $f$. Restrict the code to the six positions in $T$. The kernel contains the zero word and $1+f$. Any third word in the kernel, together with its sum with $1+f$, would partition ten positions into two nonzero supports of size at least six. This is impossible. The restriction consequently has dimension six, and every six-bit pattern has exactly two extensions. Choose signs agreeing with $z$ on $T$ and average the two corresponding signed sums. The signs cancel off $T$, giving

$$
\sum_{i\in T}|z_i|\le1.
$$

In particular $p(T)\le1$ and $r(T)\le1$.

The code is invariant under all invertible affine changes of the two coordinates over $\mathbb F_4$. Indeed, expanding the product of two affine forms gives a field multiple of $uv$ plus terms that are binary affine, since squaring in characteristic two is binary linear. The affine group moves any ordered noncollinear triple to any other, as the two difference vectors form a basis. It also acts transitively on ordered pairs of distinct points.

## 4. Four points leave at most two units outside

Call a four-set $G$ good if it is a line or has no three collinear. For either mass $w=p,r$ we claim $w(P\setminus G)\le2$.

**A line.** Move it to $v=0$. Fix a nonzero $\lambda$ and take the four functions $\lambda(uv)+\mu(v)$, one for each $\mu$. All four have six-point supports empty on $v=0$. Each point outside that row occurs in exactly two of the supports. Their total mass is at most four.

**No three collinear.** The six joining lines of the four points have only five available directions. Two must be parallel and hence arise from disjoint pairs. Put their rows at $v=0,1$. The two remaining positions on row 1 are an affine line in the binary plane that represents $\mathbb F_4$. Choose $\lambda\ne0$ and the bit $\mu(1)$ so that $\lambda(u)+\mu(1)$ selects exactly this pair.

There are two linear $\mu$ with the chosen value at 1. Their difference vanishes precisely at 0 and 1. The resulting two six-point supports of $\lambda(uv)+\mu(v)$ are empty on row 0, select the same pair on row 1 and are complementary on both other rows. Repeat with rows 0 and 1 interchanged, using $v+1$ in place of $v$. These four supports cover every point outside $G$ exactly twice and no point of $G$. This proves the claim.

## 5. Finish every partition

If both $S$ and its complement contain good sets, the preceding claim in both directions gives $p(S)+r(P\setminus S)\le2+2$.

Otherwise swap the two sides if necessary so that $S$ contains no good set. Such an $S$ fits in a configuration of three collinear points and one outsider. To see this, a set with at least four points and no good set must have a collinear triple but cannot contain an entire line. If there were two outsiders, remove from the triple its intersection with their joining line, or any one of the triple if there is no intersection. The two remaining points and two outsiders would be a good four-set. Sets with three or fewer points can be extended to the required configuration.

A six-point support contains a noncollinear triple because a line has only four points. Affine symmetry now gives a six-point support containing any specified noncollinear triple. Take the outsider with each of the three pairs from our collinear triple. The three resulting supports cover every point of $S$ at least twice. Hence $2p(S)\le3$.

For nonempty $S$, fix one point of $S$ and average all six-point supports avoiding it. Such supports exist by transitivity. By transitivity on ordered pairs, every other point occurs with probability $6/15$. Therefore $r(P\setminus S)\le15/6$. The total is at most $3/2+5/2=4$. If $S$ is empty, averaging all six-point supports gives $r(P)\le16/6<4$.

Undoing the normalization proves $\lVert d\rVert_1\le4M_{\mathcal B}(d)$. The ceiling in step 1 proves equality in the minimax problem. **QED.**

## The underlying binary code is known

The 16-point code in step 3 is equivalent to $C_{16,7,1}$ of [Harada and Suda, Section 3.2, Tables 1 and 2](https://arxiv.org/abs/1504.03502v3). Their two additional generators have supports $\{1,8,12,14,15,16\}$ and $\{1,4,5,7,9,10\}$ in one-based indexing. Keep the first-order Reed–Muller subcode. Map each of their successive positions to our zero-based indices in the order

~~~text
0  1  4  5  6  7  2  3  9  8  13  12  15  14  11  10
~~~

Here the two low bits encode $u$ and the next two encode $v$. The checker compares the full sets of 128 words after this permutation. The ordinary binary covering radius of that 16-point code concerns equally weighted Hamming errors. The theorem here concerns arbitrary real differences on 32 points and optimization over the specified class of four modulations. We claim no priority for the underlying code.

## Independent checks

The [short checker](geometry.py) verifies the restriction counts, averaging identities, covers of all 20 lines and 840 four-point sets with no collinear triple, and all 65,536 partitions. The [earlier integer proof](cover.py) checks 1,413 primal and dual witnesses from [cover.json](cover.json). Neither program is needed for the argument above. Independent verification and the question of publication priority remain open.
