# A deterministic upper bound for next-token KL

[Six-row theorem](THEOREM.md) · [Output-head experiment](README.md) · [Choices frozen before the follow-up](pool_plan.md)

The six-row result concerns sums of row losses. A normalized softmax couples rows, so the same fraction cannot simply be copied into a KL claim. The following argument retains the normalization exactly until a single explicit upper bound.

## Setup

Fix contexts, hidden features and a teacher distribution $p_{ti}>0$ over vocabulary index $i$ in context $t$. Averages below can use any fixed nonnegative context weights summing to one. Write $\delta_{ti}(Y)$ for student logit minus teacher logit. Assume that it depends only on the decisions in row $i$, as it does for a linear output head with fixed features. All rows have 32-row code groups. Missing rows in a final group have zero loss and zero probability. Let

$$
Z_t(Y)=\sum_i p_{ti}e^{\delta_{ti}(Y)},\qquad
m_t(Y)=\sum_i p_{ti}\delta_{ti}(Y).
$$

Teacher-to-student KL, in nats, is exactly $K(Y)=\mathbb E_t[\log Z_t(Y)-m_t(Y)]$. This follows by dividing the two softmaxes. The identity applies at arbitrary logit changes.

## What the six-row construction buys

Take any free target $Y^*$ and the matrix $U$ of independent fair bits. Define $A_t=\mathbb E_U Z_t(U)$, $B_t=\mathbb E_U m_t(U)$, and $\alpha=3/16$. A uniformly chosen six-set per group followed by independent conditional extensions per column makes each row a mixture of its target and the fair row with weights $\alpha$ and $1-\alpha$. This holds even when signs in the same column are correlated. Thus the expected normalizer and expected linear term are exactly the corresponding mixtures. Concavity of the natural logarithm gives

$$
\boxed{\displaystyle
\min_{Y\ \mathrm{coded}} K(Y)
\ \le\
\mathbb E_t\left[\log\!\left((1-\alpha)A_t+\alpha Z_t(Y^*)\right)
-(1-\alpha)B_t-\alpha m_t(Y^*)\right].}
$$

One matrix works for the entire fixed context average. The code cannot change between contexts. The right side is an upper bound. It is neither the expected KL of independent signs nor a guaranteed reduction by $\alpha$. In particular the extra nonnegative normalization gap is

$$
\log((1-\alpha)A_t+\alpha Z_t^*)-(1-\alpha)\log A_t-\alpha\log Z_t^* .
$$

### Computing the bound

For a linear head, write each weight error as $b_{ij}+d_{ij}s_{ij}$ with a sign $s_{ij}$, and hidden features as $h_{tj}$. Independence within a fair row gives

$$
\mathbb E_U e^{\delta_{ti}(U)}
=\exp\left(\sum_j h_{tj} b_{ij}+\sum_j\log\cosh(h_{tj}d_{ij})\right).
$$

The expected logit change is $\sum_j h_{tj} b_{ij}$. Thus the displayed bound requires no Monte Carlo or Taylor expansion.

### Producing a deterministic matrix

Let $a_t=(1-\alpha)A_t+\alpha Z_t(Y^*)$. The inequality $\log z\le\log a_t+z/a_t-1$ upper-bounds KL by a constant plus a sum of separate row losses,

$$
\ell_i(Y_i)=\mathbb E_t p_{ti}\left(e^{\delta_{ti}(Y_i)}/a_t-\delta_{ti}(Y_i)\right).
$$

The mean of this tangent objective under the randomized construction equals the boxed bound. Choose the best six-row support for each group under this objective. For each remaining column choose the best of the four compatible masks by conditional expectation. Each committed fair bit in an unprotected row replaces its $\cosh(x)$ factor by $\exp(sx)$, a multiplier $1+s\tanh(x)$ with $x=h_{tj}d_{ij}$. The conditional objective is therefore linear in the signs of this column. The upper bound survives deterministically. A later coordinate pass can drop the six constraints if it never increases the same objective.

## Combining already fitted heads

There is a second exact identity. It requires no protected rows. Take any reference logits and a proposed change split across disjoint vocabulary groups. Use reference student probabilities $q_{ti}$, teacher probabilities $p_{ti}$, and logit increment $v_{ti}$ relative to that reference. Define

$$
c_g=\mathbb E_t\sum_{i\in g}
\left[q_{ti}(e^{v_{ti}}-1)-p_{ti}v_{ti}\right],\qquad
r_t=\sum_i q_{ti}e^{v_{ti}} .
$$

Subtract the two KL values and add and subtract $r_t-1$. This gives

$$
\boxed{\displaystyle
K_{\rm new}-K_{\rm ref}
=\sum_g c_g-\mathbb E_t[r_t-1-\log r_t]
\le\sum_g c_g .}
$$

The subtracted term is the scalar Itakura–Saito divergence of $r_t$ from 1. The sign follows from $\log r\le r-1$. All costs can be computed independently with the reference probabilities held fixed. If each group retains the reference as an allowed choice, every minimum is at most zero. Taking the minima simultaneously is guaranteed to avoid a KL increase on the **selection objective**. A common byte budget across alternatives makes this an independent choice. With unequal costs it instead gives an additive budgeted optimization with a feasible reference.

There is also an interpretation for a fixed sequence length. The chain rule decomposes teacher-to-student sequence KL into a sum of conditional KL terms averaged over **teacher** prefixes. Those prefix weights can be used in this bound when the row-separability assumption holds for each fixed prefix. Finitely sampled prefixes do not certify unseen contexts.

## Where the argument stops

The original tied GPT-2 embedding feeds the transformer as well as the output head. Changing that shared tensor can change the hidden features, invalidating the row assumption. The pilot therefore leaves the input table intact and creates a separate output-only head. It does not establish a smaller overall model. A change to an internal layer or the power of a hardware kernel needs its own analysis. The logarithm inequality, conditional expectation, and the divergence identity use classical machinery. The application and results are offered for review without a priority claim.

## One equation for the group selector

For a menu choice $j$ at group $g$ define $A_{jtg}=\sum_{i\in g}p_{ti}e^{\delta_{jti}}$ and $B_{jtg}=\sum_{i\in g}p_{ti}\delta_{jti}$. At each context, the identity $\log z=\min_{u>0}(uz-\log u-1)$ follows by differentiation. Substitution and interchange of two minima give

$$
\boxed{\displaystyle
\min_y K(y)=\min_{u_t>0}\left[
-\mathbb E_t(1+\log u_t)
+\sum_g\min_j\mathbb E_t(u_tA_{jtg}-B_{jtg})
\right].}
$$

Choices are independent across groups and use the same bytes within each group. The same data must determine both moments. At fixed $y$, the exact minimizer is $u_t=1/\sum_g A_{y_g,t,g}$. At fixed $u$, each group can choose its cheapest option without evaluating every joint assignment. The [reusable implementation](selector.py) starts from the best single fitted head by default and alternates the two operations, accepting only strict improvements above tolerance. Every accepted step decreases the selection objective. An iteration limit caps runtime. This is a majorization-minimization procedure. The minimum of affine functions inside the formula means global convexity cannot be assumed. Forward KL on unseen data can increase.

**A lower bound.** Put $l_t=\sum_g\min_j A_{jtg}>0$ and $h_t=\sum_g\max_j A_{jtg}$. Define $s_t=(\log h_t-\log l_t)/(h_t-l_t)$ with $s_t=1/l_t$ if the endpoints coincide. The chord under the logarithm gives

$$
\min_y K(y)\ \ge\ \mathbb E_t(\log l_t-s_t l_t)+
\sum_g\min_j\mathbb E_t(s_t A_{jtg}-B_{jtg}).
$$

For valid probabilities, zero is also a lower bound. A feasible value supplies the upper endpoint. The gap can be loose. In [100 small synthetic menus](test_selector.py), all lower and upper checks passed against enumeration. The default procedure reached the exact optimum on 58 of them. This documents why monotonic progress alone does not establish global optimality.
