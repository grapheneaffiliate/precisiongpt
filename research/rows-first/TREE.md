# Exact prediction KL for an output tree

[Row theorem](THEOREM.md) · [Numerical example](tree_demo.py) · [Flat-softmax bound](SOFTMAX.md)

A normalized output distribution can sometimes use the six-row theorem directly. Consider a fixed binary tree with classes at its leaves. A student selects a branch at each internal node using a probability that depends on a fixed input context and **only that node's own row of decisions**. Hidden features must stay fixed when the rows change. The tree, its leaf assignment and the context weights are fixed as well.

Let $P_t$ be the teacher distribution over leaves in context $t$. For node $v$, let $a_{tv}$ be its teacher subtree mass and $p_{tv}$ the fraction of that mass in the right subtree. Terms with zero mass are set to zero. The student right-branch probability is $q_{tv}(Y_v)$ in $(0,1)$. Multiply the branch probabilities along each path to define the normalized student leaf distribution $Q_t(Y)$.

**Claim.** With 32 gates per group, the same four-basis code recovers at least $3/16$ of the unrestricted KL improvement available over independent fair bits.

$$
\boxed{\displaystyle
K_{\rm coded}\le\frac{13}{16}\,\mathbb E_U K(U)+\frac{3}{16}K_{\rm free},
\qquad K(Y)=\mathbb E_t D_{\rm KL}(P_t\Vert Q_t(Y)).}
$$

**Proof.** At every positive-mass leaf the log likelihood ratio is the sum of branch log ratios along its path. Sum over leaves with teacher weights and exchange the order of summation. The two subtrees at a node have teacher masses $a_{tv}p_{tv}$ and $a_{tv}(1-p_{tv})$. Hence

$$
K(Y)=\sum_v\mathbb E_t\,a_{tv}
D_{\rm KL}\!\left(\operatorname{Bern}(p_{tv})\Vert\operatorname{Bern}(q_{tv}(Y_v))\right).
$$

Every summand is a finite function of one row. The teacher reach probabilities are fixed. Apply the [six-row theorem](THEOREM.md) to each group and sum. A partial final group can use zero-cost dummy rows. This argument uses the classical chain rule for relative entropy. It does not require a Taylor approximation or a small logit error.

**Sharpness for arbitrary gate functions.** Take one context and a binary tree with 32 internal nodes and 33 leaves. Let the teacher split probability equally at every gate. Each teacher reach mass $a_v$ is positive. Realize any nonnegative row loss $f_v(y)$ by a student logit

$$
z_v(y)=2\,\operatorname{arcosh}\!\left(\exp(f_v(y)/a_v)\right).
$$

Indeed, the KL from a fair Bernoulli to a sigmoid with logit $z$ is $\log\cosh(z/2)$. Thus $a_v$ times that KL is precisely $f_v(y)$. Arbitrary finite losses can be shifted by constants before applying this construction, leaving gains unchanged. The worst-case family in the row theorem is therefore realizable by normalized leaf distributions. This establishes sharpness over arbitrary gate functions and all bit lengths. It does not prove sharpness for a fixed linear parameterization.

**Check.** The [synthetic example](tree_demo.py) uses 17 contexts, 32 gates, five bit columns and 33 leaves. It checks the sum of gate losses against direct KL of the leaf distributions for all 1,024 conditional extensions of its selected support. They agree within $10^{-13}$ nats. The fair expectation was 0.148440, the unrestricted optimum was 0.077638 and one feasible code gave 0.098901. These numbers are a calculation on constructed data.

**When to use this.** A hierarchical softmax with separately quantized gates, or a multilabel model with independent sigmoid outputs and fixed features, has the required structure. A conventional flat softmax, including standard GPT-2, couples logits through one denominator. It uses the [separate normalization bound](SOFTMAX.md). Converting a trained flat head into a tree can change its task quality, layout and latency. No such conversion is assumed here.
