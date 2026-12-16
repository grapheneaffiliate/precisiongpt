# PrecisionGPT

**How much precision is worth paying for?** Explore a finite-rate theory of mixed-precision allocation, the limits of fixed-price selection and a practical implementation for GPT-2 on CPUs.

[Read the 44-page mathematics reference](docs/math/complete.pdf) · [Formula sheet](docs/math/formula-sheet.pdf) · [Derivations and checks](docs/math/math-source.zip)

## The central identity


$$
\boxed{\displaystyle
G(B)=\min_{0<u_i<1}\left\{\mathbb E_p\,\mathrm{kl}(u\Vert K)
+\frac{m}{\gamma}\,\mathrm{KL}(p^u\Vert q)\right\}}
$$

Here $p_i=d_i/\sum_jd_j$ is the fraction of eligible weights, $q_i=s_i/\sum_js_j$ the fraction of sensitivity, $K=1-2^{-B}$, $m=\sum_i p_i u_i$ and $p_i^u=p_i u_i/m$. Both KL divergences use base 2. Lowercase kl is binary. $G$ is the optimal average saving against the uniform reference rate $B$, in bits per eligible weight.

The assumed distortion is $s_i/(2^{b_i}-1)^\gamma$. For budget $\epsilon>0$, set $B=\log_2[1+(\sum_i s_i/\epsilon)^{1/\gamma}]$. The minimizer gives $b_i^*=-\log_2(1-u_i^*)$ and $\epsilon_i^*=\epsilon p_i^{u^*}$. Sum the two kinds of mass before solving for units tied to the same width. All masses, widths and the exponent must be positive.

This is a continuous optimization identity. Discrete feasibility, held-out quality, memory traffic and measured energy require additional information.


## Scope

The research notes include counterexamples where an optimal discrete assignment is missed by a continuous ranking. A mathematical guarantee on a fixed model of the errors cannot establish a reduction in measured energy. This project makes no priority or energy-record claim.
