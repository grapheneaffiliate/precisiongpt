# The cost of assuming independence

[Read the 14-page proof](../../../docs/packed/cost.pdf) · [LaTeX](../paper/cost.tex) · [Executable checks](check.py)

The reader and writer both know a list of $n$ positive numbers summing to one. Only the assignment of those numbers to labels is hidden. Compare two source laws at a total distortion target $D$ in nats.

- Draw each of the $n$ values independently with replacement from the list. The information cost $S_p(D)$ equals $n$ times the scalar rate-distortion function at $D/n$ for generalized KL $d(x,y)=x\ln(x/y)-x+y$. The independent vector need not sum to one.
- Use every list entry exactly once, in uniformly random order. The information cost $P_p(D)$ allows an arbitrary reconstructed probability vector at expected forward KL at most $D$.

The proposed result is a sharp order for the largest discrepancy between the optimized costs. For $n\ge 32768$ and $0<D\le 0.01$, in nats per entry, set $g=\min\{1,(n^2D)^{-1/3}\}$. Then

$$
\frac{g}{64}\le \sup_p \frac{S_p(D)-P_p(D)}{n}\le 12g.
$$

The same two constants work for the worst absolute discrepancy if the second cost is the optimal expected length of a deterministic binary prefix code, converted to nats. In particular the per-entry discrepancy vanishes uniformly exactly when $n^2D$ tends to infinity in this regime.

The statement is about worst-case order. It neither says every list benefits nor prices ordinary model weights. A constant list has zero discrepancy. We make no claim about hardware energy or priority. The paper describes connections to permanent inequalities, permutation mixtures, channel simulation and large-alphabet source coding.

## Reproduction

From the versioned research directory, with Python 3.12 and NumPy installed, run

~~~sh
python cost/bounds.py 50257 0.000001
python cost/check.py
~~~

The first command only needs the Python standard library. It gives bounds on the worst discrepancy for the chosen dimension and target. Its example is illustrative. The second runs the rational boundary checks, smoothing comparisons, explicit families, conditional rank calculations and small exhaustive channels on page 13. It writes checks.json. Those tests are supporting diagnostics. The proof is analytic and uses no fitted data.

To rebuild the PDF from the paper directory use pdfLaTeX twice on cost.tex. The source shares style.tex with the other notes. The result postdates and does not change the separately registered [packet test](../orbit/protocol.txt). Its two models and any single prediction from them are outside the worst-case claim.
