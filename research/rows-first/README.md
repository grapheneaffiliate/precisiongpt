# Six protected rows and an output-head selector

[Sharp theorem and proof](THEOREM.md) · [Exact KL for trees](TREE.md) · [Flat softmax and selector derivation](SOFTMAX.md) · [NumPy implementation](selector.py) · [Reproduction](#reproduce-the-results)

**Two separate results emerged.** A byte per column guarantees at least **3/16 of the gain over independent fair bits** for arbitrary losses that add across 32 rows. In a separate flat-softmax experiment, selecting fitted candidates by output group lowered held-out teacher-to-student KL by **3.39%** versus keeping the best single candidate. That improvement came from a selector using ordinary candidates. The six-row strategy did not establish a separate advantage under the matched controls.

## What changed mathematically

The [original result](../v11/field/geometry.md) recovers one quarter of the available gain for 32 independent cost differences. A single interaction can defeat that model. Here each row can have a completely different nonlinear cost depending on **all** its bits. Place one decision from each of 32 rows into a shared column. Use the same eight-bit code independently in each column.

The construction can force six complete rows to the desired values. Each remaining row has exactly the independent fair distribution when the four admissible completions per column are sampled uniformly and independently. There are 96 possible protected sets. Each row belongs to 18, giving $18/96=3/16$. Conditional expectation can replace sampling. The proof includes a matching upper bound over all choices of four quadratic Walsh bases, a characterization for binary linear codes using independent flats, and a counterexample to unrestricted within-column interactions.

The result applies to dense input covariance within each output channel. It also gives a sharp statement about actual **normalized prediction KL** for fixed binary trees with arbitrary separate gate functions. Ordinary GPT-2 uses one flat softmax. There the normalization term matters. The separate derivation gives a deterministic upper bound and a group-selection algorithm that can be used without protected rows.

## The final comparison

The sample consists of 1,024 64-token WikiText-2 test contexts, disjoint from the two earlier pilot panels by window index. One prediction per context is scored over all 50,257 tokens. Lower forward KL means a closer match to the fixed GPT-2 small teacher. The teacher itself had 341 top-one hits. The 21,717,504-byte auxiliary output payload includes scales, mask indices, nibbles and padding. Both sides use the same payload size. The frozen input table remains in place, so a separate head adds storage relative to tied GPT-2.

| Fixed comparison | Mean KL, nats | Next-token hits | Ratio to comparator, 97.5% interval |
|---|---:|---:|---:|
| Four candidates, one protected, one selection step | 0.101321 | 329 | 0.99283 [0.97837, 1.00676] |
| Four ordinary candidates, same step | 0.102053 | 326 | Comparator |
| Four ordinary candidates, iterative selection | **0.095043** | **333** | **0.96610 [0.94776, 0.98108]** |
| Best single ordinary fit by validation KL | 0.098378 | 335 | Comparator |

The protection comparison is inconclusive. The second comparison kept exactly the same four ordinary alternatives on both sides. One side used its best validation fit everywhere. The other started there and chose among the four fits separately for each group of 32 vocabulary entries. After three accepted steps, selection KL fell from 0.092204 to 0.084211. The resulting groups used the four alternatives 247, 459, 308 and 557 times. Only the chosen bytes survive. No runtime routing table is needed.

The resulting held-out reduction was **3.39%** with a 97.5% paired bootstrap interval of **1.89–5.22%**. The selected head had lower KL in 623 of 1,024 contexts and two fewer correct top-one predictions. The two intervals use 20,000 paired resamples with a Bonferroni adjustment for these two comparisons. Earlier exploration, repeated use of this public corpus, dependence between windows in the same document and training variability are outside that adjustment.

This is an exploratory output-head experiment. It does not establish better task accuracy, lower whole-model storage, lower energy, higher throughput or a record. No output-head kernel timing is reported. The [separate Field Meter](../../field-meter/README.md) compares the original two published projection models. It does not benchmark the auxiliary heads in this study.

[Final comparison plan](four_plan.md) · [All nine heads, per-context values and diagnostics](four.json) · [Reproduction script](four.py)

## What failed first

| Stage | Observation | Scope |
|---|---|---|
| [Local pilot](pilot.json) | Recovered 52.88%, 62.29% and 54.55% of the improvement of a feasible free-sign reference on separate text | First 32 outputs each of Q, K and V in block zero, layer squared error only |
| [First head test](head.json) | Refined protected KL 0.143970 versus 0.124354 for refined diagonal | Protected initialization lost on 512 contexts |
| [Three choices](pool.json) | A protected option gave **6.05% higher KL**, ratio interval [1.0380, 1.0835] | Equal candidate counts on another 1,024 contexts |
| [Four versus three](pool.json) | Adding the protected option as a fourth choice gave **3.09% lower KL** | Unequal search budgets motivated the final matched control |

In the first head test the explicit softmax construction bound was 1.497804 nats on the 128 fitting contexts. Selecting the best six-set tightened it to 0.953550. The feasible protected head measured 0.369791 on those contexts. This bound is valid but loose. Its free input was a nearest-level witness, whose KL was 0.428423. That witness was never claimed to be the optimum. Later unrestricted coordinate refinement may change the six protected rows.

The fitting panels use 128 validation contexts with 512 more for group selection. The three test panels start at offsets 0, 512 and 1,536 in the same shuffled list of disjoint 65-token windows. The first 64 tokens serve as input. The next token is the label. All five candidate heads start from the same per-column scale and two-level grids. The ordinary starts optimize a diagonal surrogate. The only difference among them is the order of the subsequent coordinate sweep. A protected start also pays for the separate four-extension pass. Candidate counts and storage are matched in the main comparisons, while offline work can differ.

[First plan](head_plan.md) · [Three-choice plan](pool_plan.md) · [Final plan](four_plan.md). These local plans document the order of work. There was no independent preregistration or external review.

## Reuse the selector

For each candidate, context and output group, calculate the two arrays defined in the [derivation](SOFTMAX.md). They are the sum of teacher probability times the exponential logit error, and the sum of teacher probability times the logit error. Use the same reference distribution and contexts for all candidates. Store them as A and B in a NumPy NPZ file, both with shape [candidate, context, group]. Candidate choices must have the same byte cost within a given group. Changing one group must leave logits in other groups unchanged.

~~~sh
python selector.py moments.npz > selection.json
~~~

The JSON contains the selected index for each group, the starting candidate, the objective after every accepted step and a lower bound from a chord under the logarithm. Only the selection objective is guaranteed to decrease on accepted steps. The algorithm can settle at a nonglobal solution. In 100 small synthetic menus with enumerated optima, it reached the optimum in 58.

## Reproduce the results

Use Python 3.12. The first command uses the standard library. The others in this block need NumPy. Run inside this directory.

~~~sh
python check.py
python tree_demo.py
python test_selector.py
python audit.py
~~~

The checks cover all 6,144 six-bit assignments on the 96 designated sets, an exact nonlinear example, the normalized tree identity, solver bounds, reported means, paired intervals and consistency of repeated fit digests. They do not replace a model rerun. To check that the 8,192 signs match the original C++ pattern table on a Haswell-compatible x86-64 processor, run

~~~sh
g++ -std=c++17 -O2 -march=haswell -I../v11/field check_masks.cpp -o check_masks
./check_masks > signs.txt
python -c 'from check import words; assert tuple(tuple(map(int,s.strip())) for s in open("signs.txt")) == words'
~~~

To rerun GPT-2 locally, use Linux x86-64, GCC with OpenMP, CMake, Ninja and the [engine dependencies](../v11/engine/requirements.txt). The reference environment used CPU PyTorch 2.8.0. The existing engine build fetches the pinned public inputs and GGML sources. Run this block from the same directory. Keep the saved JSON files in place for comparison. Do not disable Python assertions.

~~~sh
g++ -std=c++17 -O3 -march=native -fopenmp -fPIC -shared head_fit.cpp -o head_fit.so
cd ../v11/engine
bash build.sh
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PILOT_THREADS=4
python ../../rows-first/pilot.py inputs > pilot-replay.json
python ../../rows-first/head.py > head-replay.json
python ../../rows-first/pool.py > pool-replay.json
python ../../rows-first/four.py > four-replay.json
~~~

The replay rebuilds masks in memory and checks that decoding the packed bytes exactly reconstructs the evaluated weights. The later scripts verify earlier payload identities before using them. Floating-point differences across CPUs, BLAS and toolchains may change a near-tied mask. A mismatch halts the replay. The inputs are pinned by SHA-256 in the engine. The context IDs are reproducible from split, seed and offset. No private prompts, checkpoint or sensor logs are included here.

## Prior work and novelty

The [original code discussion](../v11/field/geometry.md#the-underlying-binary-code-is-known) connects the 16-point binary code to Harada and Suda. [Elimelech, Firer and Schwartz](https://arxiv.org/abs/2012.06467) study generalized covering radii with a block metric counting positions where any component differs. [Alfarano and colleagues](https://arxiv.org/abs/2606.16669) develop a finite-geometric treatment. The present comparison allows each output position to assign an arbitrary real loss to each complete bit string and uses recovery from a uniform baseline. The [independent-flat formula](THEOREM.md#the-general-connection) and sharp universal 3/16 value are candidates for independent review. The logarithm tangent, relative-entropy chain rule and [majorization-minimization](https://doi.org/10.1198/0003130042836) are classical. No priority claim is made.
