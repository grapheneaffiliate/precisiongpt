# Save a complete prediction

This tool stores one positive probability distribution in **16 bytes plus one byte per possible outcome**. It preserves vocabulary order. The teacher has already run when encoding starts. The tool does not compress neural weights, generate logits, or measure energy.

The [table comparison](https://github.com/grapheneaffiliate/precisiongpt/blob/v1.1.0/docs/packed/cache.pdf), [rounding proof](https://github.com/grapheneaffiliate/precisiongpt/blob/v1.1.0/docs/packed/phase.pdf) and [rate bound](https://github.com/grapheneaffiliate/precisiongpt/blob/v1.1.0/docs/packed/orbit.pdf) explain three encoders. The Codec download contains their papers, the [independence theorem](https://github.com/grapheneaffiliate/precisiongpt/blob/v1.1.0/docs/packed/cost.pdf) and tools. The Study download includes the original 96 archived examples. The Rates download adds the 64 separate fresh proofs.

## Quick start

From the directory containing `norm`, `phase`, `inverse` and `orbit`, use Python 3.12 and NumPy. The demo makes a synthetic input in memory. It needs no model, network connection or compiled library. The reference tests used NumPy 2.5.5.

```sh
python -m pip install numpy==2.5.5
python norm/cli.py demo --seed 17
python norm/cli.py demo --mode closest
python norm/cli.py demo --mode adaptive
```

To pack your own file, save a **one-dimensional NumPy array of positive probabilities**. Use float64 and divide by its sum before saving. A valid input has 2,048 to 1,048,576 entries and a natural log span at most 100. A large log span, zero entries or an unsupported layout can be rejected. A file of logits is not a probability array.

```sh
python norm/cli.py pack teacher.npy saved.pgr --seed 17
python norm/cli.py inspect saved.pgr --source teacher.npy
python norm/cli.py unpack saved.pgr decoded.npy
python norm/cli.py sample saved.pgr --seed 42
```

Outputs are created only when the destination is new. Use a new path on repeat runs. The record itself may reveal sensitive predictions. Keep it private when the source is private.

## Which mode to choose

- **unbiased** is the default. PGR3 stores integer-ladder indices and a dyadic ratio for each group. With fair random bits, each token has its original probability in expectation after both normalizations. Omitting the seed uses the system random source. A seed gives reproducible examples with a pseudorandom generator. The `sample` command uses integer comparisons to take one categorical draw from a PGR3 record. Reusing a random record can correlate samples. A fixed record has its own distribution.
- **closest** selects PGR2. It finds the best shared phase within each tested log grid, then allocates over the menu using the calculated conditional losses. Its choice of groups, steps and menu is fixed. No claim is made of global optimality among all encoders.
- **adaptive** selects PGR4. It searches a tree and chooses a separate square-root grid for each leaf. It targets low KL at a fixed total size. This mode is deterministic. It has no unbiasedness guarantee.
- **unpack** returns a binary64 approximation. The exact PGR3 law is defined by rational numbers. A finite-precision training loop can introduce additional drift.

The format uses sorted ranks internally. Every emitted label, weight, table entry and padding bit is paid for. The CPU implementation is written for audit and offline use. Large integer conversion and discrete search take time.

## Check how much room there is to save bits

After packing with `--mode adaptive`, try this in the same directory. SciPy is needed only to propose proof weights. A saved proof can be checked offline with NumPy alone.

~~~sh
python norm/cli.py pack teacher.npy adaptive.pgr --mode adaptive
python -m pip install scipy==1.17.0
python orbit/rate.py teacher.npy adaptive.pgr --write witness.npz
python orbit/rate.py teacher.npy adaptive.pgr --proof witness.npz
~~~

This certificate is for a uniformly random assignment of the supplied probabilities to token IDs, allowing the reader to know the sorted list. It also covers an expected length and loss guarantee that must hold on every assignment. It does not bound arbitrary prompt-aware coding or recomputation. See [the assumptions](https://github.com/grapheneaffiliate/precisiongpt/blob/v1.1.0/research/v11/orbit/README.md).

## Check a record against every shared 256-value table

The optional check uses a local 64-bit Linux build with C++17, signed 128-bit integers, and NumPy. Build only the supplied source in a trusted directory.

```sh
bash norm/build.sh
python norm/cli.py demo --seed 17 --certify
python norm/cli.py inspect saved.pgr --source teacher.npy --certify
```

A strict result compares an upper bound on candidate forward KL with a lower bound on the best single table. The table may choose arbitrary centers per context for free. For PGR3 the upper bound covers all common thresholds at the given packet layout and source. For PGR2 and PGR4 it applies to the returned binary64 output. Grouped codes, different tables per coordinate, predictive formats and vector quantization are outside the comparison. A false result can mean the bounds are inconclusive. A uniform source cannot have a strict win because the best table already has zero error.

## Find the minimum matching table size

After decoding to a binary64 array, the separate inverse tool can test exactly how many distinct probabilities a shared table would need to do at least as well. It applies to the saved reconstruction. Use the [guide](https://github.com/grapheneaffiliate/precisiongpt/tree/v1.1.0/research/v11/inverse) for supported inputs and numerical limits.

~~~sh
bash inverse/build.sh
python inverse/compare.py teacher.npy decoded.npy --write proof.npz
python inverse/compare.py teacher.npy decoded.npy --proof proof.npz
~~~

## Exercise the math

```sh
python phase/checks.py
python phase/verify_channel.py
python phase/check_packet.py
```

Use a scratch copy to regenerate tests. The following additional commands require the **full Study** archive or the versioned Git tree and a build of the native verifier.

```sh
python norm/stats.py
python norm/audit.py --all
python phase/outcomes.py
python phase/study.py
```

The final command recomputes the PGR3 records and all primary certificates. Run on a fresh copy if you want to preserve the original files. A clean inference run also needs the open teacher inputs. See the [study instructions](https://github.com/grapheneaffiliate/precisiongpt/tree/v1.1.0/research/v11).
