# How many values would one shared table need?

For a source and a decoded vector, find the smallest number of distinct probabilities that can match or improve on the observed forward KL. Only the number of distinct values is limited. A competitor can fit all its probabilities to each input for free.

This follow-up uses the same 96 deterministic records as note 05 and began **after** the locked results. Its [proof](https://github.com/grapheneaffiliate/precisiongpt/blob/v1.1.0/docs/packed/cache.pdf#page=17) describes the new computation. Cardinality concavity and ordered shortest paths are established mathematics.

## Check a published example

From the versioned Study folder, with Python and NumPy, run the following commands.

~~~sh
python inverse/verify.py
python inverse/verify.py --panel gpt2 --index 0
python inverse/verify.py --all
~~~

Indices begin at zero. Each proof file contains a source archive digest, a nonnegative fee and an array of run sizes. The verifier uses the exact binary64 values in norm/data, interpreted after division by their real sums. It reconstructs a table that attains the target, then rules out all tables with one fewer value. It uses intervals for logarithms and Python integer arithmetic. The full verifier checks over 100 million entries and can take several minutes.

Run **python inverse/exhaust.py** to compare with small instances by enumerating exact rational products. Run **python inverse/summary.py** to aggregate tables. This last command checks consistency, without redoing the per-edge inequalities.

## Try your own arrays

This also works in the small Codec download. From the folder containing inverse, build the optional floating-point search program with G++ on 64-bit Linux. Both inputs must be one-dimensional, positive, normalized NumPy binary64 arrays, in the same vocabulary order, each with 2 to 1,048,576 entries. Their exact integer representations must have sums of at most 201 bits after clearing powers of two. No network or GPU is needed.

~~~sh
bash inverse/build.sh
python inverse/compare.py teacher.npy decoded.npy --write proof.npz --table witness.npy
python inverse/compare.py teacher.npy decoded.npy --proof proof.npz
~~~

The first input might be a next-token distribution. The second can be any positive reconstruction, including the output of **python norm/cli.py unpack**. An unpacked random draw is one rounded example. A proof for that file covers the binary64 reconstruction alone, with no extension to other draws. The every-draw test in [note 06](../phase/README.md) is separate.

The exact witness is defined by group means using integer sums. The optional witness array illustrates those means rounded to binary64. Estimates printed in decimal are for convenience. Proof decisions use integers. Output paths must be new. A failed search, underresolved equality or inconclusive interval does not support a threshold claim.

## Regenerate the study

These commands use the versioned Study data from norm. Run on a separate working copy.

~~~sh
bash inverse/build.sh
python inverse/solve.py gpt2
python inverse/solve.py qwen3
python inverse/summary.py
~~~

The search proposes a predecessor tree. Each accepted result is verified at generation. A different compiler can give a different proposal or fail to find one. Its validity comes from the independent inequalities. For this reason the study also distributes the original trees.
