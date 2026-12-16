# How close is this packet to the best code for a shuffled list?

[Full proof](https://github.com/grapheneaffiliate/precisiongpt/blob/v1.1.0/docs/packed/orbit.pdf) · [Original test](https://github.com/grapheneaffiliate/precisiongpt/commit/ce6eab29afa0a90f41bbf83472d041feab006cfe) · [Arithmetic amendment](https://github.com/grapheneaffiliate/precisiongpt/commit/376506234231e5be2fe0c01bf668cbaebffec6ad) · [Research directory](https://github.com/grapheneaffiliate/precisiongpt/tree/v1.1.0/research/v11)

Each record stores all n probabilities of one prediction in n+16 bytes, including every label and table. PGR4 uses a binary tree over ranks and uniform grids of square roots. The encoder chooses the tree and alphabet sizes separately on every input. It needs no external dictionary or token frequencies. It is an offline research encoder.

## Which comparison does the certificate prove?

Keep the numerical list fixed and assign it uniformly at random to the token IDs. Even give the reader all the sorted values for free. We certify a lower bound on the expected length of **any fixed-length or prefix-free code** at the measured packet's exact KL upper endpoint. Each of the 64 predictions defines a separate source. One message may describe an entire vector. Independent shared random bits are allowed. No other information about the assignment is free.

That same bound applies to any code promising both expected costs on every possible assignment. It also applies on one fixed ordering against a code whose expected loss and length are invariant under relabeling. A program that can recompute the prediction from an available prompt or reuse one unknown labeling over many records has a different problem. No claim about weights, inference energy or natural-language entropy follows.

## Verify the supplied evidence

Use the **Rates ZIP** or the complete repository tree. Run these commands from the directory above orbit with Python 3.12 and NumPy (tested with 2.5.5). Keep assertions enabled. The first command checks the arithmetic extension, the second recomputes the statistics from the CSV files, the third checks all 64 packet hashes and both decoders, and the fourth repeats every certificate from the saved integers. The second command rewrites the JSON report so use a copy.

~~~sh
python orbit/widen.py check
python orbit/widen.py results.py
python orbit/widen.py results.py --files
python orbit/widen.py results.py --verify
~~~

The fourth command can run on its own to check the original report. It is CPU intensive. It does not load a model or require SciPy. A separate optional check exercises the permanent and the prefix-code inequalities.

~~~sh
python orbit/selfcheck.py
python orbit/amplify.py
python cost/check.py
~~~

In the Study ZIP the CSVs, checks and program are included, and the 64 larger proof archives are provided separately in the Rates ZIP. The Codec ZIP is for encoding personal arrays. The public repository includes all 64 proofs under orbit/data. Source and packet entries in each proof archive have been permuted together into descending source order. The sorted distributions can verify the KL and the bound. They cannot verify the token IDs, next-token hits, teacher provenance or task accuracy. These need the original inference path.

## Use a new prediction

The complete source tree or the Codec ZIP supports the following. Use a one-dimensional NumPy binary64 probability vector with 2,048 to 1,048,576 strictly positive entries. Normalize by the sum. The encoder limits natural log span to 100. The two optional filenames must be new.

~~~sh
python norm/cli.py pack teacher.npy point.pgr --mode adaptive
python norm/cli.py unpack point.pgr decoded.npy
python -m pip install scipy==1.17.0
python orbit/rate.py teacher.npy point.pgr --write point.npz
python orbit/rate.py teacher.npy point.pgr --proof point.npz --budget-bits 350000 --tail-bits 20
~~~

The generating step uses a floating-point proposal and checks it with integers. The last step replays the given proof with just NumPy. A failed weight search or a zero rate floor proves no gain. The budget argument counts **all bits of a message**. The default is 7 times n. The probability bound concerns simultaneously fitting that threshold and achieving the specified loss. The expected-loss line concerns codes meeting the corresponding average bit budget. All exact integer multipliers are divided by 100,000,000. If the probability threshold is null the line supplied no positive value.

The verifier cannot authorize claims for a different packet or for different input values. Proof files can contain sensitive information about probabilities. Use only trusted, locally generated files. The scripts do not transmit predictions.

## Recreate the model runs

Use the full versioned reproduction guide. The original code lock remains unchanged. Execute the model runs and all full verification through widen.py to support the 32nd GPT-2 proof. The amendment gives retained hashes, tests, algebra and limits. The original script on its own stopped at the range check. All documents were kept.


## Two supplementary integer checks

Run these from the source root, with the full data from Rates or the repository.
Both analyses were added after the primary comparison. Replay needs only NumPy.

~~~sh
python orbit/enclosures.py
python orbit/table.py
~~~

The first recomputes outward KL enclosures on each saved vector, for both the exact rational PGR4 law and the normalized binary64 PGR4 decoder relative to normalized binary64 PGR2. Each of the 64 upper ratios is strictly below four fifths. The second verifies the exact minimum number of real-valued centers in one shared table that achieves the rational PGR4 loss. GPT-2 needs 743 to 2,116 and Qwen3 needs 733 to 2,705. Each certificate contains a feasible partition and an integer price excluding one fewer center. A feasible table need not be fast, or fit in the packet budget. The test does not restrict codes that use several tables or a joint decoder.

To build missing witnesses, compile with bash inverse/build.sh and use the --build option on table.py. The --build option on enclosures.py regenerates the JSON. Preserve the original archives for independent comparison.

