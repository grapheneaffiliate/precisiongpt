# Unbiased rounding after normalization

Start with the [codec guide](../norm/README.md) or [the paper](https://github.com/grapheneaffiliate/precisiongpt/blob/v1.1.0/docs/packed/phase.pdf).

- `loground.py` implements phase selection, posterior sampling and the sharp forward covering formula on translated log grids.
- `channel.py` independently evaluates the finite transition matrix and solves for the best prior or constellation in the wrapped exponential channel. The order must be positive. For the Shannon limit pass 1.
- `martingale.py` implements the rational packet. `envelope.py` bounds every threshold's error without enumerating combinations across groups.
- `study.py` regenerates the secondary all-outcome analysis after the deterministic study in `norm`. It requires the verifier built by `bash norm/build.sh` from the parent directory.
- `outcomes.py` checks the saved samples and recomputes aggregate statistics. The evidence here reuses the same sources as the deterministic comparison.
- `lock.sha256` hashes the code and small synthetic checks committed before the held-out results were read. Run `sha256sum -c lock.sha256` in this directory on a pristine copy.

The closest-code result holds on the stated log grid. The worst conditional forward divergence and the minimum expected reverse divergence have separate proofs. The integer packet uses a finite ladder, covered by its own check. The channel capacity is measured in nats per use.
