# Arithmetic amendment before resuming

The run at [ce6eab2](https://github.com/grapheneaffiliate/precisiongpt/commit/ce6eab29afa0a90f41bbf83472d041feab006cfe) completed the first 31 GPT-2 records. On the 32nd, the maximum source bin index exceeded the 2^35 limit in converse.prepare. The run stopped with "Source outside supported grid range" before finishing this proof. No Qwen3 records had run. We saw the failure and progress, without examining test scores. There is no complete result from the original executable alone. Retain all inputs and all earlier records. Resume on the original manifest with the arithmetic change below. Do not adjust any threshold, model, price, encoder, weight search, data, decision or statistic.

The original frozen files remain byte-for-byte unchanged. The new entry point is widen.py. It sets a maximum bin index of 2^61, and dispatches only the rows with indices above 2^35 to the same kernel formula evaluated using arbitrary precision Python integers. For source bin a, target b and gap g, both implementations compute the capped table index

    min(49 * 4096, floor(g^2 * (4a + 2b) / (256 * (a + 2b)))).

The old formula first divides g^2 by 256 with remainder. The new one does the division last. Above the old range all intermediate products are Python integers. Only small table indices are cast back. Unscaled bin indices at most 2^61, node centers at most 2^55 and differences of sorted nonnegative centers fit signed 64-bit integers. Compressed grid locations are below 225 times 2^20. No grid spacing, tail, or numerical guard changes. We checked 138,150 kernel entries at or below the previous limit and 228,150 above it, including the new endpoint, against a direct integer formula. The original self-check also passed with the extension.

Run from the prepared engine with paths adjusted to the project root.

~~~sh
python ../orbit/widen.py check
python ../orbit/widen.py experiment.py gpt2
python ../orbit/widen.py experiment.py qwen3
python ../orbit/widen.py results.py
python ../orbit/widen.py results.py --verify
~~~

Retained digests

- frozen.json SHA-256 2c8b6d7da7c69f38764e50b49ef41b71f9cb4c268036fb85ffe20975d1f3ea21
- widen.py SHA-256 d57c78bd00f440c78feee5cfd21f2fabd1e07e5117c39199a6eca830edb1f3a8
- First 31 archives, from the orbit directory using the command below, SHA-256 6b4ce105157a962d031c3467b6cb55b885c624b93210c4df4a5c753f1faf3f97

~~~sh
sha256sum data/gpt2/proof-{000..030}.npz | sha256sum
~~~

