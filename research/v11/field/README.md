# One byte for 32 rounding decisions

[Full proof JPEG](../../../docs/PrecisionGPT-Full-Proof.jpg) · [Direct geometric proof](geometry.md) · [Integer proof](theorem.md) · [PDF](../../../docs/packed/field.pdf) · [Social image](../../../docs/PrecisionGPT-Theorem.jpg) · [Locked study](https://github.com/grapheneaffiliate/precisiongpt/tree/635fa7c817eb9d7b393272d38dde1a77e09e88da/research/v11/field) · [Per-document data](data/)

We set a precise test before evaluating 256 new English C4 documents. The question was whether correlated rounding offsets can move GPT-2 small closer to its full-precision teacher at the same total weight bytes. Every compressed model takes **205,805,888 bytes**. Each projection stores 4.5 bits per weight, including the scale and pattern. The tied vocabulary is FP32 and stored once.

The four-base model had the lowest mean forward KL in all five comparisons. Its improvement over the best **prior** fit was **14.24%**. The cleanest comparison of the pattern set itself was **8.00%** against the one-basis version of the same encoder. The inference test used identical token IDs, batch one, CPU with four threads, a context length of 64 and all 16,384 held-out predictions.

| Control | KL, nats per token | Reduction vs control | Simultaneous interval for reduction | Windows won by four bases |
|---|---:|---:|---:|---:|
| Stock Q4_0 | 0.0656214 | 73.25% | 71.77–74.50% | 255 / 256 |
| Tuned affine Q4_K | 0.0205907 | 14.76% | 10.95–18.24% | 215 / 256 |
| Row selector | 0.0206366 | 14.95% | 11.42–18.05% | 215 / 256 |
| Prior four-matrix policy | 0.0204677 | 14.24% | 10.57–17.46% | 209 / 256 |
| One Walsh basis | 0.0190789 | 8.00% | 4.59–10.91% | 187 / 256 |
| **Four Walsh bases** | **0.0175523** | | | |

The intervals are paired document bootstrap percentile bounds with 50,000 draws and Bonferroni adjustment for five comparisons, targeting approximate 95% family coverage. All four lower limits for the prior methods exceed 5%, and the one-basis lower limit exceeds zero, as required by the [protocol](protocol.txt). The reported percentages use unrounded data.

## What did not improve

The four-base model correctly predicted 5,166 next tokens. The prior four-matrix policy got 5,173, and the FP32 teacher got 5,214. Perplexity was 60.596 for four bases and 60.419 for one. The 1% perplexity warning was clear. This same-size KL win provides no evidence of lower electricity use, faster inference or a world record. The numerical runs used the CPU research engine. The desktop builds have their own numerical path. They reproduced an eight-token smoke test under Linux and Wine, recorded in [desktop.json](desktop.json).

## Try the two builds

Download the [Field kit](https://github.com/grapheneaffiliate/precisiongpt/raw/refs/heads/master/downloads/PrecisionGPT-v1.1.0-Field.zip) and follow [START-HERE](START-HERE.txt). The archive contains the model-specific data, the AVX2 runtime and the verifier. Restore the common vocabulary with Python 3.11 or later, using the pinned GPT-2 checkpoint or an explicit download. The Linux and Windows programs accept format 38. They are unsigned. Preserve your local security settings.

## Verify from this folder

~~~sh
python geometry.py
python cover.py
python upper.py
python analyze.py
~~~

The first two commands check the geometry and all 1,413 exact integer witnesses using the Python standard library. The third uses NumPy for the independent hyperplane obstruction. The fourth uses NumPy to replay the locked study. Keep the sibling project directories in place. Rebuilding from scratch requires the [full versioned guide](../README.md).

## How to read the guarantee

For fixed scale and additive losses only, our eight shared pattern bits recover at least one quarter of the improvement that 32 independent offset bits could deliver over fair random offsets. No choice of four quadratic Walsh bases guarantees a larger fraction in the worst case. The theorem and the [integer witnesses](cover.json) concern this exact class. The design of the test, the primary result and the theoretical guarantee have different scopes.
