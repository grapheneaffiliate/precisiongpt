# Transfer and implementation checks

Frozen separately after the early GPT-2 window scores. These tests are secondary. They cannot change the selected map.

## A. Operand decomposition

Use the serialized projected and same-map post models. Compare every row of the effective real matrix. Hold the same hidden states fixed (the projected model, first 16 of the 128 test windows, 8 evenly spaced positions). Recreate Q8_K operands with the same GGML from_float kernels used by multiplication. Measure how closely the actual pre/post difference follows the difference of the two operand errors multiplied by the dequantized base. Compare identical-input logits with an unrounded head. A small numerical residual is expected. A residual larger than 2% relative RMS would contradict this as the main mechanism on this sample.

## B. A second model

Use Qwen3-0.6B at c1899de289a04d12100db370d81485cdf75e47ca with the original tied embedding weight and frozen FP32 transformer. For speed and interpretability, replace only the tied vocabulary table. This is a transfer of the mechanism, independent of the full GPT-2 map. Quantize the centered table with GGML Q5_K, use rank 8 oblique directions and the same ridge as GPT-2. Compare it to its exact same-storage post-order swap, rank 8 protected coordinates, the plain Q5_K weight and the centered-only Q5_K table. Also compare the direct Q8_0 head. Pre and post have the same count of two stored bases. Coordinate axes can be stored once. No search, no training, no fallback after seeing outcomes.

Use the original WikiText-2 raw validation and test splits, tokenized with the pinned Qwen3 tokenizer without extra special tokens. Shuffle 65-token chunks with seed 7204. Fit on 64 validation chunks at offset 400, test on 64 test chunks at offset 1400. For each test sequence, use 64 tokens as input and score the 8 positions ending at indices 7,15,...,63. Measure forward KL relative to the unmodified model, next-token NLL and agreement with teacher on these 512 positions. Also measure output-only KL holding the FP32 hidden states fixed, using the same eight positions. Paired 95% intervals resample 64 sequences. The primary transfer check passes if the one-sided 95% upper bound of the ratio of mean full forward KL (pre/post) is below one. All other comparisons are descriptive. No support for an architecture-independent claim follows from two models.

## C. Native runtime

Native Linux and cross-compiled Windows x64 (Wine) use AVX2 and a small C++ transformer. PyTorch/GGML CPU research scores stay separate. Cross-check tokenization on 415 strings and logits on 30 validation or edge prompts. A first pass found 29 matching greedy choices for each build. On the final position of all 128 frozen GPT-2 test contexts, use the packaged executable's cache path (63 prompt tokens then one cached input). Compare with the original research FP32 teacher. Report the same projected model and swap, budget-matched Q4_K plus Q8_0 and coordinate control. Also report the divergence of the packaged program from the research projected model. No cross-runtime equality claim. The measured package is a demonstration, not a safety-critical text generator.
