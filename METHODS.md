# Methods and limits

## Question

Can an offline transformation shrink a dense Granite model enough to improve batch-one generation on a 6 GB Pascal GPU while retaining its predictions? The exploratory targets were a 10% throughput gain and at least 95% of the original task score. These are engineering goals. A short multiple-choice test cannot establish general capability retention.

## Why the three projections must agree

For a token x, write h = SiLU(Gx) * (Ux) with elementwise multiplication, and y = Dh. A permutation P of the intermediate channels gives the same real-valued function with G' = PG, U' = PU and D' = D transpose(P). The same correspondence applies to selecting a subset, although deletion changes the function.

In earlier tile experiments, adjacent 32-row GATE and UP tiles could pair channels 0 and 32 while adjacent 256-column DOWN tiles paired channels 0 and 256. Aligning channel identities fixes that mismatch. Averaging the inputs to a nonlinear function still changes its output. This study keeps selected neurons intact and removes the others.

## Ranking

1. Feed each of the 16 lines in calibration.txt independently through the original model. Reset the KV memory between lines. Capture every post-SwiGLU tensor through the llama.cpp evaluation callback. Request logits at every position so the final layer retains all positions. Verify equal token counts at every layer.
2. Accumulate the sum of squared activations for each intermediate channel in double precision. The calibration set has 694 token positions in this tokenizer.
3. For channel j, multiply this energy by the squared Euclidean norm of column j of the dequantized DOWN matrix. This equals the squared Frobenius norm of the channel's individual contribution across the captured positions. It ignores cross terms between channels, upstream drift and downstream sensitivity.
4. Sort scores within each layer. Drop the lowest k times 256 channels and keep the survivors in their original order. The block control sums scores within each aligned group of 256 before selecting whole groups. It uses the same width as the two-block channel experiment.
5. Copy retained GATE and UP rows byte for byte. For channel selection, repack each shortened DOWN matrix with ggml_quantize_chunk in its original Q4_K or Q6_K type. For block selection, copy the original quantized DOWN blocks directly. Update the GGUF feed-forward width and display name. Reopen the output and verify tensor types, DOWN dimensions, retained GATE and UP bytes and unchanged non-FFN tensors.
6. Save the 40 by 8192 scores and each layer's retained indices to a local NPZ file. Runtime inference needs only the transformed GGUF.

The original width is 8192. The conventional Granite loader used here expects one width throughout the model. The 256-channel quantization unit makes 3.125% the smallest uniform step. The earlier mixed-width 5% archive and these uniform GGUFs are different experiments.

## Evaluation

- Each line in evaluation.txt is a fresh context. The model predicts tokens 2 through N given the true prefix. Both files must have the same token IDs. Perplexity is exp(mean negative log probability). KL is the average full-vocabulary KL(original || candidate) in nats. Agreement compares the highest-logit token with the original. Next-token accuracy compares it with the actual continuation.
- questions.txt contains 32 original questions with the correct option first in the source file. choices.py moves the correct option through A to D by question index and rotates all options by two for the second presentation. The model sees only the resulting question and options. Compare logits for the four space-prefixed letters after the answer cue. Both-order success requires the same question answered correctly twice. The 64 presentations are correlated. This is a raw completion test with no chat template.
- Speed uses a new process per model and pass. The first prompt warms up the GPU. Four timed prompts each perform 96 single-token decode calls with greedy CPU argmax, including the last argmax and ignoring end-of-sequence. Exclude model load, tokenization and prompt prefill. Each prompt starts from cleared KV memory. The order is original, 6.25%, 3.125%, 12.5%, 18.75%, 25%, then the reverse. Pool 768 timed tokens per model by total elapsed seconds. Generation trajectories can differ. No speed claim is made for the block control.
- CUDA model buffer comes from loader logs. It excludes KV cache, scratch memory and other allocations. File sizes are measured separately.

## Scope

No gradient update, extra runtime kernel, ray tracing, dynamic routing, KV compression or offline reconstruction is used. The earlier layer-zero reconstruction experiment did not establish a held-out benefit. The full-width control requantizes every DOWN tensor while retaining every channel. It tests repeated quantization with the original block boundaries. It cannot isolate the effects of changing those boundaries during individual channel selection. Larger calibration samples, independent evaluation and repeated timing trials under controlled load remain necessary.
