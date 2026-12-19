# Phase 3 | What survives in conversation?

This phase compares the earlier adaptive rule with a budget chosen from three measured pruning depths. The key question is whether a smaller model can generate faster while keeping the answers that made the original useful. All records here are from a single GTX 1060 6 GB. The public test inputs are original examples. Private chat transcripts are excluded.

## Results

M5 cleared the original numerical targets on pooled speed and relative multiple-choice score. It did not preserve conversational quality in these tests. It kept 45 of the teacher's 48 correct presentations, losing three and gaining three. Its speed advantage was 11.3% and 9.1% on the individual runs, or 10.22% pooled. These two passes do not establish a reliable minimum speed gain.

| Model | FFN cut | Decode tok/s | Gain | CUDA model MiB | Passage PPL | Holdout PPL | Quiz / 64 | Exact chat / 24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 0% | 51.75 | - | 1472.05 | 14.67 | 11.34 | 48 | 20 |
| A4 | 12.5% | 55.29 | 6.84% | 1327.51 | 16.58 | 12.28 | 43 | 15 |
| A5 | 15.625% | 56.62 | 9.40% | 1291.32 | 17.03 | 12.96 | 43 | 16 |
| A6 | 18.75% | 56.86 | 9.87% | 1255.24 | 18.34 | 13.28 | 44 | 13 |
| M5 | 15.625% | 57.04 | 10.22% | 1292.21 | 16.58 | 13.65 | 48 | 14 |
| R5 | 15.625% | 56.92 | 9.99% | 1292.53 | 16.66 | 13.07 | 44 | 15 |

PPL is perplexity, where lower is better. Model buffers exclude cache and working memory. The strongest compressed exact chat result came from A5. M5 did particularly poorly on season questions, scoring 1/6 versus 4/6 for the original. Reconstruction improved M5's holdout perplexity, while the quiz score fell. None of these variants is recommended as a general replacement for the original.

On manual review, correct answers with extra wording accounted for two misses each for A4, A5, A6 and R5. For example, the grader rejected a full sentence that correctly located Osaka in Japan. Giving those answers credit raises A5 to 18/24 and A6 to 15/24. The strict scores above remain the primary comparison. See [raw chat answers](chat-results.json) and [measurements](phase3-results.json).

On the passage pairs, the original, A4, A5, M5 and R5 returned UNKNOWN on 11 of 12 missing facts. A6 did so on 10. All six missed the same volunteer question. When the answer was supplied, strict matches were 11, 10, 10, 11, 11 and 9 respectively. Most misses with evidence were wording or formatting differences. M5 abstained despite the rehearsal time being given. The sample is too small to claim any meaningful difference in fabrication rates.

## Experiments

**23. Intermediate widths.** A4 and A5 extend the Phase 2 rule to 12.5% and 15.625% of FFN channels. A6 is the earlier 18.75% model. Each budget unit corresponds to 256 channels per layer on average across 40 layers. Different layer widths require the [Granite patch](granite-widths.patch).

**24. Multiple depths.** Rank channels using the expanded 2,092-token calibration from Phase 2. For each layer independently, zero the lowest ranked 512, 1,536 or 2,560 post-SwiGLU channels. Measure KL divergence in nats relative to the all-ones callback on the same four development sequences. This gives 120 interventions and three controls. All layers had increasing KL over these depths on this corpus. The most sensitive layer shifted from 0 at the first depth to 39 at both larger depths.

**25. Allocation and reconstruction.** M5 has the same total channel count as A5. At each layer, estimate the cost of intermediate cuts by linearly interpolating measured KL against cumulative removed contribution, including the origin. Use dynamic programming to minimize summed cost subject to exactly 200 units removed and a maximum of 10 per layer. The model treats costs as additive. Interactions between layers and weight requantization can violate that assumption.

R5 keeps the M5 width plan and tests a reconstruction-aware ranking. For a channel with activation h and DOWN column d, score the channel by its sum of squared deviations from its calibration mean times the squared norm of d. The offline bias restores the original mean output using the final requantized DOWN matrix. This variant changes both ranking and bias, so their effects cannot be isolated here.

**26. Independent checks.** Use the two Phase 2 passage sets (592 and 773 predictions), the original 32 questions in two option orders, and two new chat tests. Forced choices compare answer-token logits. Free answers test the model's ability to produce the answer and follow format instructions. The 24 new short questions cover seasons, geography, arithmetic and context. The paired test gives 12 passages with a missing fact and 12 with that fact supplied. Each request is a fresh conversation, with greedy decoding and a cap of 16 tokens for short answers or 12 for the passage pairs.

Strict scoring ignores case, surrounding spaces and final periods, question marks and exclamation marks. Other extra words count as errors, including correct facts expressed in full sentences. Raw answers are included for audit. A failure to emit UNKNOWN is not necessarily a fabricated fact. The test measures compliance with an explicit abstention request in a small closed context. It cannot estimate a general hallucination rate.

**27. Performance.** Run the teacher, A6, A4, A5, M5 and R5 in that order and reverse the order on pass two. Each process warms up once. Time 96 batch-one greedy decode calls for each of four prompts. Pool 768 timed tokens per model over both passes. The [original study](METHODS.md) explains the timing boundaries. Two passes do not resolve small differences reliably.

## Reproduction

Start from the [Phase 2 run](PHASE2.md), including its p2 directory, and use the array-aware probe. The commands below assume PowerShell, the same run directory and tools, and an unused p3 directory. The new intermediates include large activation intervention logits. Allow about 16 GB of additional disk space. The original study used the local Phase 1 pack library to convert all models, the Phase 2 patched upstream CUDA probe for speed and logit tests, and the local Pascal server linked with the same Granite loader change for chat. The two inference binaries differ. Compare models within each test and avoid treating differences between tasks as effects of prompting alone.

```powershell
$run = "work/run01"
$model = "$run/base.gguf"
$probe = "build/tools/Release/probe.exe"
$pack = "build/tools/Release/pack.dll"
$env:CUDA_VISIBLE_DEVICES = "1"
$env:OPENBLAS_NUM_THREADS = "2"
New-Item -ItemType Directory "$run/p3"
foreach ($k in 4,5) {
    python adaptive.py $model "$run/p2" $pack "$run/p3/a$k.gguf" --blocks $k
}
foreach ($mode in "screen","plan","convert","reconstruct") {
    python depth.py $mode $run $model $probe $pack --device 1
}
python measure3.py quality $run $model $probe --device 1
python measure3.py speed $run $model $probe --device 1
python measure3.py report $run $model $probe --device 1
```

For chat, supply a compatible llama-server executable built with the same width patch. To build one from the patched upstream source, use a separate build directory. A different server version or chat template can change outputs. Each test instance uses a temporary model copy on an authenticated loopback port and exits after testing one model. No persistent server is required.

```powershell
cmake -S $src -B build/server -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build/server --config Release --target llama-server --parallel 6
$server = "build/server/bin/Release/llama-server.exe"
python chat_eval.py $run $model $server --device 1
python abstention.py $run $model $server --device 1
python chat_summary.py "$run/p3"
python -m unittest -v
```

The chat summary reads only the authored short questions and passage tests. Optional local replays take a JSON array of chat messages ending with a user turn and are stored separately. No network service outside the local machine is needed to query the model.
