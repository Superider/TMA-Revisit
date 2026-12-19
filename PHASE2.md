# Phase 2 | Layer sensitivity and adaptive FFN pruning

The unit of comparison is the number of intermediate channels removed across 40 layers. Two models can have the same total width but different file sizes because DOWN uses Q4_K in some layers and Q6_K in others.

## Results on the GTX 1060 6 GB

Moving cuts away from sensitive layers helped most at the larger budget. The adaptive model removed 61,440 channels across 40 layers and generated 58.34 tokens/s, up 12.6% from the original. It answered 44 of 64 question presentations correctly, including 41 of the original 48 correct answers. It lost seven and gained three. It missed the 95% relative score target, which requires at least 46 correct on this test.

| Variant | FFN cut | Tokens/s | CUDA model MiB | Original test PPL | Holdout PPL | Holdout KL | Correct / 64 | Both orders / 32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base, original | 0% | 51.82 | 1472.05 | 14.67 | 11.34 | 0 | 48 | 20 |
| c2, uniform | 6.25% | 53.84 | 1399.39 | 20.21 | 12.70 | 0.169 | 45 | 18 |
| e2, expanded uniform | 6.25% | 54.35 | 1399.39 | 17.97 | 11.57 | 0.147 | 48 | 20 |
| a2, adaptive | 6.25% | 54.12 | 1399.78 | 15.04 | 11.88 | 0.075 | 45 | 19 |
| ac2, adaptive with bias | 6.25% | 53.59 | 1400.10 | 14.99 | 11.73 | 0.075 | 45 | 19 |
| c6, uniform | 18.75% | 58.32 | 1254.08 | 29.19 | 14.95 | 0.461 | 38 | 11 |
| e6, expanded uniform | 18.75% | 58.07 | 1254.08 | 25.06 | 15.55 | 0.440 | 39 | 16 |
| a6, adaptive | 18.75% | 58.34 | 1255.24 | 18.34 | 13.28 | 0.293 | 44 | 19 |

Lower perplexity (PPL) and KL are better. The e and a variants share expanded calibration. The matched e6 control was added after the initial sweep, with one speed run before and one after its quality tests. The small speed differences between same-budget models are within run variation. At 6.25%, e2 matched the original score but lost two previously correct answers and gained two. It improved speed by 4.9%. At that budget, adaptation reduced divergence from the teacher but did not beat e2 on holdout perplexity or the quiz. The mean correction recovered no additional questions.

Layer 0 was the most sensitive under the four-sequence intervention, followed by layers 39 and 1. The KL of 0.04692 at layer 0 was about 51 times the 0.000925 at layer 31. This ranking is specific to the selected channels, model and sample. See the [measurements](phase2-results.json) for the per-layer KL values, width allocations, prompts' timing records and answer predictions. The three mask rows are the initial uniform, expanded uniform and expanded adaptive plans at 6.25%, evaluated before repacking.

The table uses one common CUDA harness built from the pinned upstream snapshot plus the width patch. For the original and e2, passing the same original evaluation text to the unpatched stock build produced byte-identical token and logit files. The older development libraries gave different outputs, including 43/64 for a6 and 45/64 for e2. Cross-build score changes should not be interpreted as pruning effects. Neither the 95% capability target nor the 10% speed target should be judged from a single short test in isolation.

## Design

**16. Measure sensitivity.** Start from the original Granite model. During a forward pass, intercept the post-SwiGLU activations and set the 512 channels selected by Phase 1 c2 to zero at exactly one layer. Repeat separately for all 40 layers. Compare the next-token distribution with an all-ones mask over four short development sequences (115 predictions). Each result is a mean KL divergence from the unmasked teacher, in nats. A callback can change execution, so the control uses the same callback. The control matched the original Phase 1 logits on the original test at the reported metric precision.

**17 and 18. Estimate channel importance with more samples.** Extend the 16 Phase 1 calibration sequences to 48 with extra.txt. For every channel, sum squared activation values over the 2,092 positions and multiply by the squared norm of its DOWN column. A low score estimates a small individual contribution on these samples. It cannot establish that a neuron is redundant on all tasks. Expanding calibration replaced 203 of the 512 selected channels per layer on average. Use e2 as the uniform-width control for the new scores.

**19. Restore the mean.** For each layer, let D be the original dequantized projection and m the original mean hidden activation. After retaining channels J and requantizing the shortened projection R, store the constant bias Dm - Rm[J] as an F32 DOWN bias. The fit is offline. Applying the bias during inference is a standard graph operation with a runtime cost. It corrects a mean on the original calibration distribution and cannot recover token-specific residuals.

**20. Allocate a fixed budget.** Sort each layer's channels from lowest to highest contribution and group the ranks into units of 256 channels. For each layer, divide the measured KL by the summed contribution of the first two units. Multiply every unit's contribution by that ratio to estimate its marginal cost. Select the cheapest units globally, with a cap of twice the target average per layer. For a2, 80 units are removed across the model, with zero to four units per layer. For a6, 240 are removed with zero to twelve per layer. The larger intervention extrapolates from just one measured point. This is a heuristic and interactions can be nonlinear.

The masked comparison changes no weights. The physical variants remove GATE and UP rows and the matching DOWN columns. Layers receiving no cuts are copied without requantization. All array-width models require the [Granite loader patch](granite-widths.patch) at the tested revision. The change reads the layer-specific FFN width already parsed by llama.cpp. The original, c2, c6 and e2 use scalar metadata and require no patch.

**21. Check generalization.** The original test has 592 predictions. A separate 16-passage holdout has 773 predictions. Neither corpus enters the ranking or allocation. The second corpus was written for this study and is not an external benchmark. The earlier 32 questions are reused with two orders each. The 64 presentations are correlated. Keep the same first-prompt warmup and four measured 96-token prompts as Phase 1. Run in the order base, c2, e2, a2, ac2, c6, a6 and then reverse. Pool total tokens over total seconds.

**22. Validate upstream.** The clean source snapshot is ggml-org/llama.cpp at b06aa774c03dbbb624e726664b714a57d1f49815. A CUDA build without local llama.cpp changes was tested on the original and e2. The published timing protocol for this phase uses that snapshot rebuilt with the one-line width change, including for scalar controls. Calibration and model conversion used the earlier local Pascal libraries. These are separate stages. A newly calibrated run can select different channels. Model buffer size excludes KV and scratch allocations.

## Reproduction

Use the dependency and CUDA setup in [README](README.md). Start with an isolated, disposable checkout of the specified upstream revision and the files from the Phase 1 run. Keep an additional 18 GB free for Phase 2. The example assumes a single-config Release build with the tools at build/tools/Release. On Windows use the Visual Studio developer shell and a Pascal-capable CUDA toolkit such as 12.5.

```powershell
$src = (Resolve-Path ../llama.cpp).Path
$patch = (Resolve-Path granite-widths.patch).Path
$run = "work/run01"
$model = "$run/base.gguf"
$probe = "build/tools/Release/probe.exe"
$pack = "build/tools/Release/pack.dll"
$env:CUDA_VISIBLE_DEVICES = "1"
git -C $src rev-parse HEAD
cmake -S . -B build -DLLAMA_SOURCE:PATH="$src" -DCMAKE_CUDA_ARCHITECTURES=61 -DGGML_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target probe pack --parallel 6
python run_phase2.py $run $model $probe $pack --device 1
& $probe logits $model evaluation.txt "$run/p2/stock.base"
& $probe logits "$run/p2/e2.gguf" evaluation.txt "$run/p2/stock.e2"
git -C $src apply --check $patch
git -C $src apply $patch
cmake --build build --config Release --target probe --parallel 6
python measure2.py quality $run $model $probe --device 1
python measure2.py speed $run $model $probe --device 1
python measure2.py control $run $model $probe --device 1
python measure2.py report $run $model $probe --device 1
```

Check that all 41 layers offload in each log. The results are saved to the run's p2/report.json. Commands expect new outputs and refuse to overwrite existing model files. The study directory includes large local activation and logit dumps, which are excluded from version control. The mask probe expects the unmodified 40-layer, 8192-channel teacher. Never feed an adaptive GGUF into the trace or mask modes.
