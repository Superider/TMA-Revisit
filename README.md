# TMA Revisit

**[Phase 3](PHASE3.md)** compares three pruning depths per layer, intermediate budgets and reconstruction. The multi-depth model reached 57.04 tokens/s versus 51.75 for the original and matched its 48/64 forced-choice score. It fell from 20 to 14 correct on 24 short-answer prompts. These models remain experimental.

**[Phase 2 results and reproduction](PHASE2.md)** now compare uniform and adaptive pruning. At an average FFN reduction of 18.75%, shifting cuts away from sensitive layers raised the question score from 39 to 44 out of 64 at similar throughput. The adaptive models need a one-line Granite loader change. Uniform models run with the tested unmodified upstream revision.

## Phase 1

Can a smaller dense feed-forward network make Granite 3.3 2B faster on a GTX 1060 without sacrificing answer quality?

We measured **61.17 tokens/s at 25% FFN reduction**, up from **51.99 tokens/s**. The cost was severe. The model answered 28 of 64 multiple-choice presentations correctly, down from 48. At 3.125% reduction it answered 47 correctly but gained only 1.2% in speed. **No tested width met both research targets.**

This repository contains a model converter, a llama.cpp measurement harness, small calibration and evaluation sets, and [machine-readable results](results.json). Generated models are experimental. No weights, inference binaries or private activation captures are distributed.

## Findings

| FFN removed | Width | Decode tok/s | Change | CUDA model MiB | Perplexity | Correct / 64 | Both orders / 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 8192 | 51.99 | - | 1472.05 | 14.60 | 48 | 20 |
| 3.125% | 7936 | 52.64 | +1.2% | 1435.73 | 17.63 | 47 | 19 |
| 6.25% | 7680 | 53.87 | +3.6% | 1399.39 | 19.66 | 44 | 18 |
| 12.5% | 7168 | 53.89 | +3.6% | 1326.74 | 25.04 | 40 | 15 |
| 18.75% | 6656 | 47.25 | -9.1% | 1254.08 | 28.68 | 38 | 12 |
| 25% | 6144 | 61.17 | +17.6% | 1181.43 | 30.19 | 28 | 6 |

Lower perplexity is better. The targets were at least 10% faster decode and 95% retention of the original question score. The 18.75% result is particularly noisy. Its two passes measured 39.86 and 58.00 tokens/s. The 25% passes measured 61.10 and 61.25. Two passes are insufficient to establish stable performance differences at small margins.

The 25% file shrank from 1,545,303,328 to 1,240,560,928 bytes, a 19.7% reduction. All models use the normal dense execution path. Channel scoring and weight repacking happen once offline.

### What caused the quality loss?

| Control | Perplexity | KL in nats | Correct / 64 |
|---|---:|---:|---:|
| Original | 14.60 | 0 | 48 |
| Requantize DOWN at original width | 14.67 | 0.0016 | 48 |
| Remove aligned blocks at 6.25% | 20.01 | 0.3901 | 40 |
| Select individual channels at 6.25% | 19.66 | 0.3164 | 44 |

Repacking unchanged DOWN weights had little effect. Removing whole blocks caused substantial drift even though every retained weight kept its original quantization. Channel selection improved this comparison, but it did not preserve the original distribution. Repacking after changing block membership can still contribute to the error.

The evaluation contains 592 next-token predictions from 12 short passages and 32 original questions shown twice. These are exploratory measurements on one model and one card. They do not establish general benchmark accuracy. See [Methods](METHODS.md) for the algorithm, controls, timing protocol and limitations.

## Reproduce

Use Python 3.12, a C++17 compiler, CMake, the CUDA toolkit and a compatible local llama.cpp source checkout. Use a trusted dense Granite 3.3 2B Instruct Q4_K_M GGUF. The SHA-256 of the tested input is in results.json. Allow about 15 GB of free space for the run, plus build space. The output directory must be new. Use an idle GPU.

Example in PowerShell from this directory, with llama.cpp next to this checkout and the input in a separate models directory.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v
cmake -S . -B build -DLLAMA_SOURCE:PATH="$((Resolve-Path ../llama.cpp).Path)" -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build build --config Release --target probe pack --parallel 4
python study.py ../models/granite-3.3-2b-instruct-Q4_K_M.gguf work/run01 --probe build/tools/Release/probe.exe --library build/tools/Release/pack.dll --device 1
```

The device ordinal is physical before CUDA visibility filtering. The selected GPU is labeled CUDA0 inside the child process. Match the CUDA architecture flag to your hardware. The script copies the original into the run directory, builds five reduced GGUFs and two controls, and writes results.json there. Read the logs to confirm full offload. The source GGUF remains outside the run directory.

The study uses these file tags.

| Tag | Meaning |
|---|---|
| base | Original model |
| c1, c2, c4, c6, c8 | Remove 1, 2, 4, 6 or 8 units of 256 channels per layer |
| b2 | Remove two whole quantization blocks per layer |
| r0 | Requantize DOWN at full width |

## Build and provenance

The measurements used Windows, a GeForce GTX 1060 6 GB at PCI 06:00.0, CUDA 12.5, Python 3.12.10, NumPy 2.5.2 and gguf 0.19.0. The probe was compiled with MSVC against existing local Pascal libraries from a modified llama.cpp tree whose checkout reported 1f3d2dc59c824fe60083845e1d114b1ce0f94642. The exact library source revision is unverified. Results come from the C API harness with 4096 context, 512 batch and microbatch, flash attention enabled and all 41 layers offloaded. The question mode was added in a second compilation against the same libraries.

Phase 2 verified a clean upstream CMake build on the original and one reduced scalar-width GGUF. The combined study.py workflow still needs an independent reproduction. The reported measurements were collected by running the component commands and aggregating their outputs. Changes in upstream tensor callback names, APIs or kernel dispatch may affect results.

For this study, the control runs were collected separately from the timed sweep. The next experiment should test whether more diverse calibration and layer sensitivity estimates improve retention before expanding the speed sweep.
