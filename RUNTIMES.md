# Runtime revisions

Use these fork revisions together. They include the upstream mainlines fetched
on 14 December 2026 and retain the Loina backend and model fixes.

| Runtime | Loina fork revision | Included upstream revision |
| --- | --- | --- |
| llama.cpp | `f74878cc370328c0e3696b60c0ae799f6fc804d7` | `0980447e53de96698b19db261baba9a21d6a3707` |
| whisper.cpp | `e7e556c002d53f5358c6b552332fa05d9ecea8c7` | `c331e9ca30b539cb5104150cabd654b6d6cd011c` |
| stable-diffusion.cpp | `045ee6af83518aae5e0870dbbace3ca241e59ab6` | `42c0a995a9807be77c7eb9a089d8704f7e8ea084` |

The runtimes share llama.cpp's GGML instance. Build them through this project's
CMake configuration to keep the tensor layout and backend registry consistent.

Android Hexagon uses the driver and DSP kernels from llama.cpp revision
`a59247d746f5519a73e9d7c9de81c9c7aba488f4`. Keep that commit in the local
clone. CMake extracts the backend with `git archive` and compiles it against
the current GGML headers. The newer backend missed the LFM3 numerical
thresholds with Q8 keys and Q4 values. Other backends use the updated source.

The image adapter uses stable-diffusion.cpp's opaque options, tensors and results
C API. Sana's SCM sampler, external Gemma tokenizer, DC-AE, tiled previews and
cancellation remain supported. llama.cpp keeps the CPU FFT audio frontend;
accelerators use upstream's graph frontend. Parakeet retains its cropped
relative-position view to keep attention offsets in bounds.

On CPUs without AVX, build with `-DGGML_AVX=OFF -DGGML_AVX2=OFF
-DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF`.

## Validation on 14 December 2026

The six host tests and Android conversation and download tests passed.
Whisper computed mel features and encoded silence with its tiny test model.
Device checks used a OnePlus 15 (CPH2747, SM8850) running Android 17.

- Compared 23 LFM3 VL 2B Q6_K_S logit vectors per backend with the November
  reference using an 8192-token context and Q8/Q4 cache. CPU and OpenCL
  matched bit-for-bit. CPU requires weight repacking disabled. Vulkan matched
  every top token with minimum cosine 0.999961 and maximum RMSE 0.0408.
- Hexagon matched all 23 vectors bit-for-bit with the pinned Android backend.
  Minimum cosine was 1 and maximum RMSE was 0. The final APK passed all
  five text prompts including Italian, Spanish and Russian. On the device,
  43 quantized cache write tests, 13 mixed-cache attention tests and 36
  Hadamard tests passed. In a reference, updated, updated, reference
  sequence, 16 decode steps averaged 764 ms on the updated build and
  790 ms on the November reference (12 samples per build after warmup,
  balanced power mode). All four runs reproduced the saved logits.
- CPU, OpenCL and Vulkan passed conversation replay, saved state restore,
  KV byte comparison, rewind, chat isolation, cancellation and recovery.
  OpenCL also passed fresh-process buffer queries, multilingual chat,
  vision, migration and web tools. One earlier smoke run returned “Paris”
  for “Parigi”. Vulkan Parakeet matched the JFK transcript.
- Both OpenCL F16 matrix tests passed. At 1024×1024 with at least 4 GiB
  available, OpenCL Sana uses 384-pixel decode tiles and produces 9 previews
  instead of 25. Two images took 74.7 and 61.9 seconds, averaging 68.3 seconds
  against 91.4 seconds immediately after the update and 79.1 seconds on the
  previous app. Two runs per build cannot isolate thermal effects.
  Strength zero preserved every pixel. Cancellation on the first preview
  was followed by successful edits at strengths 0.65 and 1. Run the edit checks with
  `adb shell am instrument -w -e backend OpenCL -e imageEdits true org.loina.app.test/org.loina.app.BackendTest`.

## Validation on 17 November 2026

Test device: OnePlus 15 (CPH2747, SM8850), Android 17.

- All six model-free host tests pass with AVX/FMA/F16C/BMI2 disabled.
- Lokey's two text models, translation, prediction state, memory release/reload,
  Qwen ASR Q4_K and Parakeet pass their CPU/Hexagon checks. The final Hexagon
  speech, prediction and memory checks also pass after the precision fix.
- LFM3 VL 2B Q6_K_S: all 23 saved logit vectors match the previous runtime
  bit-for-bit on each of CPU, OpenCL, Vulkan and Hexagon. This compares each
  backend with itself; different backends still have their previous rounding
  differences. Floating-weight repacking reproduced the NPU drift; restoring
  quantized-only repacking removed it. Paired NPU decode runs measured about
  692 ms updated versus 698-702 ms baseline with identical settings.
- Real-model CPU/OpenCL/Vulkan tests pass signed Q8 weights, conversation
  continuation, independent replay, saved restore, exact KV bytes, rewind,
  new-chat isolation, cancellation and recovery. These tests disable reasoning
  to keep their short exact-answer assertions within the token budget.
- Hexagon quantized-cache, mixed Q8/Q4 attention and Hadamard regressions pass.
- Android OpenCL chat, multilingual answers, vision and web tools pass; Vulkan
  Parakeet produces the expected JFK transcript.
- Sana passes repeated generation, img2img strengths 0/0.65/1, tiled previews,
  cancellation and recovery. Repeat, recovery and strength-zero pixels match
  exactly. The 1024x1024 result has 112,598 distinct colors and 25 previews.
- The embedded server passes authentication, CORS, streaming, restart and RPC
  startup. Its new vision-memory probe exposed an OpenCL initialization crash;
  buffer property queries now initialize the device before accessing it.

With `LOINA_BENCH=ON` and `GGML_OPENCL=ON`, build
`loina-opencl-buffer-test` and pass the runtime library directory on the device.
It checks buffer metadata in a fresh process before creating any backend or
loading weights, reproducing the server startup condition.
