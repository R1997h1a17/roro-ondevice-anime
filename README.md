# Roro Merge — on-device anime generation for Snapdragon / Adreno

**Goal: generate and animate anime frames entirely on the phone** — no server,
no cloud credits — on mid-range Snapdragon hardware (reference device:
POCO F4, Snapdragon 865 / Adreno 650).

This repository is the open-source core of a private anime-production app:
procedural GLES animation + MediaCodec export, plus an on-device inference
layer (NCNN Vulkan + ONNX Runtime) for AnimeGAN stylisation and
tiny-sd / SD1.5-class diffusion keyframes. It is experimental, honest about
what does not work yet, and looking for contributors who care about mobile
inference.

## What works today (measured on the reference device)

| Piece | Status |
|---|---|
| Procedural sprite/scene animation (GLES 3) + MP4 export (MediaCodec, 540×960@24) | ✅ runs on-device, 3 s sample + export verified |
| Thermal guard (ease at 40 °C, stop at 42 °C) + battery/RAM guards | ✅ in every heavy path |
| AnimeGAN via NCNN Vulkan (Adreno 650) | ✅ runs on-device |
| AnimeGAN via ONNX Runtime CPU | ✅ runs on-device |
| tiny-sd UNet, original weights, ONNX Runtime CPU (2 threads) | ⚠️ pipeline built; full coherent frame on-device still being proven |
| Reference search over a local licensed-asset index | ✅ sample index included; bring your own library |

## What does NOT work — documented so you don't repeat it

- **NNAPI is banned on this device class.** On the POCO F4 it kills the
  control path / destabilises the session. We never enable the NNAPI EP.
- **NCNN int8 UNet produces abstract noise**, not a coherent scene, with our
  current calibration. Original-weight ONNX is the production path until
  int8 proves coherent side-by-side. (This is a great first issue.)
- **QNN (Qualcomm NPU) is not bundled.** The SDK is not redistributable;
  an optional user-installed QNN execution-provider module is on the roadmap.
- **Full video diffusion on-device is not realistic** at this tier
  (AnimateDiff-class models need ~6–8 GB peak). Our design: generate
  keyframe stills on-device, animate/composite procedurally.
- NCNN 20261020 needs a `__hash_memory` shim against NDK r26d libc++;
  it lives in `jni/roro_ncnn.cpp` and `build.sh` gates on unresolved
  `__ndk1` symbols. NCNN also needs `libomp.so` shipped or `dlopen` fails.

## Build & run

Requirements: JDK 17+, Android SDK (build-tools 34, platform android-34),
Android NDK r26+. No Gradle.

```bash
bash build.sh            # downloads ORT (MIT) + NCNN (BSD-3) into .deps/,
                         # builds dist/roro-merge-open.apk (debug-signed)
adb install -r dist/roro-merge-open.apk
```

Release signing is opt-in via environment: `KEYSTORE`, `KEYSTORE_PASSWORD`,
`KEY_ALIAS`, `KEY_PASSWORD`. CI (`.github/workflows/build.yml`) builds the
same debug APK on every push.

## Models (none are in this repo)

```bash
bash download-models.sh  # AnimeGANv2 weights (MIT) + licence notices
```

tiny-sd / SD1.5 weights are **CreativeML Open RAIL-M**: you download them
yourself from the source, accept the use-based restrictions, convert, and
import `unet.onnx` (~310 MB) into the app from the Gen screen. Details and
conversion steps: [docs/MODELS.md](docs/MODELS.md).

## Layout

```
app/src/main/java/org/roro/merge/           MainActivity (animation/export)
                                            GenActivity (inference UI)
                                            NodeImportServer (loopback import)
app/src/main/java/org/roro/merge/runtime/   GLES renderer, sprite scene,
                                            MediaCodec encoder, thermal guard
jni/roro_ncnn.cpp                           NCNN Vulkan JNI (AnimeGAN + UNet/VAE)
docs/                                       MODELS.md, ISSUES.md
build.sh / download-models.sh
```

## Roadmap — where help matters most

1. **QNN execution provider** as an optional module (NPU on Snapdragon 865+).
2. **Coherent full UNet on-device**: int8 calibration that stays coherent,
   or faster original-weight paths (ORT XNNPACK/QNN, NCNN Vulkan fp16).
3. **RIFE / Real-ESRGAN on Adreno GPU** for interpolation/upscale of keyframes.
4. Benchmarks on other Snapdragon/Adreno tiers; thermal/RAM profiles.
5. Better keyframe→animation handoff (pose/expression consistency).

Starter issues are written up in [docs/ISSUES.md](docs/ISSUES.md).
Contribution rules: [CONTRIBUTING.md](CONTRIBUTING.md).

### Help wanted — open issues

- [#1 QNN execution-provider module (Qualcomm NPU)](https://github.com/R1997h1a17/roro-ondevice-anime/issues/1)
- [#2 Make NCNN int8 UNet coherent](https://github.com/R1997h1a17/roro-ondevice-anime/issues/2)
- [#3 Benchmarks on other Snapdragon / Adreno tiers](https://github.com/R1997h1a17/roro-ondevice-anime/issues/3)
- [#4 RIFE frame interpolation on Adreno GPU](https://github.com/R1997h1a17/roro-ondevice-anime/issues/4)
- [#5 Real-ESRGAN upscale on Adreno GPU](https://github.com/R1997h1a17/roro-ondevice-anime/issues/5)
- [#6 Prove a full coherent tiny-sd frame on-device](https://github.com/R1997h1a17/roro-ondevice-anime/issues/6)
- [#7 Keyframe → animation handoff](https://github.com/R1997h1a17/roro-ondevice-anime/issues/7)
- [#8 Gradle build](https://github.com/R1997h1a17/roro-ondevice-anime/issues/8)

Keywords: on-device AI, Android, Stable Diffusion, tiny-sd, NCNN, Vulkan,
ONNX Runtime, Snapdragon, Adreno, QNN, NPU, AnimeGAN, image generation,
mobile inference, edge AI.

## Licence

Code: **Apache-2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)).
Sample assets: CC0 ([CREDITS.md](CREDITS.md)).
Model weights are not distributed here; their own licences apply
(MIT for AnimeGANv2, CreativeML Open RAIL-M for tiny-sd / SD1.5).

*Experimental project, maintained part-time. Issues and PRs welcome;
no support promises.*
