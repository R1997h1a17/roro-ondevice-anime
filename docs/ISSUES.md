# Starter issues (copy-paste into GitHub Issues after publishing)

## 1. QNN execution provider as optional module
ONNX Runtime QNN EP could use the Snapdragon NPU (865+), but the Qualcomm
SDK can't be redistributed. Design an optional, user-installed module:
detection, graceful CPU fallback, benchmark vs ORT CPU on AnimeGAN and
tiny-sd UNet. Acceptance: measured step time + thermals on a real device.

## 2. Make NCNN int8 UNet coherent (or prove it can't be)
Current int8 calibration yields abstract noise vs original-weight ONNX.
Try per-channel scales, mixed precision (keep attention fp16), better
calibration set. Acceptance: side-by-side coherent frame, same seed/prompt,
with step time and RAM.

## 3. Benchmarks on other Snapdragon / Adreno tiers
Run AnimeGAN NCNN Vulkan + ORT CPU on 7xx/8xx Gen devices. Report device,
SoC, Android, ms/frame, temp start/end, RAM peak. Table goes in README.

## 4. RIFE interpolation on Adreno GPU
Port RIFE (MIT) to NCNN Vulkan for keyframe interpolation. Acceptance:
540×960 interpolation on Adreno 650 with timing + thermals, no NNAPI.

## 5. Real-ESRGAN anime upscale on GPU
Same shape as #4 for the anime model (BSD-3). Watch RAM: tile if needed.

## 6. Full tiny-sd frame on-device, end to end
Prove one coherent 512×512 frame fully on-device (UNet steps + VAE decode)
within thermal guard, and publish the timing breakdown per stage.

## 7. Keyframe → animation consistency
Pose/expression handoff from generated keyframe to the procedural sprite
renderer (landmarks → rig). Design doc first, then prototype.

## 8. Gradle build option
`build.sh` works without Gradle; a Gradle wrapper would lower the barrier
for Android contributors. Must keep CI + no-secrets signing behaviour.
