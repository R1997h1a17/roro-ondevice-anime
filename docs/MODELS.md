# Models: obtaining, converting, importing

No weights are stored in this repository. `download-models.sh` fetches
AnimeGANv2 (MIT) and prints the Open RAIL-M notice for diffusion weights.

## AnimeGANv2 (MIT)
Source: https://github.com/bryandlee/animegan2-pytorch (`weights/*.pt`).
The app loads, from its assets or imported files:
- `animegan.onnx` — ONNX export of the generator (fixed 512×512 in our build)
- `animegan.ncnn.param` / `animegan.ncnn.bin` — NCNN conversion
  (onnx → ncnn via `onnx2ncnn`, then `ncnnoptimize`; keep fp32/fp16 —
  int8 stylisation quality is unproven here)

Export with PyTorch `torch.onnx.export` (opset 11–13 works with ORT 1.20),
input `input` NCHW float32 in [-1, 1].

## tiny-sd / SD1.5 (CreativeML Open RAIL-M — download it yourself)
- tiny-sd: https://huggingface.co/segmind/tiny-sd
- SD 1.5: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5

Read the licence, including Attachment A use restrictions, before use.
If you share or host the model or derivatives you must pass those
restrictions on with a copy of the licence.

On-device format the app imports:
- `unet.onnx` (~310 MB for tiny-sd, original weights) — put it in
  Downloads and use the Gen screen import button, or POST it to the
  loopback import server (`http://127.0.0.1:18766/unet.onnx`,
  header `X-Roro-Import: 1`; size + SHA-256 verified, atomic rename).
- `unet.ncnn.bin` + prompt embeddings (`prompts/p*.f16`, `presets.json`)
  and VAE (`vae.ncnn.param/.bin`) for the NCNN path — conversion via
  pnnx/onnx2ncnn from the same source weights. **int8 NCNN currently
  produces abstract output; treat it as an experiment, not a feature.**

Prompt embeddings are precomputed CLIP text-encoder outputs (fp16) so the
text encoder never runs on-device.

## What never goes in git
Weights of any kind, converted or not; private asset indexes; keystores.
`.gitignore` enforces this — keep it that way in forks.
