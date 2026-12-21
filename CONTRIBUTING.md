# Contributing

Thanks for helping generate anime on-device. Ground rules:

1. **Licence hygiene is non-negotiable.** Only contribute code/assets you
   have the right to license under Apache-2.0 (code) or CC0 (sample
   assets). Never commit model weights, asset packs, private indexes,
   keystores, tokens, or personal data. `.gitignore` blocks the usual
   suspects — do not force-add around it.
2. **Measure on real hardware.** Performance claims need device model,
   SoC/GPU, Android version, temperature start/end, and RAM peak.
   Emulator numbers don't count for inference paths.
3. **Respect the documented dead ends** (README): no NNAPI EP, no int8
   path enabled by default until it proves coherent side-by-side with
   original weights, thermal guard (ease 40 °C / stop 42 °C) stays in
   every heavy path.
4. **Small, focused PRs.** One change per PR; describe what you measured.
   `bash build.sh` must pass; CI builds the debug APK on every push.
5. **Open RAIL-M stays with the weights.** Don't add code whose purpose is
   to strip licence notices or use restrictions from models users import.

Good first contributions: benchmarks on other Snapdragon tiers, QNN EP
module, int8 calibration experiments, RIFE/ESRGAN GPU ports, docs.
See docs/ISSUES.md.
