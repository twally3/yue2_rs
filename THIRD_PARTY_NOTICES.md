# Third-party code notices

The Oobleck VAE and SnakeBeta implementation in `modeling_vae.py` is derived
from stable-audio-tools commit `a6ae0cdf8b2eb1567a4b42ceadddec3712d99d45`.
The module hierarchy, weight normalization and activation equations preserve
the checkpoint's original inference implementation.

- Oobleck / stable-audio-tools: Copyright (c) 2023 Stability AI, MIT.
  Full text: `licenses/stable-audio-tools-MIT.txt`.
- SnakeBeta / BigVGAN: Copyright (c) 2022 NVIDIA CORPORATION, MIT.
  Full text: `licenses/SnakeBeta-NVIDIA-MIT.txt`.

These notices cover the identified source code and retain its original licenses.

The native music skill and ABC/listening helpers adapt the upstream YuE2
`skills/yue2-music` workflow and scripts (Copyright (c) 2026 the YuE2 authors,
Apache 2.0). The instrumental transfer and score compilation adapt that skill's
instrumental helpers (Copyright (c) 2026 yue2-music contributors, MIT).
Full license texts are retained in `skills/yue2-music-rs/LICENSE` and
`skills/yue2-music-rs/licenses/instrumental-MIT.txt`.

The YuE2 model checkpoint weights are separately licensed under CC BY-NC 4.0,
with additional permission for individual creators; see MODEL_LICENSE for
academic-use terms, scope and full terms. This does not relicense third-party code.

The SheetSage2 Rust implementation follows the model architecture, v1 token
schema, decoding, windowing and notation algorithms published by the
Multimodal Art Projection authors in [SheetSage2](https://huggingface.co/m-a-p/SheetSage2/tree/fc5537d158e6045d5f45b3410c831fce638ca4c1)
and [MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong/tree/ef3b0e441d17b9f6ecd3b031d8d6d2d8f25fc683).
The native port uses Apple frameworks and Rust in place of the reference
Python packages. No weights are bundled. See the separate [SheetSage2
license](https://huggingface.co/m-a-p/SheetSage2/blob/main/LICENSE) and
[MERT-v2-FullSong license](https://huggingface.co/m-a-p/MERT-v2-FullSong/blob/main/LICENSE)
for the CC BY-NC 4.0 checkpoint terms.
