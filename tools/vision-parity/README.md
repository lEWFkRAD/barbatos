# Vision tower parity gate (Phase 5)

Compares Barbatos's Qwen3-VL vision tower output embeddings against
the estate llama.cpp fork's mtmd stack (the GGUF twin of the deployed
pack + `mmproj-BF16.gguf`), per fixed test image. Full results and
the verdict live in `docs/vision-design.md` §12.

## Pieces

- `mtmd_dump.cpp` — reference harness. Loads the GGUF text model
  (tokenizer / `n_embd` source only, `n_gpu_layers = 0`, mmap) and
  the mmproj through the public mtmd C API
  (`mtmd_tokenize` → `mtmd_encode_chunk` → `mtmd_get_output_embd`),
  and writes the post-merger embeddings as a VDMP binary
  (`"VDMP"`, u32 rows, u32 width, u32 grid_nx, u32 grid_ny, f32 data).
  Context params are the mtmd defaults (image token limits read from
  metadata → QWEN3VL fallback 8/4096 tokens) on the CUDA backend,
  mirroring the serving stack. The estate launch script's
  `--image-min-tokens 1024` override is a serving-config choice and
  is deliberately NOT applied (design doc §10/§12).
  A CPU-backend variant (the backend-noise yardstick) is the same
  file with `cp.use_gpu = false`.
  Two input routes: an image file (stb_image decode, the serving
  path) or `--rgb <raw.rgb> <w> <h>` (byte-identical pixels via
  `mtmd_bitmap_init`, bypassing decode).
  Build:
  `g++ -std=c++17 -O2 -I<fork>/include -I<fork>/ggml/include -I<fork>/tools/mtmd mtmd_dump.cpp -o mtmd_dump -L<fork>/build/bin -Wl,-rpath,<fork>/build/bin -lmtmd -lllama`
  with `LD_LIBRARY_PATH=<fork>/build/bin:/usr/local/cuda/lib64`.
  Note: this fork's `mtmd_input_text` has a `text_len` field; it must
  be set or `mtmd_tokenize` fails with `std::bad_alloc`.
- Barbatos side: the env-gated test
  `dump_live_tower_embeddings_for_parity` in
  `crates/barbatos-core/src/qwen4/vision_preprocess.rs`
  (`BARBATOS_TEST_VISION_PACK` + `BARBATOS_TEST_VISION_DUMP`, input
  via `BARBATOS_TEST_VISION_IMAGE` or `BARBATOS_TEST_VISION_RGB` +
  `_RGB_W`/`_RGB_H`). Writes the same VDMP format, plus a
  `.patches` VDMP of the preprocessed patch tensor.
- `gen_test_images.py` — deterministic (pure-stdlib) generators for
  the two canonical synthetics (checkerboard 256x192, gradient
  320x256; PNG + raw RGB). The additional probe images used in §12
  (larger gradients, axis-isolation and solid-gray images, photo
  crops/resizes) were generated with the same functions plus PIL;
  each is described where it is used in §12.
- `compare.py` — token-count/grid gate, then per-token cosine
  similarity and absolute-difference statistics.

Dumps are build artifacts and are not committed; regenerate them by
running both sides on the same inputs.
