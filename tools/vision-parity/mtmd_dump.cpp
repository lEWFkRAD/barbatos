// mtmd_dump — Phase 5 tower-parity reference harness (Barbatos vision).
//
// Loads the estate llama.cpp fork's mtmd stack exactly as the serving
// path does (same GGUF text model for tokenizer/n_embd, same
// mmproj-BF16.gguf, mtmd context defaults: image token limits read
// from metadata -> QWEN3VL fallback set_limit_image_tokens(8, 4096);
// NOTE: the estate launch script's --image-min-tokens 1024 override is
// a serving-config choice and is deliberately NOT applied here — the
// gate compares against the reference defaults that Barbatos's pinned
// preprocessing implements, design doc §10).
//
// Encodes ONE image through mtmd_tokenize + mtmd_encode_chunk and
// writes the post-merger tower embeddings (mtmd_get_output_embd) to a
// binary dump:
//
//   char[4] "VDMP", u32 rows, u32 width, u32 grid_nx, u32 grid_ny,
//   f32 rows*width (row-major)
//
// Usage:
//   mtmd_dump <model.gguf> <mmproj.gguf> <image-file> <out.bin>
//   mtmd_dump <model.gguf> <mmproj.gguf> --rgb <raw.rgb> <w> <h> <out.bin>
//
// The --rgb route feeds mtmd_bitmap_init() an in-memory RGB24 buffer,
// bypassing stb_image decode, so both implementations can be fed
// byte-identical pixels.

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void die(const char * msg) {
    fprintf(stderr, "mtmd_dump: %s\n", msg);
    exit(1);
}

static void write_dump(const char * path, const float * data, uint32_t rows, uint32_t width,
                       uint32_t nx, uint32_t ny) {
    FILE * f = fopen(path, "wb");
    if (!f) die("cannot open output file");
    const char magic[4] = {'V', 'D', 'M', 'P'};
    fwrite(magic, 1, 4, f);
    fwrite(&rows, 4, 1, f);
    fwrite(&width, 4, 1, f);
    fwrite(&nx, 4, 1, f);
    fwrite(&ny, 4, 1, f);
    fwrite(data, sizeof(float), (size_t) rows * width, f);
    fclose(f);
}

int main(int argc, char ** argv) {
    if (argc != 5 && argc != 8) {
        fprintf(stderr, "usage: %s <model> <mmproj> <image> <out>\n"
                        "       %s <model> <mmproj> --rgb <raw> <w> <h> <out>\n", argv[0], argv[0]);
        return 1;
    }
    const char * model_path  = argv[1];
    const char * mmproj_path = argv[2];
    const bool rgb_mode = strcmp(argv[3], "--rgb") == 0;
    const char * out_path = rgb_mode ? argv[7] : argv[4];

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;   // text model is only a tokenizer/n_embd source here
    // (this fork's llama_model_params has no use_mmap field; the
    // default load_mode is mmap, as the load log confirms)
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) die("failed to load text model");

    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = true;     // mirror the estate serving config (-ngl 999 for the stack)
    cp.warmup  = false;
    cp.n_threads = 8;
    // image_min_tokens / image_max_tokens stay at the default (-1):
    // read from metadata, else the QWEN3VL fallback (8, 4096) applies.
    mtmd_context * ctx = mtmd_init_from_file(mmproj_path, model, cp);
    if (!ctx) die("failed to init mtmd context");
    if (!mtmd_support_vision(ctx)) die("mtmd context does not support vision");

    mtmd_bitmap * bmp = nullptr;
    std::vector<uint8_t> rgb_buf;
    if (rgb_mode) {
        const char * raw_path = argv[4];
        const uint32_t w = (uint32_t) atoi(argv[5]);
        const uint32_t h = (uint32_t) atoi(argv[6]);
        FILE * f = fopen(raw_path, "rb");
        if (!f) die("cannot open raw rgb file");
        rgb_buf.resize((size_t) w * h * 3);
        if (fread(rgb_buf.data(), 1, rgb_buf.size(), f) != rgb_buf.size()) die("short raw rgb file");
        fclose(f);
        bmp = mtmd_bitmap_init(w, h, rgb_buf.data());
    } else {
        auto res = mtmd_helper_bitmap_init_from_file(ctx, argv[3], false, mtmd_helper_init_opt_default());
        bmp = res.bitmap;
    }
    if (!bmp) die("failed to load bitmap");

    mtmd_input_text text;
    text.text         = mtmd_default_marker();
    text.text_len     = strlen(text.text);
    text.add_special  = false;
    text.parse_special = true;

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bitmaps[1] = {bmp};
    const int32_t trc = mtmd_tokenize(ctx, chunks, &text, bitmaps, 1);
    if (trc != 0) { fprintf(stderr, "mtmd_tokenize rc=%d", trc); die("mtmd_tokenize failed"); }

    const int n_embd = llama_model_n_embd_inp(model);
    bool dumped = false;
    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    for (size_t i = 0; i < n_chunks; i++) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
        if (mtmd_encode_chunk(ctx, chunk) != 0) die("mtmd_encode_chunk failed");
        const mtmd_image_tokens * itoks = mtmd_input_chunk_get_tokens_image(chunk);
        const uint32_t rows = (uint32_t) mtmd_image_tokens_get_n_tokens(itoks);
        uint32_t nx = 0, ny = 0;
        // grid extents from the decoder positions (max x/y + 1)
        for (uint32_t t = 0; t < rows; t++) {
            const mtmd_decoder_pos p = mtmd_image_tokens_get_decoder_pos(itoks, 0, t);
            if (p.x + 1 > nx) nx = p.x + 1;
            if (p.y + 1 > ny) ny = p.y + 1;
        }
        const float * embd = mtmd_get_output_embd(ctx);
        if (!embd) die("mtmd_get_output_embd returned null");
        write_dump(out_path, embd, rows, (uint32_t) n_embd, nx, ny);
        printf("rows=%u width=%d grid=%ux%u out=%s\n", rows, n_embd, nx, ny, out_path);
        dumped = true;
    }
    if (!dumped) die("no image chunk produced");

    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bmp);
    mtmd_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
