// common.h - shared by lpf_seq, lpf_omp and lpf_mpi.
// Image IO (stb), the ksize x ksize averaging kernel, and the per-row convolution
// filterRow() that all three versions call, so their outputs are identical.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <algorithm>
#include <vector>

// Each program defines STB_IMAGE_IMPLEMENTATION / STB_IMAGE_WRITE_IMPLEMENTATION
// exactly once: here, because every program includes common.h from one .cpp file.
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image.h"
#include "stb_image_write.h"

// Kernel size is chosen at run time (bonus). It must be odd so the kernel has a centre.
// Radius R = ksize / 2 = number of halo rows/cols needed on each side.
const int DEFAULT_KSIZE = 3;

// Parse an optional kernel-size argument. Returns false (and prints why) if invalid.
inline bool parseKsize(const char* arg, int* ksize) {
    *ksize = arg ? std::atoi(arg) : DEFAULT_KSIZE;
    if (*ksize < 1 || *ksize % 2 == 0) {
        std::fprintf(stderr, "Error: kernel size must be an odd number >= 1 (got '%s')\n", arg);
        return false;
    }
    return true;
}

// Build the averaging (box) kernel: ksize*ksize weights, every weight = 1/(ksize*ksize).
inline std::vector<float> makeKernel(int ksize) {
    return std::vector<float>((size_t)ksize * ksize, 1.0f / (ksize * ksize));
}

// Clamp v into [lo, hi]. Used for border replication.
inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Filter one output row.
//   rows[ky] = pointer to the input row lying under kernel row ky (ky = 0..ksize-1).
//              The caller has already handled vertical borders (clamped rows).
//   out      = output row (width * channels bytes).
//   k        = ksize*ksize kernel weights.
// Columns are clamped here (border replication). Every channel is filtered.
inline void filterRow(const unsigned char* const* rows, unsigned char* out,
                      int width, int channels, const float* k, int ksize) {
    const int R = ksize / 2;
    for (int x = 0; x < width; ++x) {
        for (int ch = 0; ch < channels; ++ch) {
            float sum = 0.0f;
            for (int ky = 0; ky < ksize; ++ky) {
                const unsigned char* row = rows[ky];
                for (int kx = 0; kx < ksize; ++kx) {
                    int sx = clampi(x + kx - R, 0, width - 1);
                    sum += k[ky * ksize + kx] * row[sx * channels + ch];
                }
            }
            int v = (int)(sum + 0.5f);
            out[x * channels + ch] = (unsigned char)clampi(v, 0, 255);
        }
    }
}

// Load an image keeping its original channel count (1, 2, 3 or 4).
// Returns nullptr on failure. Free with stbi_image_free().
inline unsigned char* loadImage(const char* path, int* w, int* h, int* c) {
    unsigned char* img = stbi_load(path, w, h, c, 0);
    if (!img) std::fprintf(stderr, "Error: cannot load '%s': %s\n", path, stbi_failure_reason());
    return img;
}

// Save as png / jpg / bmp depending on the file extension (default png).
inline bool saveImage(const char* path, const unsigned char* img, int w, int h, int c) {
    std::string p(path);
    std::string ext = p.size() >= 4 ? p.substr(p.size() - 4) : "";
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    int ok;
    if (ext == ".jpg" || ext == "jpeg") ok = stbi_write_jpg(path, w, h, c, img, 95);
    else if (ext == ".bmp")             ok = stbi_write_bmp(path, w, h, c, img);
    else                                ok = stbi_write_png(path, w, h, c, img, w * c);
    if (!ok) std::fprintf(stderr, "Error: cannot write '%s'\n", path);
    return ok != 0;
}
