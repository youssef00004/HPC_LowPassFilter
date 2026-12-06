// common.h - shared by lpf_seq, lpf_omp and lpf_mpi.
// Image IO (stb), the ksize x ksize averaging kernel, and the per-row convolution
// filterRow() that all three versions call, so their outputs are identical.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <cerrno>
#include <climits>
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

// Largest accepted kernel size (radius 127). Why 255:
//  * the per-pixel sum is an int: at most 255 * ksize^2 (+ ksize^2/2 for rounding) =
//    16.6 million for ksize = 255, far below INT_MAX (checked at compile time below);
//  * cost is ksize^2 operations per pixel and channel (65025 at 255), so larger kernels
//    would run for many minutes even on small images;
//  * the MPI version needs every process to hold >= ksize/2 rows, so huge kernels
//    only work with very few processes anyway.
const int MAX_KSIZE = 255;
static_assert(255LL * MAX_KSIZE * MAX_KSIZE + (MAX_KSIZE * MAX_KSIZE) / 2 <= INT_MAX,
              "pixel sum of the largest kernel must fit in an int");

// Largest accepted OpenMP thread count: far above the core count of any test machine,
// small enough that the OS can always create the team.
const int MAX_THREADS = 1024;

// Strictly parse a whole decimal integer in [lo, hi] (no trailing text, no spaces,
// no decimals, no overflow). Returns false (and prints why) if invalid.
inline bool parseIntArg(const char* arg, const char* name, int lo, int hi, int* value) {
    if (arg == nullptr || *arg == '\0' || std::isspace((unsigned char)*arg)) {
        std::fprintf(stderr, "Error: %s must be an integer in [%d, %d] (got '%s')\n",
                     name, lo, hi, arg ? arg : "");
        return false;
    }
    errno = 0;
    char* end = nullptr;
    long v = std::strtol(arg, &end, 10);
    if (*end != '\0' || errno == ERANGE || v < lo || v > hi) {
        std::fprintf(stderr, "Error: %s must be an integer in [%d, %d] (got '%s')\n", name, lo, hi, arg);
        return false;
    }
    *value = (int)v;
    return true;
}

// Parse an optional kernel-size argument (nullptr = default 3).
// Returns false (and prints why) if invalid.
inline bool parseKsize(const char* arg, int* ksize) {
    if (arg == nullptr) {
        *ksize = DEFAULT_KSIZE;
        return true;
    }
    if (!parseIntArg(arg, "kernel size", 1, MAX_KSIZE, ksize)) return false;
    if (*ksize % 2 == 0) {
        std::fprintf(stderr, "Error: kernel size must be odd (got '%s')\n", arg);
        return false;
    }
    return true;
}

// Build the averaging (box) kernel K = (1 / ksize^2) * ones(ksize, ksize).
// The weights are stored as integers (all 1) and the division by their sum
// (ksize^2) is done once per output pixel in filterRow(), so the result is exact.
inline std::vector<int> makeKernel(int ksize) {
    return std::vector<int>((size_t)ksize * ksize, 1);
}

// Clamp v into [lo, hi]. Used for border replication.
inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Filter one output row.
//   rows[ky] = pointer to the input row lying under kernel row ky (ky = 0..ksize-1).
//              The caller has already handled vertical borders (clamped rows).
//   out      = output row (width * channels bytes).
//   k        = ksize*ksize integer kernel weights (all 1 for the box filter).
// Columns are clamped here (border replication). Every channel is filtered.
// output = round(sum / n) with n = ksize^2, computed exactly in integers:
// (sum + n/2) / n. n is odd, so a mean never ends in exactly .5 and this is the
// nearest integer. sum <= 255 * n, so the result is always <= 255.
inline void filterRow(const unsigned char* const* rows, unsigned char* out,
                      int width, int channels, const int* k, int ksize) {
    const int R = ksize / 2;
    const int n = ksize * ksize;
    for (int x = 0; x < width; ++x) {
        for (int ch = 0; ch < channels; ++ch) {
            int sum = 0;
            for (int ky = 0; ky < ksize; ++ky) {
                const unsigned char* row = rows[ky];
                for (int kx = 0; kx < ksize; ++kx) {
                    int sx = clampi(x + kx - R, 0, width - 1);
                    sum += k[ky * ksize + kx] * row[sx * channels + ch];
                }
            }
            out[x * channels + ch] = (unsigned char)((sum + n / 2) / n);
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

// Lower-case extension of the file name, including the dot (".png"), or "" if none.
inline std::string fileExtension(const char* path) {
    std::string p(path);
    size_t dot = p.find_last_of('.');
    size_t slash = p.find_last_of("/\\");
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) return "";
    std::string ext = p.substr(dot);
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char ch) { return (char)std::tolower(ch); });
    return ext;
}

// Output formats this program can write: .png, .jpg / .jpeg, .bmp (case-insensitive).
// Checked before any work is done, so a bad output name fails immediately.
inline bool checkOutputFormat(const char* path) {
    std::string ext = fileExtension(path);
    if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp") return true;
    std::fprintf(stderr, "Error: unsupported output format '%s' in '%s' "
                         "(use .png, .jpg, .jpeg or .bmp)\n", ext.c_str(), path);
    return false;
}

// Save as png / jpg / bmp depending on the file extension (checked by checkOutputFormat).
inline bool saveImage(const char* path, const unsigned char* img, int w, int h, int c) {
    std::string ext = fileExtension(path);
    int ok = 0;
    if (ext == ".jpg" || ext == ".jpeg") ok = stbi_write_jpg(path, w, h, c, img, 95);
    else if (ext == ".bmp")              ok = stbi_write_bmp(path, w, h, c, img);
    else if (ext == ".png")              ok = stbi_write_png(path, w, h, c, img, w * c);
    if (!ok) std::fprintf(stderr, "Error: cannot write '%s'\n", path);
    return ok != 0;
}
