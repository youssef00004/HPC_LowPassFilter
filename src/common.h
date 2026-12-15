#pragma once

#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <cerrno>
#include <climits>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION

#include "stb_image.h"
#include "stb_image_write.h"

const int DEFAULT_KSIZE = 3;

// Cap at 255 so the per-pixel int sum (255 * ksize^2) stays well below INT_MAX
const int MAX_KSIZE = 255;
static_assert(255LL * MAX_KSIZE * MAX_KSIZE + (MAX_KSIZE * MAX_KSIZE) / 2 <= INT_MAX,
              "pixel sum of the largest kernel must fit in an int");

const int MAX_THREADS = 1024;

inline bool parseIntArg(const char* arg, const char* name, int lo, int hi, int* value) {
    if (arg == nullptr || *arg == '\0' || std::isspace((unsigned char)*arg)) {
        const char* shown = "";
        if (arg != nullptr) {
            shown = arg;
        }
        std::fprintf(stderr, "Error: %s must be an integer in [%d, %d] (got '%s')\n",
                     name, lo, hi, shown);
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

inline bool parseKsize(const char* arg, int* ksize) {
    if (arg == nullptr) {
        *ksize = DEFAULT_KSIZE;
        return true;
    }
    if (!parseIntArg(arg, "kernel size", 1, MAX_KSIZE, ksize)) {
        return false;
    }
    if (*ksize % 2 == 0) {
        std::fprintf(stderr, "Error: kernel size must be odd (got '%s')\n", arg);
        return false;
    }
    return true;
}

// Box filter weights are all 1; division by ksize^2 happens once per pixel in filterRow()
inline std::vector<int> makeKernel(int ksize) {
    return std::vector<int>((size_t)ksize * ksize, 1);
}


inline int clampi(int v, int lo, int hi) {
    if (v < lo) {
        return lo;
    } else if (v > hi) {
        return hi;
    } else {
        return v;
    }
}

// rows[0..ksize-1] must already be clamped vertically by the caller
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


inline unsigned char* loadImage(const char* path, int* w, int* h, int* c) {
    unsigned char* img = stbi_load(path, w, h, c, 0);
    if (!img) {
        std::fprintf(stderr, "Error: cannot load '%s': %s\n", path, stbi_failure_reason());
    }
    return img;
}


inline std::string fileExtension(const char* path) {
    std::string p(path);
    size_t dot = p.find_last_of('.');
    size_t slash = p.find_last_of("/\\");
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) {
        return "";
    }
    std::string ext = p.substr(dot);
    for (char& ch : ext) {
        ch = (char)std::tolower((unsigned char)ch);
    }
    return ext;
}


inline bool checkOutputFormat(const char* path) {
    std::string ext = fileExtension(path);
    if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp") {
        return true;
    }
    std::fprintf(stderr, "Error: unsupported output format '%s' in '%s' "
                         "(use .png, .jpg, .jpeg or .bmp)\n", ext.c_str(), path);
    return false;
}


inline bool saveImage(const char* path, const unsigned char* img, int w, int h, int c) {
    std::string ext = fileExtension(path);
    int ok = 0;
    if (ext == ".jpg" || ext == ".jpeg") {
        ok = stbi_write_jpg(path, w, h, c, img, 95);
    } else if (ext == ".bmp") {
        ok = stbi_write_bmp(path, w, h, c, img);
    } else if (ext == ".png") {
        ok = stbi_write_png(path, w, h, c, img, w * c);
    }
    if (!ok) {
        std::fprintf(stderr, "Error: cannot write '%s'\n", path);
    }
    return ok != 0;
}
