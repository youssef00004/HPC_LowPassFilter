// lpf_seq.cpp - Sequential low pass filter (baseline), ksize x ksize averaging kernel.
// Usage: lpf_seq <input> <output> [ksize=3]
#include "common.h"
#include <chrono>

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::fprintf(stderr, "Usage: %s <input> <output> [ksize=3, odd]\n", argv[0]);
        return 1;
    }
    int ksize;
    if (!parseKsize(argc == 4 ? argv[3] : nullptr, &ksize)) return 1;
    if (!checkOutputFormat(argv[2])) return 1;
    const int R = ksize / 2;

    int w, h, c;
    unsigned char* in = loadImage(argv[1], &w, &h, &c);
    if (!in) return 1;

    const size_t rowBytes = (size_t)w * c;
    unsigned char* out = (unsigned char*)std::malloc(rowBytes * h);
    if (!out) {
        std::fprintf(stderr, "Error: out of memory (%zu bytes for the output image)\n", rowBytes * h);
        stbi_image_free(in);
        return 1;
    }
    std::vector<int> k = makeKernel(ksize);
    std::vector<const unsigned char*> rows(ksize);

    auto t0 = std::chrono::steady_clock::now();
    for (int y = 0; y < h; ++y) {
        for (int ky = 0; ky < ksize; ++ky)                    // clamped rows = border replication
            rows[ky] = in + (size_t)clampi(y + ky - R, 0, h - 1) * rowBytes;
        filterRow(rows.data(), out + (size_t)y * rowBytes, w, c, k.data(), ksize);
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    bool ok = saveImage(argv[2], out, w, h, c);
    std::printf("Sequential: %dx%d, %d channel(s), kernel %dx%d, filter time %.3f ms\n", w, h, c, ksize, ksize, ms);
    std::printf("RESULT seq %d %d %d 1 %.3f %.3f %d\n", w, h, c, ms, ms, ksize);

    stbi_image_free(in);
    std::free(out);
    return ok ? 0 : 1;
}
