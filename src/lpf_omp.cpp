// lpf_omp.cpp - OpenMP low pass filter, ksize x ksize averaging kernel. Rows are split among threads.
// Usage: lpf_omp <input> <output> <threads> [ksize=3]
#include "common.h"
#include <omp.h>
#include <chrono>

int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) {
        std::fprintf(stderr, "Usage: %s <input> <output> <threads> [ksize=3, odd]\n", argv[0]);
        return 1;
    }
    int threads;
    if (!parseIntArg(argv[3], "threads", 1, MAX_THREADS, &threads)) return 1;
    int ksize;
    if (!parseKsize(argc == 5 ? argv[4] : nullptr, &ksize)) return 1;
    if (!checkOutputFormat(argv[2])) return 1;
    const int R = ksize / 2;
    omp_set_num_threads(threads);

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

    // Timed with std::chrono::steady_clock, not omp_get_wtime(): with MinGW's libgomp
    // on Windows omp_get_wtime() has only 1 ms resolution (omp_get_wtick() = 0.001).
    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel
    {
        std::vector<const unsigned char*> rows(ksize);        // one per thread -> private
        #pragma omp for schedule(static)
        for (int y = 0; y < h; ++y) {
            for (int ky = 0; ky < ksize; ++ky)
                rows[ky] = in + (size_t)clampi(y + ky - R, 0, h - 1) * rowBytes;
            filterRow(rows.data(), out + (size_t)y * rowBytes, w, c, k.data(), ksize);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    bool ok = saveImage(argv[2], out, w, h, c);
    std::printf("OpenMP (%d threads): %dx%d, %d channel(s), kernel %dx%d, filter time %.3f ms\n",
                threads, w, h, c, ksize, ksize, ms);
    std::printf("RESULT omp %d %d %d %d %.3f %.3f %d\n", w, h, c, threads, ms, ms, ksize);

    stbi_image_free(in);
    std::free(out);
    return ok ? 0 : 1;
}
