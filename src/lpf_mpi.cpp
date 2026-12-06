// lpf_mpi.cpp - MPI low pass filter, ksize x ksize averaging kernel.
// Rows are split among processes with MPI_Scatterv, each process exchanges
// R = ksize/2 halo rows with its neighbours (MPI_Sendrecv), filters its rows, and the
// result is collected on rank 0 with MPI_Gatherv.
// Usage: mpiexec -n <P> lpf_mpi <input> <output> [ksize=3]
#include "common.h"
#include <mpi.h>
#include <vector>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    if (argc != 3 && argc != 4) {
        if (rank == 0) std::fprintf(stderr, "Usage: mpiexec -n <P> %s <input> <output> [ksize=3, odd]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    // ---- Rank 0 parses the arguments, reads the image, allocates the result buffer
    //      and broadcasts w, h, c, ksize ----
    int dims[4] = {0, 0, 0, 0};              // w, h, c, ksize  (w = 0 means an error on rank 0)
    unsigned char* img = nullptr;
    unsigned char* result = nullptr;         // full output image, rank 0 only
    if (rank == 0 && parseKsize(argc == 4 ? argv[3] : nullptr, &dims[3]) && checkOutputFormat(argv[2])) {
        img = loadImage(argv[1], &dims[0], &dims[1], &dims[2]);
        if (img) {
            size_t bytes = (size_t)dims[0] * dims[1] * dims[2];
            result = (unsigned char*)std::malloc(bytes);
            if (!result) {
                std::fprintf(stderr, "Error: out of memory (%zu bytes for the output image)\n", bytes);
                stbi_image_free(img);
                img = nullptr;
            }
        }
        if (!img) dims[0] = 0;
    }
    MPI_Bcast(dims, 4, MPI_INT, 0, MPI_COMM_WORLD);
    const int w = dims[0], h = dims[1], c = dims[2], ksize = dims[3];
    if (w == 0) { MPI_Finalize(); return 1; }  // every rank leaves together: no deadlock
    const int R = ksize / 2;                 // halo rows needed on each side

    // With several processes every rank needs at least R rows (and at least 1), so the
    // R rows it sends to a neighbour exist. With one process there is no halo exchange
    // (borders are replicated locally), so any image size works.
    if (P > 1 && (h / P < R || h < P)) {
        if (rank == 0)
            std::fprintf(stderr, "Error: image has %d rows but %d processes were started; "
                                 "each process needs at least %d row(s) for a %dx%d kernel. "
                                 "Use fewer processes.\n", h, P, std::max(R, 1), ksize, ksize);
        if (img) stbi_image_free(img);
        std::free(result);
        MPI_Finalize();
        return 1;
    }

    // ---- Row distribution: first (h % P) ranks get one extra row ----
    const int rowBytes = w * c;
    std::vector<int> counts(P), displs(P);   // in bytes, for Scatterv/Gatherv
    for (int i = 0, off = 0; i < P; ++i) {
        int rows = h / P + (i < h % P ? 1 : 0);
        counts[i] = rows * rowBytes;
        displs[i] = off;
        off += counts[i];
    }
    const int localRows = counts[rank] / rowBytes;

    // Local buffer: R halo rows + localRows own rows + R halo rows.
    std::vector<unsigned char> local((size_t)(localRows + 2 * R) * rowBytes);
    std::vector<unsigned char> localOut((size_t)localRows * rowBytes);
    unsigned char* own = local.data() + (size_t)R * rowBytes;              // first own row
    unsigned char* topHalo = local.data();                                  // R rows above
    unsigned char* botHalo = local.data() + (size_t)(R + localRows) * rowBytes; // R rows below

    std::vector<int> k = makeKernel(ksize);
    std::vector<const unsigned char*> rows(ksize);
    const int up = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    const int down = (rank == P - 1) ? MPI_PROC_NULL : rank + 1;

    MPI_Barrier(MPI_COMM_WORLD);
    double tStart = MPI_Wtime();

    // ---- 1. Scatter rows ----
    MPI_Scatterv(img, counts.data(), displs.data(), MPI_UNSIGNED_CHAR,
                 own, counts[rank], MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

    // ---- 2. Halo exchange (R rows each way); nothing to exchange with one process ----
    if (P > 1) {
        // Send my first R rows up, receive my bottom halo from below.
        MPI_Sendrecv(own, R * rowBytes, MPI_UNSIGNED_CHAR, up, 0,
                     botHalo, R * rowBytes, MPI_UNSIGNED_CHAR, down, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        // Send my last R rows down, receive my top halo from above.
        MPI_Sendrecv(own + (size_t)(localRows - R) * rowBytes, R * rowBytes, MPI_UNSIGNED_CHAR, down, 1,
                     topHalo, R * rowBytes, MPI_UNSIGNED_CHAR, up, 1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    // Image border: replicate the first / last image row (same as global clamping).
    if (rank == 0)
        for (int i = 0; i < R; ++i)
            std::memcpy(topHalo + (size_t)i * rowBytes, own, rowBytes);
    if (rank == P - 1)
        for (int i = 0; i < R; ++i)
            std::memcpy(botHalo + (size_t)i * rowBytes, own + (size_t)(localRows - 1) * rowBytes, rowBytes);

    // ---- 3. Compute ----
    double tc0 = MPI_Wtime();
    for (int y = 0; y < localRows; ++y) {
        for (int ky = 0; ky < ksize; ++ky)          // local row y+ky = global row (y - R + ky)
            rows[ky] = local.data() + (size_t)(y + ky) * rowBytes;
        filterRow(rows.data(), localOut.data() + (size_t)y * rowBytes, w, c, k.data(), ksize);
    }
    double computeMs = (MPI_Wtime() - tc0) * 1000.0;

    // ---- 4. Gather results on rank 0 ----
    MPI_Gatherv(localOut.data(), counts[rank], MPI_UNSIGNED_CHAR,
                result, counts.data(), displs.data(), MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

    double totalMs = (MPI_Wtime() - tStart) * 1000.0;
    double maxComputeMs = 0.0;
    MPI_Reduce(&computeMs, &maxComputeMs, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    int status = 0;
    if (rank == 0) {
        if (!saveImage(argv[2], result, w, h, c)) status = 1;
        std::printf("MPI (%d processes): %dx%d, %d channel(s), kernel %dx%d, total %.3f ms, "
                    "compute (max over ranks) %.3f ms\n", P, w, h, c, ksize, ksize, totalMs, maxComputeMs);
        std::printf("RESULT mpi %d %d %d %d %.3f %.3f %d\n", w, h, c, P, totalMs, maxComputeMs, ksize);
        stbi_image_free(img);
        std::free(result);
    }
    MPI_Finalize();
    return status;
}
