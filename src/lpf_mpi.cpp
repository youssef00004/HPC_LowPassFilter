#include "common.h"
#include <mpi.h>
#include <algorithm>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    if (argc != 3 && argc != 4) {
        if (rank == 0) {
            std::fprintf(stderr, "Usage: mpiexec -n <P> %s <input> <output> [ksize=3, odd]\n", argv[0]);
        }
        MPI_Finalize();
        return 1;
    }


    int dims[4] = {0, 0, 0, 0};              
    unsigned char* img = nullptr;
    unsigned char* result = nullptr;         
    const char* ksizeArg = nullptr;
    if (argc == 4) {
        ksizeArg = argv[3];
    }
    if (rank == 0 && parseKsize(ksizeArg, &dims[3]) && checkOutputFormat(argv[2])) {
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
        if (!img) {
            dims[0] = 0;
        }
    }
    MPI_Bcast(dims, 4, MPI_INT, 0, MPI_COMM_WORLD);
    const int w = dims[0], h = dims[1], c = dims[2], ksize = dims[3];
    if (w == 0) {  
        MPI_Finalize();
        return 1;
    }
    const int R = ksize / 2;                 


    if (P > 1 && (h / P < R || h < P)) {
        if (rank == 0) {
            std::fprintf(stderr, "Error: image has %d rows but %d processes were started; "
                                 "each process needs at least %d row(s) for a %dx%d kernel. "
                                 "Use fewer processes.\n", h, P, std::max(R, 1), ksize, ksize);
        }
        if (img) {
            stbi_image_free(img);
        }
        std::free(result);
        MPI_Finalize();
        return 1;
    }

  
    const int rowBytes = w * c;
    std::vector<int> counts(P), displs(P);   
    for (int i = 0, off = 0; i < P; ++i) {
        int rows = h / P;
        if (i < h % P) {
            rows += 1;
        }
        counts[i] = rows * rowBytes;
        displs[i] = off;
        off += counts[i];
    }
    const int localRows = counts[rank] / rowBytes;

    
    std::vector<unsigned char> local((size_t)(localRows + 2 * R) * rowBytes);
    std::vector<unsigned char> localOut((size_t)localRows * rowBytes);
    unsigned char* own = local.data() + (size_t)R * rowBytes;              
    unsigned char* topHalo = local.data();                                
    unsigned char* botHalo = local.data() + (size_t)(R + localRows) * rowBytes; 

    std::vector<int> k = makeKernel(ksize);
    std::vector<const unsigned char*> rows(ksize);
    int up = rank - 1;
    if (rank == 0) {
        up = MPI_PROC_NULL;
    }
    int down = rank + 1;
    if (rank == P - 1) {
        down = MPI_PROC_NULL;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double tStart = MPI_Wtime();

  
    MPI_Scatterv(img, counts.data(), displs.data(), MPI_UNSIGNED_CHAR,
                 own, counts[rank], MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

   
    if (P > 1) {
        
        MPI_Sendrecv(own, R * rowBytes, MPI_UNSIGNED_CHAR, up, 0,
                     botHalo, R * rowBytes, MPI_UNSIGNED_CHAR, down, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
     
        MPI_Sendrecv(own + (size_t)(localRows - R) * rowBytes, R * rowBytes, MPI_UNSIGNED_CHAR, down, 1,
                     topHalo, R * rowBytes, MPI_UNSIGNED_CHAR, up, 1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    
    if (rank == 0) {
        for (int i = 0; i < R; ++i)
            std::memcpy(topHalo + (size_t)i * rowBytes, own, rowBytes);
    }
    if (rank == P - 1) {
        for (int i = 0; i < R; ++i)
            std::memcpy(botHalo + (size_t)i * rowBytes, own + (size_t)(localRows - 1) * rowBytes, rowBytes);
    }

   
    double tc0 = MPI_Wtime();
    for (int y = 0; y < localRows; ++y) {
        for (int ky = 0; ky < ksize; ++ky)          
            rows[ky] = local.data() + (size_t)(y + ky) * rowBytes;
        filterRow(rows.data(), localOut.data() + (size_t)y * rowBytes, w, c, k.data(), ksize);
    }
    double computeMs = (MPI_Wtime() - tc0) * 1000.0;

  
    MPI_Gatherv(localOut.data(), counts[rank], MPI_UNSIGNED_CHAR,
                result, counts.data(), displs.data(), MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

    double totalMs = (MPI_Wtime() - tStart) * 1000.0;
    double maxComputeMs = 0.0;
    MPI_Reduce(&computeMs, &maxComputeMs, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    int status = 0;
    if (rank == 0) {
        if (!saveImage(argv[2], result, w, h, c)) {
            status = 1;
        }
        std::printf("MPI (%d processes): %dx%d, %d channel(s), kernel %dx%d, total %.3f ms, "
                    "compute (max over ranks) %.3f ms\n", P, w, h, c, ksize, ksize, totalMs, maxComputeMs);
        std::printf("RESULT mpi %d %d %d %d %.3f %.3f %d\n", w, h, c, P, totalMs, maxComputeMs, ksize);
        stbi_image_free(img);
        std::free(result);
    }
    MPI_Finalize();
    return status;
}
