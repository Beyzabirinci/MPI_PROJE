/*
 *  DERLEME VE ÇALIŞTIRMA KOMUTLARI
 * Derleme:
 *    mpicc main.c -o main
 *
 * Farklı İşlemci Sayılarıyla Çalıştırma:
 *    1 İşlemci : mpirun -np 1 ./main
 *    2 İşlemci : mpirun -np 2 ./main
 *    4 İşlemci : mpirun -np 4 ./main
 *    8 İşlemci : mpirun -np 8 ./main
 *    16 İşlemci: mpirun -np 16 ./main
 *
 * 16 işlemci fiziksel çekirdek sayını aşıyorsa :
 *      mpirun --oversubscribe -np 16 ./main 
 */

 #include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

int read_matrix(const char *filename, double **matrix, int *N) {
    FILE *f = fopen(filename, "r");
    if (!f) {
        fprintf(stderr, "Hata: '%s' dosyasi acilamadi!\n", filename);
        return -1;
    }
    if (fscanf(f, "%d", N) != 1) {
        fprintf(stderr, "Hata: Matris boyutu okunamadi!\n");
        fclose(f);
        return -1;
    }
    int n = *N;
    *matrix = (double *)malloc(n * n * sizeof(double));
    if (!*matrix) {
        fprintf(stderr, "Hata: Bellek ayrilamadi!\n");
        fclose(f);
        return -1;
    }
    for (int i = 0; i < n * n; i++) {
        if (fscanf(f, "%lf", &(*matrix)[i]) != 1) {
            fprintf(stderr, "Hata: Matris elemani okunamadi (index %d)!\n", i);
            fclose(f);
            return -1;
        }
    }
    fclose(f);
    return 0;
}

int main(int argc, char *argv[]) {
    int rank, size;
    int N = 0;
    double *A = NULL, *B = NULL, *C = NULL;
    double *local_A = NULL, *local_C = NULL;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (rank == 0) {
        if (read_matrix("a.txt", &A, &N) != 0) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        int N_b;
        if (read_matrix("b.txt", &B, &N_b) != 0) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (N != N_b) {
            fprintf(stderr, "Hata: Matris boyutlari eslesmiyor! A=%d B=%d\n", N, N_b);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        C = (double *)calloc(N * N, sizeof(double));
    }

    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank != 0) {
        B = (double *)malloc(N * N * sizeof(double));
    }

    MPI_Bcast(B, N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    int rows_per_proc = N / size;
    int extra        = N % size;

    int *sendcounts = (int *)malloc(size * sizeof(int));
    int *displs     = (int *)malloc(size * sizeof(int));
    int offset = 0;
    for (int i = 0; i < size; i++) {
        int rows = rows_per_proc + (i < extra ? 1 : 0);
        sendcounts[i] = rows * N;
        displs[i]     = offset;
        offset       += sendcounts[i];
    }

    int my_rows = rows_per_proc + (rank < extra ? 1 : 0);
    local_A = (double *)malloc(my_rows * N * sizeof(double));
    local_C = (double *)calloc(my_rows * N, sizeof(double));

    MPI_Scatterv(A, sendcounts, displs, MPI_DOUBLE,
                 local_A, my_rows * N, MPI_DOUBLE,
                 0, MPI_COMM_WORLD);

    double t_start = MPI_Wtime();

    for (int i = 0; i < my_rows; i++) {
        for (int k = 0; k < N; k++) {
            double a_ik = local_A[i * N + k];
            if (a_ik == 0.0) continue;
            for (int j = 0; j < N; j++) {
                local_C[i * N + j] += a_ik * B[k * N + j];
            }
        }
    }

    double t_end = MPI_Wtime();
    double local_time = t_end - t_start;

    double parallel_time;
    MPI_Reduce(&local_time, &parallel_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    MPI_Gatherv(local_C, my_rows * N, MPI_DOUBLE,
                C, sendcounts, displs, MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("=== MPI Matris Carpimi (C) ===\n");
        printf("Matris boyutu : %d x %d\n", N, N);
        printf("Islemci sayisi: %d\n", size);
        printf("Paralel sure  : %.6f saniye\n", parallel_time);
        printf("C[0][0]       : %.2f  (dogrulama)\n", C[0]);

        free(A);
        free(C);
    }

    free(B);
    free(local_A);
    free(local_C);
    free(sendcounts);
    free(displs);

    MPI_Finalize();
    return 0;
}
