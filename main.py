"""ÇALIŞTIRMA KOMUTLARI
Farklı İşlemci Sayılarıyla Çalıştırma:
   1 İşlemci : mpirun -np 1 python3 main.py
   2 İşlemci : mpirun -np 2 python3 main.py
   4 İşlemci : mpirun -np 4 python3 main.py
   8 İşlemci : mpirun -np 8 python3 main.py
   16 İşlemci: mpirun -np 16 python3 main.py

Çekirdek sınırını aşmak için:
    mpirun --oversubscribe -np 16 python3 main.py
"""

from mpi4py import MPI
import numpy as np
import sys

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def read_matrix(filename):
    try:
        with open(filename, 'r') as f:
            lines = f.read().split()
    except FileNotFoundError:
        print(f"Hata: '{filename}' dosyasi bulunamadi!", file=sys.stderr)
        comm.Abort(1)
    except Exception as e:
        print(f"Hata: '{filename}' okunamadi: {e}", file=sys.stderr)
        comm.Abort(1)

    N = int(lines[0])
    values = list(map(float, lines[1:]))
    if len(values) != N * N:
        print(f"Hata: '{filename}' icinde beklenen {N*N} eleman var, "
              f"{len(values)} bulundu!", file=sys.stderr)
        comm.Abort(1)

    return N, np.array(values, dtype=np.float64).reshape(N, N)

if rank == 0:
    N_a, A = read_matrix("a.txt")
    N_b, B = read_matrix("b.txt")

    if N_a != N_b:
        print(f"Hata: Matris boyutlari eslesmiyor! A={N_a} B={N_b}", file=sys.stderr)
        comm.Abort(1)

    N = N_a
else:
    N = None
    A = None
    B = None

N = comm.bcast(N, root=0)

B = comm.bcast(B, root=0)

rows_per_proc = N // size
extra         = N % size

counts = [rows_per_proc + (1 if i < extra else 0) for i in range(size)]

if rank == 0:
    chunks = []
    start = 0
    for c in counts:
        chunks.append(A[start:start + c, :])
        start += c
else:
    chunks = None

local_A = comm.scatter(chunks, root=0)

comm.Barrier()
t_start = MPI.Wtime()

local_C = local_A @ B        

comm.Barrier()
t_end   = MPI.Wtime()

local_time    = t_end - t_start
parallel_time = comm.reduce(local_time, op=MPI.MAX, root=0)

result_chunks = comm.gather(local_C, root=0)

if rank == 0:
    C = np.vstack(result_chunks)

    print("=== MPI Matris Carpimi ===")
    print(f"Matris boyutu : {N} x {N}")
    print(f"Islemci sayisi: {size}")
    print(f"Paralel sure  : {parallel_time:.6f} saniye")
    print(f"C[0][0]       : {C[0][0]:.2f}  (dogrulama)")