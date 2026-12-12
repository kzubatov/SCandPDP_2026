## MPI + CUDA

Стандартный билд требует совпадения числа CUDA девайсов и числа MPI процессов.

```sh
make Solver_mpi_cuda ARCH=sm_60
mpirun -np 2 ./Solver_mpi_cuda 128 1 1 1 0.01 20
```

`#define CUDA_ALLOW_GPU_SHARING` повзовляет использовать один девайс для множества процессов, для отладки.

```sh
make -B Solver_mpi_cuda ARCH=sm_60 CPPFLAGS=-DCUDA_ALLOW_GPU_SHARING
CUDA_VISIBLE_DEVICES=0 mpirun -np 2 ./Solver_mpi_cuda 128 1 1 1 0.01 20
```
