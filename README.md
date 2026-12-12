## MPI + CUDA

На кластере имеется поддержка `MPIX_CUDA_AWARE_SUPPORT` для передачи данных напрямую между GPU. 
Используйте `CPPFLAGS=-DVERBOSE` для отображения выбранного способа передачи данных.
`-DFORCE_HOST_TRANSFER` для передачи данных через хост.

```sh
make Solver_mpi_cuda ARCH=sm_60
mpirun -gpu -np 2 ./Solver_mpi_cuda 128 1 1 1 0.01 20
```

`#define CUDA_ALLOW_GPU_SHARING` повзовляет использовать один девайс для множества процессов, для отладки.

```sh
make -B Solver_mpi_cuda ARCH=sm_120 CPPFLAGS='-DCUDA_ALLOW_GPU_SHARING -DVERBOSE'
CUDA_VISIBLE_DEVICES=0 mpirun -np 2 ./Solver_mpi_cuda 128 1 1 1 0.01 20
```
