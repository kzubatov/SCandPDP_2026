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

## Замеры времени

Для всех реализаций через `-DPROFILE`. 

```sh
make -B all ARCH=sm_60 HOST_COMP=mpicc CPPFLAGS=-DPROFILE
./Solver 128 1 1 1 0.01 20
OMP_NUM_THREADS=8 ./Solver_omp 128 1 1 1 0.01 20
mpirun -np 4 ./Solver_mpi 128 1 1 1 0.01 20
OMP_NUM_THREADS=4 mpirun -np 2 ./Solver_mpi_omp 128 1 1 1 0.01 20
mpirun -gpu -np 2 ./Solver_mpi_cuda 128 1 1 1 0.01 20
```

Процесс 0 печатает строки `profile <поле> <секунды>`. Время суммируется по вызовам внутри процесса, затем для каждого поля выбирается максимум по процессам. Неиспользуемые счётчики равны нулю. В сборках `TEST_CORRECTNESS` профилирование отключено.

| Поле | Описание |
|---|---|
| `total_root` | От входа в main до возврата из MPI_Finalize, включая сбор статистики |
| `init`, `cleanup`, `finalize_root` | Инициализация до готовности решателя, освобождение памяти и коммуникатора, завершение MPI |
| `solve` | Время от нулевого слоя до конца последнего шага, соответствует строке Total time |
| `zero_step`, `first_update`, `next_update` | Нулевой слой, обновление первого слоя, все последующие обновления. На CPU обновление включает вычисление погрешности |
| `mpi_post`, `mpi_wait`, `mpi_reduce` | Постановка обменов, MPI_Waitall, глобальная редукция погрешности |
| `gpu_memset`, `h2d_init` | Обнуление слоёв и загрузка таблиц синусов при инициализации |
| `pack`, `unpack`, `copy_plane` | Упаковка, распаковка и локальное копирование граней на GPU |
| `d2h_halo`, `h2d_halo` | Явные копирования граней через хост. Внутренние копирования MPI сюда не входят |
| `host_halo_sync` | Ожидание на CPU готовности буферов перед MPI_Isend |
| `halo_wait` | Интервал в compute_stream вокруг ожидания halos_ready |
| `reduce_error`, `reduce_partials`, `d2h_error` | Первый проход по сетке, последующие проходы редукции, возврат максимума на CPU |

Интервалы CUDA измеряются событиями в соответствующих потоках.
