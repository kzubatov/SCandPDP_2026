#include "solver_internal.h"
#include "helpers.h"

#include <mpi-ext.h>

#include <limits.h>
#include <stdio.h>
#include <stdint.h>

enum
{
  WARP_SIZE = 32,
  WARPS_PER_BLOCK = 4,
  REDUCE_NUM_PER_THREAD = 32,
  REDUCE_THREADS = 128,
  HALO_THREADS = 128,
  MAX_HALO_REQUESTS = 2 * FACE_COUNT + AXIS_COUNT
};

struct DeviceGrid
{
  INT size[AXIS_COUNT];
  int halo_prev[AXIS_COUNT];
  FLOAT* sin_axis[AXIS_COUNT];
};

struct DevicePlane
{
  size_t offset, row_stride, col_stride, width;
};

struct HaloFace
{
  DevicePlane send, recv;
  FLOAT* device_send;
  FLOAT* device_recv;
  FLOAT* host_send;
  FLOAT* host_recv;
  int count;
};

struct SolverBackend
{
  const struct SolverDomain* domain;
  DeviceGrid grid;
  FLOAT* current;
  FLOAT* other;
  FLOAT* partial[2];
  FLOAT* host_error;
  INT step;
  cudaStream_t compute_stream, halo_stream;
  cudaEvent_t halos_ready;
  HaloFace halo[FACE_COUNT];
  MPI_Request requests[MAX_HALO_REQUESTS];
  int rank, request_count;
  bool has_remote_sends;
#ifdef SOLVER_PROFILE
  struct Interval
  {
    cudaEvent_t start, end;
    ProfileField field;
  } intervals[5 * FACE_COUNT + 8];
  int used;
#endif
};

static void abort_job(void)
{
  MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
}

static void _HandleError(cudaError_t err, int line)
{
  if (err != cudaSuccess)
  {
    fprintf(stderr, "Error %s, line %d\n", cudaGetErrorString(err), line);
    abort_job();
  }
}

#define CUDA_CHECK(err) (_HandleError((err), __LINE__))

#ifdef SOLVER_PROFILE
static void gpu_begin(SolverBackend* backend, cudaStream_t stream, ProfileField field)
{
  if (backend->used >= (int)(sizeof(backend->intervals) / sizeof(backend->intervals[0])))
  {
    fprintf(stderr, "CUDA profile interval capacity exceeded\n");
    abort_job();
  }
  SolverBackend::Interval& interval = backend->intervals[backend->used];
  interval.field = field;
  CUDA_CHECK(cudaEventRecord(interval.start, stream));
}

static void gpu_end(SolverBackend* backend, cudaStream_t stream)
{
  CUDA_CHECK(cudaEventRecord(backend->intervals[backend->used++].end, stream));
}

// The compute stream has already waited for the halo stream at the end of a step.
static void collect_intervals(SolverBackend* backend)
{
  for (int i = 0; i < backend->used; ++i)
  {
    const SolverBackend::Interval& interval = backend->intervals[i];
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, interval.start, interval.end));
    profile_seconds[interval.field] += ms * 1e-3;
  }
  backend->used = 0;
}
#define GPU_BEGIN(stream, field) gpu_begin(backend, backend->stream, field)
#define GPU_END(stream) gpu_end(backend, backend->stream)
#else
#define GPU_BEGIN(stream, field) ((void)0)
#define GPU_END(stream) ((void)0)
#endif

static bool mpi_supports_cuda(void)
{
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
  return MPIX_Query_cuda_support() == 1;
#else
  return false;
#endif
}

static bool select_halo_transfer(int rank)
{
  const bool supported = mpi_supports_cuda();
#ifdef FORCE_HOST_TRANSFER
  const bool forced = true;
#else
  const bool forced = false;
#endif
  const bool direct = !forced && supported;
  if (rank == 0)
  {
    PRINT_VERBOSE(
      "CUDA buffer support in MPI: %s. Halo transfer: %s%s\n",
      supported ? "available" : "unavailable",
      direct ? "device buffers" : "pinned host buffers",
      forced ? " (FORCE_HOST_TRANSFER)" : "");
  }
  return direct;
}

static void select_device(MPI_Comm comm)
{
  int rank, size, node_size;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);

  MPI_Comm node_comm;
  MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
  MPI_Comm_size(node_comm, &node_size);
  MPI_Comm_free(&node_comm);

  if (node_size != size)
  {
    fprintf(
      stderr,
      "CUDA solver requires all MPI ranks on a single node (rank %d: %d of %d on this node)\n",
      rank,
      node_size,
      size);
    abort_job();
  }

  int gpu_count;
  CUDA_CHECK(cudaGetDeviceCount(&gpu_count));
  if (gpu_count == 0)
  {
    fprintf(stderr, "MPI rank %d cannot see any CUDA devices\n", rank);
    abort_job();
  }

#ifdef CUDA_ALLOW_GPU_SHARING
  const int device = rank % gpu_count;
#else
  if (gpu_count != size)
  {
    fprintf(stderr, "MPI rank %d sees %d GPUs for %d MPI ranks\n", rank, gpu_count, size);
    abort_job();
  }
  const int device = rank;
#endif

  CUDA_CHECK(cudaSetDevice(device));
}

static size_t ceil_div(size_t n, size_t d)
{
  return (n + d - 1) / d;
}

static dim3 grid_for_box(const struct SolverBox& box)
{
  return dim3(
    (unsigned int)ceil_div(box.end[2] - box.begin[2], WARP_SIZE),
    (unsigned int)ceil_div(box.end[1] - box.begin[1], WARPS_PER_BLOCK),
    (unsigned int)(box.end[0] - box.begin[0]));
}

static bool empty_box(const struct SolverBox& box)
{
  return box.begin[0] >= box.end[0] || box.begin[1] >= box.end[1] || box.begin[2] >= box.end[2];
}

static size_t box_cell_count(const SolverBox& box)
{
  if (empty_box(box))
    return 0;
  return (size_t)(box.end[0] - box.begin[0]) * (box.end[1] - box.begin[1]) *
    (box.end[2] - box.begin[2]);
}

static void create_halos(SolverBackend* backend, bool direct)
{
  const struct SolverDomain* domain = backend->domain;
  const size_t strides[] = {(size_t)domain->size[1] * domain->size[2], (size_t)domain->size[2], 1};
  for (int f = 0; f < FACE_COUNT; ++f)
  {
    const int axis = f / 2;
    const int row = axis == 0 ? 1 : 0;
    const int col = axis == 2 ? 1 : 2;
    const struct SolverFace& face = domain->faces[f];
    HaloFace& halo = backend->halo[f];
    const size_t start =
      domain->halo_prev[row] * strides[row] + domain->halo_prev[col] * strides[col];
    const size_t width = domain->owned[col];
    halo.send.offset = start + face.send_plane * strides[axis];
    halo.send.row_stride = strides[row];
    halo.send.col_stride = strides[col];
    halo.send.width = width;
    halo.recv.offset = start + face.recv_plane * strides[axis];
    halo.recv.row_stride = strides[row];
    halo.recv.col_stride = strides[col];
    halo.recv.width = width;

    const int wrap_to = f % 2 == 0 ? domain->wrap_send_to[axis] : MPI_PROC_NULL;
    const bool remote_send = (face.send_to != MPI_PROC_NULL && face.send_to != backend->rank) ||
      (wrap_to != MPI_PROC_NULL && wrap_to != backend->rank);
    const bool remote_recv = face.recv_from != MPI_PROC_NULL && face.recv_from != backend->rank;
    if (!remote_send && face.recv_from == MPI_PROC_NULL)
      continue;

    const size_t cells = (size_t)domain->owned[row] * width;
    if (cells > INT_MAX)
    {
      fprintf(stderr, "CUDA halo plane exceeds the MPI count limit\n");
      abort_job();
    }
    halo.count = (int)cells;
    const size_t bytes = cells * sizeof(FLOAT);
    if (remote_send)
    {
      CUDA_CHECK(cudaMalloc(&halo.device_send, bytes));
      if (!direct)
        CUDA_CHECK(cudaMallocHost(&halo.host_send, bytes));
      backend->has_remote_sends = true;
    }
    if (remote_recv)
    {
      CUDA_CHECK(cudaMalloc(&halo.device_recv, bytes));
      if (!direct)
        CUDA_CHECK(cudaMallocHost(&halo.host_recv, bytes));
    }
  }
}

SolverBackend* solver_backend_create(const struct SolverDomain* domain)
{
  select_device(domain->comm);
  SolverBackend* backend = (SolverBackend*)calloc(1, sizeof(*backend));
  if (backend == NULL)
  {
    fprintf(stderr, "Memory allocation failed for CUDA backend\n");
    abort_job();
  }
  backend->domain = domain;
  MPI_Comm_rank(domain->comm, &backend->rank);
  const bool direct = select_halo_transfer(backend->rank);
  CUDA_CHECK(cudaStreamCreateWithFlags(&backend->compute_stream, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&backend->halo_stream, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&backend->halos_ready, cudaEventDisableTiming));
#ifdef SOLVER_PROFILE
  {
    const size_t num = sizeof(backend->intervals) / sizeof(backend->intervals[0]);
    for (size_t i = 0; i < num; ++i)
    {
      CUDA_CHECK(cudaEventCreate(&backend->intervals[i].start));
      CUDA_CHECK(cudaEventCreate(&backend->intervals[i].end));
    }
  }
#endif
  size_t layer_bytes = sizeof(FLOAT);
  for (int d = 0; d < AXIS_COUNT; ++d)
  {
    const size_t extent = domain->size[d];
    if (extent > SIZE_MAX / layer_bytes)
    {
      fprintf(stderr, "CUDA grid size exceeds the address space\n");
      abort_job();
    }
    layer_bytes *= extent;
    backend->grid.size[d] = domain->size[d];
    backend->grid.halo_prev[d] = domain->halo_prev[d];

    const size_t sample_bytes = domain->owned[d] * sizeof(FLOAT);
    CUDA_CHECK(cudaMalloc(&backend->grid.sin_axis[d], sample_bytes));
    GPU_BEGIN(compute_stream, STAT_h2d_init);
    CUDA_CHECK(cudaMemcpyAsync(
      backend->grid.sin_axis[d],
      domain->sin_axis[d],
      sample_bytes,
      cudaMemcpyHostToDevice,
      backend->compute_stream));
    GPU_END(compute_stream);
  }

  CUDA_CHECK(cudaMalloc(&backend->current, layer_bytes));
  CUDA_CHECK(cudaMalloc(&backend->other, layer_bytes));
  GPU_BEGIN(compute_stream, STAT_gpu_memset);
  CUDA_CHECK(cudaMemsetAsync(backend->current, 0, layer_bytes, backend->compute_stream));
  CUDA_CHECK(cudaMemsetAsync(backend->other, 0, layer_bytes, backend->compute_stream));
  GPU_END(compute_stream);
  CUDA_CHECK(cudaMallocHost(&backend->host_error, sizeof(FLOAT)));
  create_halos(backend, direct);

  backend->partial[0] = NULL;
  backend->partial[1] = NULL;
  const size_t partial_count = ceil_div(box_cell_count(domain->update), REDUCE_NUM_PER_THREAD);
  if (partial_count != 0)
  {
    CUDA_CHECK(cudaMalloc(&backend->partial[0], partial_count * sizeof(FLOAT)));
    if (partial_count > 1)
      CUDA_CHECK(cudaMalloc(
        &backend->partial[1], ceil_div(partial_count, REDUCE_NUM_PER_THREAD) * sizeof(FLOAT)));
  }
#ifdef SOLVER_PROFILE
  CUDA_CHECK(cudaStreamSynchronize(backend->compute_stream));
  collect_intervals(backend);
#endif
  return backend;
}

void solver_backend_destroy(SolverBackend* backend)
{
  for (int f = 0; f < FACE_COUNT; ++f)
  {
    HaloFace& halo = backend->halo[f];
    if (halo.host_send != NULL)
      CUDA_CHECK(cudaFreeHost(halo.host_send));
    if (halo.host_recv != NULL)
      CUDA_CHECK(cudaFreeHost(halo.host_recv));
    CUDA_CHECK(cudaFree(halo.device_send));
    CUDA_CHECK(cudaFree(halo.device_recv));
  }
  for (int d = 0; d < AXIS_COUNT; ++d)
    CUDA_CHECK(cudaFree(backend->grid.sin_axis[d]));
  CUDA_CHECK(cudaFree(backend->partial[1]));
  CUDA_CHECK(cudaFree(backend->partial[0]));
  CUDA_CHECK(cudaFreeHost(backend->host_error));
  CUDA_CHECK(cudaFree(backend->other));
  CUDA_CHECK(cudaFree(backend->current));
#ifdef SOLVER_PROFILE
  {
    const size_t num = sizeof(backend->intervals) / sizeof(backend->intervals[0]);
    for (size_t i = 0; i < num; ++i)
    {
      CUDA_CHECK(cudaEventDestroy(backend->intervals[i].start));
      CUDA_CHECK(cudaEventDestroy(backend->intervals[i].end));
    }
  }
#endif
  CUDA_CHECK(cudaEventDestroy(backend->halos_ready));
  CUDA_CHECK(cudaStreamDestroy(backend->halo_stream));
  CUDA_CHECK(cudaStreamDestroy(backend->compute_stream));
  free(backend);
}

static __device__ size_t index_at(const DeviceGrid& grid, INT i, INT j, INT k)
{
  return ((size_t)i * grid.size[1] + j) * grid.size[2] + k;
}

static __device__ FLOAT analytical_value(const DeviceGrid& grid, INT i, INT j, INT k, FLOAT cos_at)
{
  return grid.sin_axis[0][i - grid.halo_prev[0]] * grid.sin_axis[1][j - grid.halo_prev[1]] *
    grid.sin_axis[2][k - grid.halo_prev[2]] * cos_at;
}

static __global__ void initialize(FLOAT* current, DeviceGrid grid, SolverBox box, FLOAT cos_at)
{
  const INT i = box.begin[0] + blockIdx.z;
  const INT j = box.begin[1] + (INT)blockIdx.y * WARPS_PER_BLOCK + threadIdx.y;
  const INT k = box.begin[2] + (INT)blockIdx.x * WARP_SIZE + threadIdx.x;
  if (j < box.end[1] && k < box.end[2])
    current[index_at(grid, i, j, k)] = analytical_value(grid, i, j, k, cos_at);
}

void solver_backend_zero_step(SolverBackend* backend)
{
  const struct SolverDomain* domain = backend->domain;
  const struct SolverBox& box = domain->update;
  if (!empty_box(box))
  {
    const FLOAT cos_at = COS(domain->at * FLOAT_V(0) + FLOAT_V(M_PI));
    GPU_BEGIN(compute_stream, STAT_zero_step);
    initialize<<<grid_for_box(box), dim3(WARP_SIZE, WARPS_PER_BLOCK), 0, backend->compute_stream>>>(
      backend->current, backend->grid, box, cos_at);
    CUDA_CHECK(cudaGetLastError());
    GPU_END(compute_stream);
  }
  CUDA_CHECK(cudaStreamSynchronize(backend->compute_stream));
#ifdef SOLVER_PROFILE
  collect_intervals(backend);
#endif
}

static __device__ size_t plane_index(const DevicePlane& plane, size_t i)
{
  return plane.offset + (i / plane.width) * plane.row_stride + (i % plane.width) * plane.col_stride;
}

static __global__ void pack_plane(const FLOAT* grid, FLOAT* packed, DevicePlane plane, int count)
{
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < (size_t)count)
    packed[i] = grid[plane_index(plane, i)];
}

static __global__ void unpack_plane(const FLOAT* packed, FLOAT* grid, DevicePlane plane, int count)
{
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < (size_t)count)
    grid[plane_index(plane, i)] = packed[i];
}

static __global__ void copy_plane(FLOAT* grid, DevicePlane from, DevicePlane to, int count)
{
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < (size_t)count)
    grid[plane_index(to, i)] = grid[plane_index(from, i)];
}

void solver_backend_begin_exchange(SolverBackend* backend)
{
  const struct SolverDomain* domain = backend->domain;
  backend->request_count = 0;

  for (int f = 0; f < FACE_COUNT; ++f)
  {
    HaloFace& halo = backend->halo[f];
    if (halo.device_recv != NULL)
    {
      MPI_TIMER_BEGIN(recv);
      MPI_Irecv(
        halo.host_recv != NULL ? halo.host_recv : halo.device_recv,
        halo.count,
        SOLVER_MPI_FLOAT,
        domain->faces[f].recv_from,
        f ^ 1,
        domain->comm,
        &backend->requests[backend->request_count++]);
      MPI_TIMER_END(recv, mpi_post);
    }
  }

  for (int f = 0; f < FACE_COUNT; ++f)
  {
    HaloFace& halo = backend->halo[f];
    const size_t blocks = ceil_div(halo.count, HALO_THREADS);
    if (domain->faces[f].recv_from == backend->rank)
    {
      GPU_BEGIN(halo_stream, STAT_copy_plane);
      copy_plane<<<blocks, HALO_THREADS, 0, backend->halo_stream>>>(
        backend->current, backend->halo[f ^ 1].send, halo.recv, halo.count);
      CUDA_CHECK(cudaGetLastError());
      GPU_END(halo_stream);
    }
    if (halo.device_send != NULL)
    {
      GPU_BEGIN(halo_stream, STAT_pack);
      pack_plane<<<blocks, HALO_THREADS, 0, backend->halo_stream>>>(
        backend->current, halo.device_send, halo.send, halo.count);
      CUDA_CHECK(cudaGetLastError());
      GPU_END(halo_stream);
      if (halo.host_send != NULL)
      {
        GPU_BEGIN(halo_stream, STAT_d2h_halo);
        CUDA_CHECK(cudaMemcpyAsync(
          halo.host_send,
          halo.device_send,
          halo.count * sizeof(FLOAT),
          cudaMemcpyDeviceToHost,
          backend->halo_stream));
        GPU_END(halo_stream);
      }
    }
  }
}

static void send_halo(SolverBackend* backend, int face, int dest)
{
  if (dest != MPI_PROC_NULL && dest != backend->rank)
  {
    const HaloFace& halo = backend->halo[face];
    MPI_TIMER_BEGIN(send);
    MPI_Isend(
      halo.host_send != NULL ? halo.host_send : halo.device_send,
      halo.count,
      SOLVER_MPI_FLOAT,
      dest,
      face,
      backend->domain->comm,
      &backend->requests[backend->request_count++]);
    MPI_TIMER_END(send, mpi_post);
  }
}

void solver_backend_finish_exchange(SolverBackend* backend)
{
  const struct SolverDomain* domain = backend->domain;
  if (backend->has_remote_sends)
  {
    TIMER_BEGIN(halo_sync);
    CUDA_CHECK(cudaStreamSynchronize(backend->halo_stream));
    TIMER_END(halo_sync, STAT_host_halo_sync);
    for (int f = 0; f < FACE_COUNT; ++f)
      send_halo(backend, f, domain->faces[f].send_to);
    for (int d = 0; d < AXIS_COUNT; ++d)
      send_halo(backend, 2 * d, domain->wrap_send_to[d]);
  }
  MPI_TIMER_BEGIN(wait);
  MPI_Waitall(backend->request_count, backend->requests, MPI_STATUSES_IGNORE);
  MPI_TIMER_END(wait, mpi_wait);

  for (int f = 0; f < FACE_COUNT; ++f)
  {
    HaloFace& halo = backend->halo[f];
    if (halo.device_recv != NULL)
    {
      if (halo.host_recv != NULL)
      {
        GPU_BEGIN(halo_stream, STAT_h2d_halo);
        CUDA_CHECK(cudaMemcpyAsync(
          halo.device_recv,
          halo.host_recv,
          halo.count * sizeof(FLOAT),
          cudaMemcpyHostToDevice,
          backend->halo_stream));
        GPU_END(halo_stream);
      }
      GPU_BEGIN(halo_stream, STAT_unpack);
      unpack_plane<<<ceil_div(halo.count, HALO_THREADS), HALO_THREADS, 0, backend->halo_stream>>>(
        halo.device_recv, backend->current, halo.recv, halo.count);
      CUDA_CHECK(cudaGetLastError());
      GPU_END(halo_stream);
    }
  }
  CUDA_CHECK(cudaEventRecord(backend->halos_ready, backend->halo_stream));
  GPU_BEGIN(compute_stream, STAT_halo_wait);
  CUDA_CHECK(cudaStreamWaitEvent(backend->compute_stream, backend->halos_ready, 0));
  GPU_END(compute_stream);
}

struct StepCoefficients
{
  FLOAT x, y, z;
  FLOAT time_factor;
};

template <bool FirstStep>
static __global__ void update_grid(
  const FLOAT* current, FLOAT* other, DeviceGrid grid, SolverBox box, StepCoefficients coeff)
{
  const INT i = box.begin[0] + blockIdx.z;
  const INT j = box.begin[1] + (INT)blockIdx.y * WARPS_PER_BLOCK + threadIdx.y;
  const INT k = box.begin[2] + (INT)blockIdx.x * WARP_SIZE + threadIdx.x;
  if (j >= box.end[1] || k >= box.end[2])
    return;

  const INT x_prev = PERIODIC_X && i == 0 ? grid.size[0] - 2 : i - 1;
  const INT x_next = PERIODIC_X && i == grid.size[0] - 1 ? 1 : i + 1;
  const INT z_prev = PERIODIC_Z && k == 0 ? grid.size[2] - 2 : k - 1;
  const INT z_next = PERIODIC_Z && k == grid.size[2] - 1 ? 1 : k + 1;

  const size_t index = index_at(grid, i, j, k);
  const FLOAT center = current[index];
  const FLOAT twice = FLOAT_V(2) * center;
  const FLOAT dx =
    current[index_at(grid, x_prev, j, k)] - twice + current[index_at(grid, x_next, j, k)];
  const FLOAT dy =
    current[index_at(grid, i, j - 1, k)] - twice + current[index_at(grid, i, j + 1, k)];
  const FLOAT dz =
    current[index_at(grid, i, j, z_prev)] - twice + current[index_at(grid, i, j, z_next)];
  const FLOAT laplacian = FirstStep ? dx / coeff.x + dy / coeff.y + dz / coeff.z
                                    : dx * coeff.x + dy * coeff.y + dz * coeff.z;
  const FLOAT value = FirstStep ? center + coeff.time_factor * laplacian
                                : coeff.time_factor * laplacian + twice - other[index];
  other[index] = value;
}

static __global__ void reduce_grid_error(
  const FLOAT* values, DeviceGrid grid, SolverBox box, size_t count, FLOAT cos_at, FLOAT* output)
{
  const size_t group = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t begin = group * REDUCE_NUM_PER_THREAD;
  if (begin >= count)
    return;

  const size_t rows = box.end[1] - box.begin[1];
  const size_t cols = box.end[2] - box.begin[2];
  FLOAT maximum = FLOAT_V(0);
  for (size_t cell = begin; cell < count && cell - begin < REDUCE_NUM_PER_THREAD; ++cell)
  {
    const size_t row = cell / cols;
    const INT i = box.begin[0] + (INT)(row / rows);
    const INT j = box.begin[1] + (INT)(row % rows);
    const INT k = box.begin[2] + (INT)(cell % cols);
    const FLOAT exact = analytical_value(grid, i, j, k, cos_at);
    const FLOAT error = ABS(values[index_at(grid, i, j, k)] - exact);
    maximum = MAX(maximum, error);
  }
  output[group] = maximum;
}

static __global__ void reduce_partials(
  const FLOAT* input, size_t count, size_t groups, FLOAT* output)
{
  const size_t first_group = (size_t)blockIdx.x * blockDim.x;
  const size_t group = first_group + threadIdx.x;
  if (group >= groups)
    return;

  const size_t remaining_groups = groups - first_group;
  const size_t stride = remaining_groups < blockDim.x ? remaining_groups : blockDim.x;
  const size_t begin = first_group * REDUCE_NUM_PER_THREAD + threadIdx.x;
  FLOAT maximum = FLOAT_V(0);
  for (size_t n = 0, i = begin; n < REDUCE_NUM_PER_THREAD && i < count; ++n, i += stride)
    maximum = MAX(maximum, input[i]);
  output[group] = maximum;
}

void solver_backend_compute(
  SolverBackend* backend, const struct SolverBox boxes[], int count, INT step)
{
  const struct SolverDomain* domain = backend->domain;
  const FLOAT tau = domain->tau;
  const bool first_step = step == 1;
  backend->step = step;
  StepCoefficients coeff = {
    domain->h[0] * domain->h[0],
    domain->h[1] * domain->h[1],
    domain->h[2] * domain->h[2],
    first_step ? FLOAT_V(0.5) * tau * tau : tau * tau};
  if (!first_step)
  {
    coeff.x = FLOAT_V(1) / coeff.x;
    coeff.y = FLOAT_V(1) / coeff.y;
    coeff.z = FLOAT_V(1) / coeff.z;
  }

  GPU_BEGIN(compute_stream, first_step ? STAT_first_update : STAT_next_update);
  for (int b = 0; b < count; ++b)
  {
    const struct SolverBox& box = boxes[b];
    if (empty_box(box))
      continue;

    const dim3 blocks = grid_for_box(box);
    const dim3 threads(WARP_SIZE, WARPS_PER_BLOCK);
    if (first_step)
      update_grid<true><<<blocks, threads, 0, backend->compute_stream>>>(
        backend->current, backend->other, backend->grid, box, coeff);
    else
      update_grid<false><<<blocks, threads, 0, backend->compute_stream>>>(
        backend->current, backend->other, backend->grid, box, coeff);
    CUDA_CHECK(cudaGetLastError());
  }
  GPU_END(compute_stream);
}

FLOAT solver_backend_finish_step(SolverBackend* backend)
{
  const SolverDomain* domain = backend->domain;
  const SolverBox& box = domain->update;
  const size_t cells = box_cell_count(box);
  *backend->host_error = FLOAT_V(0);
  if (cells != 0)
  {
    const FLOAT cos_at = COS(domain->at * (domain->tau * FLOAT_V(backend->step)) + FLOAT_V(M_PI));
    size_t count = ceil_div(cells, REDUCE_NUM_PER_THREAD);
    GPU_BEGIN(compute_stream, STAT_reduce_error);
    reduce_grid_error<<<
      ceil_div(count, REDUCE_THREADS),
      REDUCE_THREADS,
      0,
      backend->compute_stream>>>(
      backend->other, backend->grid, box, cells, cos_at, backend->partial[0]);
    CUDA_CHECK(cudaGetLastError());
    GPU_END(compute_stream);

    int input = 0;
    if (count > 1)
    {
      GPU_BEGIN(compute_stream, STAT_reduce_partials);
      do
      {
        const size_t groups = ceil_div(count, REDUCE_NUM_PER_THREAD);
        reduce_partials<<<
          ceil_div(groups, REDUCE_THREADS),
          REDUCE_THREADS,
          0,
          backend->compute_stream>>>(
          backend->partial[input], count, groups, backend->partial[1 - input]);
        CUDA_CHECK(cudaGetLastError());
        input = 1 - input;
        count = groups;
      } while (count > 1);
      GPU_END(compute_stream);
    }

    GPU_BEGIN(compute_stream, STAT_d2h_error);
    CUDA_CHECK(cudaMemcpyAsync(
      backend->host_error,
      backend->partial[input],
      sizeof(FLOAT),
      cudaMemcpyDeviceToHost,
      backend->compute_stream));
    GPU_END(compute_stream);
  }
  CUDA_CHECK(cudaStreamSynchronize(backend->compute_stream));
#ifdef SOLVER_PROFILE
  collect_intervals(backend);
#endif
  FLOAT* previous = backend->current;
  backend->current = backend->other;
  backend->other = previous;
  return *backend->host_error;
}
