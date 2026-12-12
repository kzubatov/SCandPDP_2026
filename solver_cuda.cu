#include "solver_internal.h"
#include "helpers.h"

#include <mpi-ext.h>

#include <limits.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

enum
{
  WARP_SIZE = 32,
  WARPS_PER_BLOCK = 4,
  REDUCE_TILE = 512,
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
  FLOAT* max_error;
  FLOAT* host_error;
  cudaStream_t compute_stream, halo_stream;
  cudaEvent_t halos_ready;
  HaloFace halo[FACE_COUNT];
  MPI_Request requests[MAX_HALO_REQUESTS];
  int rank, request_count;
  bool has_remote_sends;
};

static void abort_job(void)
{
#ifndef MPI_STUB
  MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
  exit(EXIT_FAILURE);
}

static void check_cuda(cudaError_t status, const char* call)
{
  if (status != cudaSuccess)
  {
    fprintf(stderr, "%s failed: %s\n", call, cudaGetErrorString(status));
    abort_job();
  }
}

#define CUDA_CHECK(call) check_cuda((call), #call)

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
  int local_rank = 0;
#ifndef CUDA_ALLOW_GPU_SHARING
  int local_size = 1;
#endif
#ifndef MPI_STUB
  MPI_Comm node_comm;
  MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
  MPI_Comm_rank(node_comm, &local_rank);
#ifndef CUDA_ALLOW_GPU_SHARING
  MPI_Comm_size(node_comm, &local_size);
#endif
#else
  (void)comm;
#endif

  int gpu_count;
  CUDA_CHECK(cudaGetDeviceCount(&gpu_count));
  if (gpu_count == 0)
  {
    fprintf(stderr, "MPI local rank %d cannot see any CUDA devices\n", local_rank);
    abort_job();
  }

#ifdef CUDA_ALLOW_GPU_SHARING
  const int device = local_rank % gpu_count;
#else
  // A launcher can mask each rank to one device. Check their identity below.
  if (gpu_count != 1 && gpu_count != local_size)
  {
    fprintf(
      stderr,
      "MPI local rank %d sees %d GPUs for %d local ranks\n",
      local_rank,
      gpu_count,
      local_size);
    abort_job();
  }
  const int device = gpu_count == 1 ? 0 : local_rank;
#ifndef MPI_STUB
  char bus_id[32] = {0};
  CUDA_CHECK(cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), device));
  char* bus_ids = (char*)malloc((size_t)local_size * sizeof(bus_id));
  if (bus_ids == NULL)
  {
    fprintf(stderr, "Memory allocation failed for CUDA device IDs\n");
    abort_job();
  }
  MPI_Allgather(bus_id, sizeof(bus_id), MPI_CHAR, bus_ids, sizeof(bus_id), MPI_CHAR, node_comm);
  for (int r = 0; r < local_size; ++r)
  {
    if (r != local_rank && strcmp(bus_id, bus_ids + (size_t)r * sizeof(bus_id)) == 0)
    {
      fprintf(
        stderr, "MPI local ranks %d and %d selected the same GPU (%s)\n", local_rank, r, bus_id);
      abort_job();
    }
  }
  free(bus_ids);
#endif
#endif

#ifndef MPI_STUB
  MPI_Comm_free(&node_comm);
#endif
  CUDA_CHECK(cudaSetDevice(device));
}

static size_t ceil_div(size_t n, size_t d)
{
  return n / d + (n % d != 0);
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
    halo.send = {start + face.send_plane * strides[axis], strides[row], strides[col], width};
    halo.recv = {start + face.recv_plane * strides[axis], strides[row], strides[col], width};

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
    CUDA_CHECK(cudaMemcpyAsync(
      backend->grid.sin_axis[d],
      domain->sin_axis[d],
      sample_bytes,
      cudaMemcpyHostToDevice,
      backend->compute_stream));
  }

  CUDA_CHECK(cudaMalloc(&backend->current, layer_bytes));
  CUDA_CHECK(cudaMalloc(&backend->other, layer_bytes));
  CUDA_CHECK(cudaMemsetAsync(backend->current, 0, layer_bytes, backend->compute_stream));
  CUDA_CHECK(cudaMemsetAsync(backend->other, 0, layer_bytes, backend->compute_stream));
  CUDA_CHECK(cudaMalloc(&backend->max_error, sizeof(FLOAT)));
  CUDA_CHECK(cudaMallocHost(&backend->host_error, sizeof(FLOAT)));
  create_halos(backend, direct);

  backend->partial[0] = NULL;
  backend->partial[1] = NULL;
  const struct SolverBox& box = domain->update;
  if (!empty_box(box))
  {
    const size_t warps = ceil_div(box.end[2] - box.begin[2], WARP_SIZE) *
      (box.end[1] - box.begin[1]) * (box.end[0] - box.begin[0]);
    CUDA_CHECK(cudaMalloc(&backend->partial[0], warps * sizeof(FLOAT)));
    CUDA_CHECK(cudaMalloc(&backend->partial[1], ceil_div(warps, REDUCE_TILE) * sizeof(FLOAT)));
  }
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
  CUDA_CHECK(cudaFree(backend->max_error));
  CUDA_CHECK(cudaFreeHost(backend->host_error));
  CUDA_CHECK(cudaFree(backend->other));
  CUDA_CHECK(cudaFree(backend->current));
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
    initialize<<<grid_for_box(box), dim3(WARP_SIZE, WARPS_PER_BLOCK), 0, backend->compute_stream>>>(
      backend->current, backend->grid, box, cos_at);
    CUDA_CHECK(cudaGetLastError());
  }
  // The first exchange can read the initial layer as soon as this returns.
  CUDA_CHECK(cudaStreamSynchronize(backend->compute_stream));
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
  CUDA_CHECK(cudaMemsetAsync(backend->max_error, 0, sizeof(FLOAT), backend->compute_stream));
  const struct SolverDomain* domain = backend->domain;
  backend->request_count = 0;

  for (int f = 0; f < FACE_COUNT; ++f)
  {
    HaloFace& halo = backend->halo[f];
    if (halo.device_recv != NULL)
    {
      MPI_Irecv(
        halo.host_recv != NULL ? halo.host_recv : halo.device_recv,
        halo.count,
        SOLVER_MPI_FLOAT,
        domain->faces[f].recv_from,
        f ^ 1,
        domain->comm,
        &backend->requests[backend->request_count++]);
    }
  }

  for (int f = 0; f < FACE_COUNT; ++f)
  {
    HaloFace& halo = backend->halo[f];
    const size_t blocks = ceil_div(halo.count, HALO_THREADS);
    if (domain->faces[f].recv_from == backend->rank)
    {
      copy_plane<<<blocks, HALO_THREADS, 0, backend->halo_stream>>>(
        backend->current, backend->halo[f ^ 1].send, halo.recv, halo.count);
      CUDA_CHECK(cudaGetLastError());
    }
    if (halo.device_send != NULL)
    {
      pack_plane<<<blocks, HALO_THREADS, 0, backend->halo_stream>>>(
        backend->current, halo.device_send, halo.send, halo.count);
      CUDA_CHECK(cudaGetLastError());
      if (halo.host_send != NULL)
      {
        CUDA_CHECK(cudaMemcpyAsync(
          halo.host_send,
          halo.device_send,
          halo.count * sizeof(FLOAT),
          cudaMemcpyDeviceToHost,
          backend->halo_stream));
      }
    }
  }
}

static void send_halo(SolverBackend* backend, int face, int dest)
{
  if (dest != MPI_PROC_NULL && dest != backend->rank)
  {
    const HaloFace& halo = backend->halo[face];
    MPI_Isend(
      halo.host_send != NULL ? halo.host_send : halo.device_send,
      halo.count,
      SOLVER_MPI_FLOAT,
      dest,
      face,
      backend->domain->comm,
      &backend->requests[backend->request_count++]);
  }
}

void solver_backend_finish_exchange(SolverBackend* backend)
{
  const struct SolverDomain* domain = backend->domain;
  if (backend->has_remote_sends)
  {
    CUDA_CHECK(cudaStreamSynchronize(backend->halo_stream));
    for (int f = 0; f < FACE_COUNT; ++f)
      send_halo(backend, f, domain->faces[f].send_to);
    for (int d = 0; d < AXIS_COUNT; ++d)
      send_halo(backend, 2 * d, domain->wrap_send_to[d]);
  }
  MPI_Waitall(backend->request_count, backend->requests, MPI_STATUSES_IGNORE);

  for (int f = 0; f < FACE_COUNT; ++f)
  {
    HaloFace& halo = backend->halo[f];
    if (halo.device_recv != NULL)
    {
      if (halo.host_recv != NULL)
      {
        CUDA_CHECK(cudaMemcpyAsync(
          halo.device_recv,
          halo.host_recv,
          halo.count * sizeof(FLOAT),
          cudaMemcpyHostToDevice,
          backend->halo_stream));
      }
      unpack_plane<<<ceil_div(halo.count, HALO_THREADS), HALO_THREADS, 0, backend->halo_stream>>>(
        halo.device_recv, backend->current, halo.recv, halo.count);
      CUDA_CHECK(cudaGetLastError());
    }
  }
  CUDA_CHECK(cudaEventRecord(backend->halos_ready, backend->halo_stream));
  CUDA_CHECK(cudaStreamWaitEvent(backend->compute_stream, backend->halos_ready, 0));
}

static __device__ FLOAT warp_max(FLOAT value)
{
  for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
  {
    const FLOAT neighbor = __shfl_down_sync(0xffffffffu, value, offset);
    value = MAX(value, neighbor);
  }
  return value;
}

struct StepCoefficients
{
  FLOAT x, y, z;
  FLOAT time_factor, cos_at;
};

template <bool FirstStep>
static __global__ void update_grid(
  const FLOAT* current,
  FLOAT* other,
  DeviceGrid grid,
  SolverBox box,
  StepCoefficients coeff,
  FLOAT* partial)
{
  const INT i = box.begin[0] + blockIdx.z;
  const INT j = box.begin[1] + (INT)blockIdx.y * WARPS_PER_BLOCK + threadIdx.y;
  const INT k = box.begin[2] + (INT)blockIdx.x * WARP_SIZE + threadIdx.x;
  if (j >= box.end[1])
    return;

  FLOAT error = FLOAT_V(0);
  if (k < box.end[2])
  {
    // Only the single-process MPI stub lacks explicit halos on periodic axes.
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
    error = ABS(value - analytical_value(grid, i, j, k, coeff.cos_at));
  }

  const FLOAT maximum = warp_max(error);
  if (threadIdx.x == 0)
  {
    const size_t row = (size_t)blockIdx.z * (box.end[1] - box.begin[1]) + (j - box.begin[1]);
    partial[row * gridDim.x + blockIdx.x] = maximum;
  }
}

static __global__ void reduce_partials(
  const FLOAT* input, size_t count, FLOAT* output, FLOAT* step_max)
{
  const size_t group = (size_t)blockIdx.x * blockDim.y + threadIdx.y;
  const size_t begin = group * REDUCE_TILE;
  if (begin >= count)
    return;

  const size_t end = begin + (count - begin < REDUCE_TILE ? count - begin : REDUCE_TILE);
  FLOAT value = FLOAT_V(0);
  for (size_t i = begin + threadIdx.x; i < end; i += WARP_SIZE)
    value = MAX(value, input[i]);

  const FLOAT maximum = warp_max(value);
  if (threadIdx.x == 0)
  {
    if (output != NULL)
      output[group] = maximum;
    else
      *step_max = MAX(*step_max, maximum);
  }
}

static void reduce_box_error(SolverBackend* backend, size_t count)
{
  int input = 0;
  while (count > REDUCE_TILE)
  {
    const size_t groups = ceil_div(count, REDUCE_TILE);
    reduce_partials<<<
      ceil_div(groups, WARPS_PER_BLOCK),
      dim3(WARP_SIZE, WARPS_PER_BLOCK),
      0,
      backend->compute_stream>>>(backend->partial[input], count, backend->partial[1 - input], NULL);
    CUDA_CHECK(cudaGetLastError());
    input = 1 - input;
    count = groups;
  }
  reduce_partials<<<1, WARP_SIZE, 0, backend->compute_stream>>>(
    backend->partial[input], count, NULL, backend->max_error);
  CUDA_CHECK(cudaGetLastError());
}

void solver_backend_compute(
  SolverBackend* backend, const struct SolverBox boxes[], int count, INT step)
{
  const struct SolverDomain* domain = backend->domain;
  const FLOAT tau = domain->tau;
  const bool first_step = step == 1;
  StepCoefficients coeff = {
    domain->h[0] * domain->h[0],
    domain->h[1] * domain->h[1],
    domain->h[2] * domain->h[2],
    first_step ? FLOAT_V(0.5) * tau * tau : tau * tau,
    COS(domain->at * (tau * FLOAT_V(step)) + FLOAT_V(M_PI))};
  if (!first_step)
  {
    coeff.x = FLOAT_V(1) / coeff.x;
    coeff.y = FLOAT_V(1) / coeff.y;
    coeff.z = FLOAT_V(1) / coeff.z;
  }

  for (int b = 0; b < count; ++b)
  {
    const struct SolverBox& box = boxes[b];
    if (empty_box(box))
      continue;

    const dim3 blocks = grid_for_box(box);
    const dim3 threads(WARP_SIZE, WARPS_PER_BLOCK);
    if (first_step)
      update_grid<true><<<blocks, threads, 0, backend->compute_stream>>>(
        backend->current, backend->other, backend->grid, box, coeff, backend->partial[0]);
    else
      update_grid<false><<<blocks, threads, 0, backend->compute_stream>>>(
        backend->current, backend->other, backend->grid, box, coeff, backend->partial[0]);
    CUDA_CHECK(cudaGetLastError());
    reduce_box_error(backend, (size_t)blocks.x * (box.end[1] - box.begin[1]) * blocks.z);
  }
}

FLOAT solver_backend_finish_step(SolverBackend* backend)
{
  CUDA_CHECK(cudaMemcpyAsync(
    backend->host_error,
    backend->max_error,
    sizeof(FLOAT),
    cudaMemcpyDeviceToHost,
    backend->compute_stream));
  CUDA_CHECK(cudaStreamSynchronize(backend->compute_stream));
  FLOAT* previous = backend->current;
  backend->current = backend->other;
  backend->other = previous;
  return *backend->host_error;
}
