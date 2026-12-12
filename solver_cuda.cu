#include "solver_internal.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdint.h>

enum
{
  WARP_SIZE = 32,
  WARPS_PER_BLOCK = 4,
  REDUCE_TILE = 512
};

struct DeviceGrid
{
  INT size[AXIS_COUNT];
  INT owned[AXIS_COUNT];
  int halo_prev[AXIS_COUNT];
  FLOAT* sin_axis[AXIS_COUNT];
};

struct SolverBackend
{
  const struct SolverDomain* domain;
  DeviceGrid grid;
  FLOAT* current;
  FLOAT* other;
  FLOAT* partial[2];
  FLOAT* max_error;
};

static void check_cuda(cudaError_t status, const char* call)
{
  if (status != cudaSuccess)
  {
    fprintf(stderr, "%s failed: %s\n", call, cudaGetErrorString(status));
    exit(EXIT_FAILURE);
  }
}

#define CUDA_CHECK(call) check_cuda((call), #call)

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

SolverBackend* solver_backend_create(const struct SolverDomain* domain)
{
  int ranks;
  MPI_Comm_size(domain->comm, &ranks);
  if (ranks != 1)
  {
    fprintf(stderr, "The CUDA solver currently requires exactly one MPI rank\n");
    MPI_Finalize();
    exit(EXIT_FAILURE);
  }

  CUDA_CHECK(cudaSetDevice(0));
  SolverBackend* backend = (SolverBackend*)malloc(sizeof(*backend));
  if (backend == NULL)
  {
    fprintf(stderr, "Memory allocation failed for CUDA backend\n");
    exit(EXIT_FAILURE);
  }
  backend->domain = domain;
  size_t layer_bytes = sizeof(FLOAT);
  for (int d = 0; d < AXIS_COUNT; ++d)
  {
    const size_t extent = domain->size[d];
    if (extent > SIZE_MAX / layer_bytes)
    {
      fprintf(stderr, "CUDA grid size exceeds the address space\n");
      exit(EXIT_FAILURE);
    }
    layer_bytes *= extent;
    backend->grid.size[d] = domain->size[d];
    backend->grid.owned[d] = domain->owned[d];
    backend->grid.halo_prev[d] = domain->halo_prev[d];

    const size_t sample_bytes = domain->owned[d] * sizeof(FLOAT);
    CUDA_CHECK(cudaMalloc(&backend->grid.sin_axis[d], sample_bytes));
    CUDA_CHECK(cudaMemcpy(
      backend->grid.sin_axis[d], domain->sin_axis[d], sample_bytes, cudaMemcpyHostToDevice));
  }

  CUDA_CHECK(cudaMalloc(&backend->current, layer_bytes));
  CUDA_CHECK(cudaMalloc(&backend->other, layer_bytes));
  CUDA_CHECK(cudaMemset(backend->current, 0, layer_bytes));
  CUDA_CHECK(cudaMemset(backend->other, 0, layer_bytes));
  CUDA_CHECK(cudaMalloc(&backend->max_error, sizeof(FLOAT)));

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
  for (int d = 0; d < AXIS_COUNT; ++d)
    CUDA_CHECK(cudaFree(backend->grid.sin_axis[d]));
  CUDA_CHECK(cudaFree(backend->partial[1]));
  CUDA_CHECK(cudaFree(backend->partial[0]));
  CUDA_CHECK(cudaFree(backend->max_error));
  CUDA_CHECK(cudaFree(backend->other));
  CUDA_CHECK(cudaFree(backend->current));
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
  if (empty_box(box))
    return;

  const FLOAT cos_at = COS(domain->at * FLOAT_V(0) + FLOAT_V(M_PI));
  initialize<<<grid_for_box(box), dim3(WARP_SIZE, WARPS_PER_BLOCK)>>>(
    backend->current, backend->grid, box, cos_at);
  CUDA_CHECK(cudaGetLastError());
}

void solver_backend_begin_exchange(SolverBackend* backend)
{
  CUDA_CHECK(cudaMemsetAsync(backend->max_error, 0, sizeof(FLOAT)));
}

void solver_backend_finish_exchange(SolverBackend*)
{
  // The stencil wraps periodic coordinates directly on the single GPU.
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
    // Both endpoints are stored. The first endpoint's left neighbor is N-1,
    // and the last endpoint's right neighbor is 1, even with MPI self-halos.
    const INT x_begin = grid.halo_prev[0];
    const INT z_begin = grid.halo_prev[2];
    const INT x_end = x_begin + grid.owned[0] - 1;
    const INT z_end = z_begin + grid.owned[2] - 1;
    const INT x_prev = i == x_begin ? x_end - 1 : i - 1;
    const INT x_next = i == x_end ? x_begin + 1 : i + 1;
    const INT z_prev = k == z_begin ? z_end - 1 : k - 1;
    const INT z_next = k == z_end ? z_begin + 1 : k + 1;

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
    reduce_partials<<<ceil_div(groups, WARPS_PER_BLOCK), dim3(WARP_SIZE, WARPS_PER_BLOCK)>>>(
      backend->partial[input], count, backend->partial[1 - input], NULL);
    CUDA_CHECK(cudaGetLastError());
    input = 1 - input;
    count = groups;
  }
  reduce_partials<<<1, WARP_SIZE>>>(backend->partial[input], count, NULL, backend->max_error);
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
      update_grid<true><<<blocks, threads>>>(
        backend->current, backend->other, backend->grid, box, coeff, backend->partial[0]);
    else
      update_grid<false><<<blocks, threads>>>(
        backend->current, backend->other, backend->grid, box, coeff, backend->partial[0]);
    CUDA_CHECK(cudaGetLastError());
    reduce_box_error(backend, (size_t)blocks.x * (box.end[1] - box.begin[1]) * blocks.z);
  }
}

FLOAT solver_backend_finish_step(SolverBackend* backend)
{
  FLOAT error;
  CUDA_CHECK(cudaMemcpy(&error, backend->max_error, sizeof(error), cudaMemcpyDeviceToHost));
  FLOAT* previous = backend->current;
  backend->current = backend->other;
  backend->other = previous;
  return error;
}
