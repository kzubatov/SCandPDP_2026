#include "solver_internal.h"

#include <stdio.h>
#include <stdlib.h>

#ifdef _OPENMP
#define PRAGMA_OMP(x) _Pragma(#x)
#else
#define PRAGMA_OMP(x)
#endif

#define PREV(axis, i, n) ((PERIODIC_##axis && (i) == 0) ? (n) - 2 : (i) - 1)
#define NEXT(axis, i, n) ((PERIODIC_##axis && (i) == (n) - 1) ? 1 : (i) + 1)

struct SolverBackend
{
  const struct SolverDomain* domain;
  FLOAT* current;
  FLOAT* other;
  FLOAT max_error;
  MPI_Datatype send_slice[FACE_COUNT];
  MPI_Datatype recv_slice[FACE_COUNT];
  MPI_Request requests[2 * FACE_COUNT + AXIS_COUNT];
  int request_count;
};

static void create_face_types(SolverBackend* backend)
{
  const struct SolverDomain* domain = backend->domain;
  const int sizes[AXIS_COUNT] = {domain->size[0], domain->size[1], domain->size[2]};
  for (int f = 0; f < FACE_COUNT; ++f)
  {
    backend->send_slice[f] = MPI_DATATYPE_NULL;
    backend->recv_slice[f] = MPI_DATATYPE_NULL;
    const struct SolverFace* face = &domain->faces[f];
    const int axis = f / 2;
    int subsizes[AXIS_COUNT] = {domain->owned[0], domain->owned[1], domain->owned[2]};
    int starts[AXIS_COUNT] = {domain->halo_prev[0], domain->halo_prev[1], domain->halo_prev[2]};
    subsizes[axis] = 1;
    if (face->send_to != MPI_PROC_NULL)
    {
      starts[axis] = face->send_plane;
      MPI_Type_create_subarray(
        AXIS_COUNT,
        sizes,
        subsizes,
        starts,
        MPI_ORDER_C,
        SOLVER_MPI_FLOAT,
        &backend->send_slice[f]);
      MPI_Type_commit(&backend->send_slice[f]);
    }
    if (face->recv_from != MPI_PROC_NULL)
    {
      starts[axis] = face->recv_plane;
      MPI_Type_create_subarray(
        AXIS_COUNT,
        sizes,
        subsizes,
        starts,
        MPI_ORDER_C,
        SOLVER_MPI_FLOAT,
        &backend->recv_slice[f]);
      MPI_Type_commit(&backend->recv_slice[f]);
    }
  }
}

SolverBackend* solver_backend_create(const struct SolverDomain* domain)
{
  SolverBackend* backend = calloc(1, sizeof(*backend));
  if (backend == NULL)
  {
    fprintf(stderr, "Memory allocation failed for CPU backend\n");
    exit(EXIT_FAILURE);
  }
  backend->domain = domain;
  create_face_types(backend);

  const size_t cells = (size_t)domain->size[0] * domain->size[1] * domain->size[2];
  backend->current = calloc(cells, sizeof(FLOAT));
  backend->other = calloc(cells, sizeof(FLOAT));
  if (backend->current == NULL || backend->other == NULL)
  {
    fprintf(stderr, "Memory allocation failed for grid\n");
    exit(EXIT_FAILURE);
  }
  return backend;
}

void solver_backend_destroy(SolverBackend* backend)
{
  for (int f = 0; f < FACE_COUNT; ++f)
  {
    if (backend->send_slice[f] != MPI_DATATYPE_NULL)
      MPI_Type_free(&backend->send_slice[f]);
    if (backend->recv_slice[f] != MPI_DATATYPE_NULL)
      MPI_Type_free(&backend->recv_slice[f]);
  }
  free(backend->other);
  free(backend->current);
  free(backend);
}

void solver_backend_begin_exchange(SolverBackend* backend)
{
  const struct SolverDomain* domain = backend->domain;
  MPI_TIMER_BEGIN(post);
  int count = 0;
  for (int f = 0; f < FACE_COUNT; ++f)
  {
    const int recv_from = domain->faces[f].recv_from;
    if (recv_from != MPI_PROC_NULL)
    {
      MPI_Irecv(
        backend->current,
        1,
        backend->recv_slice[f],
        recv_from,
        f ^ 1,
        domain->comm,
        &backend->requests[count++]);
    }
  }
  for (int f = 0; f < FACE_COUNT; ++f)
  {
    const int send_to = domain->faces[f].send_to;
    if (send_to != MPI_PROC_NULL)
    {
      MPI_Isend(
        backend->current,
        1,
        backend->send_slice[f],
        send_to,
        f,
        domain->comm,
        &backend->requests[count++]);
    }
  }
  for (int d = 0; d < AXIS_COUNT; ++d)
  {
    const int send_to = domain->wrap_send_to[d];
    if (send_to != MPI_PROC_NULL)
    {
      MPI_Isend(
        backend->current,
        1,
        backend->send_slice[2 * d],
        send_to,
        2 * d,
        domain->comm,
        &backend->requests[count++]);
    }
  }
  backend->request_count = count;
  MPI_TIMER_END(post, mpi_post);
}

void solver_backend_finish_exchange(SolverBackend* backend)
{
  MPI_TIMER_BEGIN(wait);
  MPI_Waitall(backend->request_count, backend->requests, MPI_STATUSES_IGNORE);
  MPI_TIMER_END(wait, mpi_wait);
}

static inline size_t index_at(const struct SolverDomain* domain, INT i, INT j, INT k)
{
  return ((size_t)i * domain->size[1] + j) * domain->size[2] + k;
}

static inline FLOAT analytical_value(
  const struct SolverDomain* domain, INT i, INT j, INT k, FLOAT cos_at)
{
  return domain->sin_axis[0][i - domain->halo_prev[0]] *
    domain->sin_axis[1][j - domain->halo_prev[1]] * domain->sin_axis[2][k - domain->halo_prev[2]] *
    cos_at;
}

void solver_backend_zero_step(SolverBackend* backend)
{
  const struct SolverDomain* domain = backend->domain;
  const struct SolverBox box = domain->update;
  const FLOAT cos_at = COS(domain->at * FLOAT_V(0) + FLOAT_V(M_PI));
  TIMER_BEGIN(zero);
  PRAGMA_OMP(omp parallel for collapse(2))
  for (INT i = box.begin[0]; i < box.end[0]; ++i)
    for (INT j = box.begin[1]; j < box.end[1]; ++j)
      for (INT k = box.begin[2]; k < box.end[2]; ++k)
        backend->current[index_at(domain, i, j, k)] = analytical_value(domain, i, j, k, cos_at);
  TIMER_END(zero, STAT_zero_step);
}

struct StencilTerms
{
  FLOAT x, y, z;
};

static inline struct StencilTerms stencil_terms(
  const struct SolverDomain* domain, const FLOAT* current, INT i, INT j, INT k, FLOAT center_twice)
{
  return (struct StencilTerms){
    current[index_at(domain, PREV(X, i, domain->size[0]), j, k)] - center_twice +
      current[index_at(domain, NEXT(X, i, domain->size[0]), j, k)],
    current[index_at(domain, i, PREV(Y, j, domain->size[1]), k)] - center_twice +
      current[index_at(domain, i, NEXT(Y, j, domain->size[1]), k)],
    current[index_at(domain, i, j, PREV(Z, k, domain->size[2]))] - center_twice +
      current[index_at(domain, i, j, NEXT(Z, k, domain->size[2]))],
  };
}

void solver_backend_compute(
  SolverBackend* backend, const struct SolverBox boxes[], int count, INT step)
{
  const struct SolverDomain* domain = backend->domain;
  const FLOAT* current = backend->current;
  FLOAT* other = backend->other;
  const FLOAT hx2 = domain->h[0] * domain->h[0];
  const FLOAT hy2 = domain->h[1] * domain->h[1];
  const FLOAT hz2 = domain->h[2] * domain->h[2];
  const FLOAT tau = domain->tau;
  const FLOAT cos_at = COS(domain->at * (tau * FLOAT_V(step)) + FLOAT_V(M_PI));
  FLOAT max_error = FLOAT_V(0.0);

  TIMER_BEGIN(update);
  if (step == 1)
  {
    const FLOAT half_tau2 = FLOAT_V(0.5) * tau * tau;
    PRAGMA_OMP(omp parallel reduction(max : max_error))
    for (int b = 0; b < count; ++b)
    {
      const struct SolverBox box = boxes[b];
      PRAGMA_OMP(omp for collapse(2))
      for (INT i = box.begin[0]; i < box.end[0]; ++i)
        for (INT j = box.begin[1]; j < box.end[1]; ++j)
          for (INT k = box.begin[2]; k < box.end[2]; ++k)
          {
            const size_t index = index_at(domain, i, j, k);
            const FLOAT center = current[index];
            const struct StencilTerms terms =
              stencil_terms(domain, current, i, j, k, FLOAT_V(2.0) * center);
            const FLOAT laplacian = terms.x / hx2 + terms.y / hy2 + terms.z / hz2;
            const FLOAT value = center + half_tau2 * laplacian;
            other[index] = value;
            const FLOAT error = ABS(value - analytical_value(domain, i, j, k, cos_at));
            max_error = MAX(max_error, error);
          }
    }
  }
  else
  {
    const FLOAT hx2_inv = FLOAT_V(1) / hx2;
    const FLOAT hy2_inv = FLOAT_V(1) / hy2;
    const FLOAT hz2_inv = FLOAT_V(1) / hz2;
    const FLOAT tau2 = tau * tau;
    PRAGMA_OMP(omp parallel reduction(max : max_error))
    for (int b = 0; b < count; ++b)
    {
      const struct SolverBox box = boxes[b];
      PRAGMA_OMP(omp for collapse(2))
      for (INT i = box.begin[0]; i < box.end[0]; ++i)
        for (INT j = box.begin[1]; j < box.end[1]; ++j)
          for (INT k = box.begin[2]; k < box.end[2]; ++k)
          {
            const size_t index = index_at(domain, i, j, k);
            const FLOAT center_twice = FLOAT_V(2) * current[index];
            const struct StencilTerms terms = stencil_terms(domain, current, i, j, k, center_twice);
            const FLOAT laplacian = terms.x * hx2_inv + terms.y * hy2_inv + terms.z * hz2_inv;
            const FLOAT value = tau2 * laplacian + center_twice - other[index];
            other[index] = value;
            const FLOAT error = ABS(value - analytical_value(domain, i, j, k, cos_at));
            max_error = MAX(max_error, error);
          }
    }
  }
  TIMER_END(update, step == 1 ? STAT_first_update : STAT_next_update);
  backend->max_error = MAX(backend->max_error, max_error);
}

FLOAT solver_backend_finish_step(SolverBackend* backend)
{
  FLOAT* previous = backend->current;
  backend->current = backend->other;
  backend->other = previous;
  const FLOAT error = backend->max_error;
  backend->max_error = FLOAT_V(0.0);
  return error;
}
