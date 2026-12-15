#include "solver_internal.h"

#include <stdio.h>
#include <stdlib.h>

struct Solver
{
  struct SolverDomain domain;
  struct SolverBox interior;
  struct SolverBox boundary[FACE_COUNT];
  int boundary_count;
  SolverBackend* backend;
};

static void init_geometry(struct SolverDomain* domain, INT N, INT offsets[AXIS_COUNT])
{
  int dims[AXIS_COUNT], coords[AXIS_COUNT], periods[AXIS_COUNT];
  MPI_Cart_get(domain->comm, AXIS_COUNT, dims, periods, coords);

  for (int d = 0; d < AXIS_COUNT; ++d)
  {
    if (dims[d] > N)
    {
      fprintf(stderr, "MPI grid has more blocks than grid intervals along axis %d\n", d);
      MPI_Finalize();
      exit(EXIT_FAILURE);
    }
  }

  for (int d = 0; d < AXIS_COUNT; ++d)
  {
    const INT base = N / dims[d];
    const INT rem = N % dims[d];
    const INT length = base + (coords[d] < rem);
    const INT offset = coords[d] * base + (coords[d] < rem ? coords[d] : rem);
    const int last = offset + length == N;
    offsets[d] = offset;

    struct SolverFace* prev = &domain->faces[2 * d];
    struct SolverFace* next = &domain->faces[2 * d + 1];
    MPI_Cart_shift(domain->comm, d, 1, &prev->recv_from, &next->send_to);
    prev->send_to = prev->recv_from;
    next->recv_from = next->send_to;
    const int halo_prev = prev->recv_from != MPI_PROC_NULL;
    const int halo_next = next->recv_from != MPI_PROC_NULL;

    domain->halo_prev[d] = halo_prev;
    domain->owned[d] = length + last;
    domain->size[d] = domain->owned[d] + halo_prev + halo_next;
    domain->update.begin[d] = halo_prev + (offset == 0 && !periods[d]);
    domain->update.end[d] = halo_prev + length + (last && periods[d]);

    prev->send_plane = halo_prev + (periods[d] && coords[d] == 0);
    prev->recv_plane = 0;
    next->send_plane = halo_prev + length - 1;
    next->recv_plane = halo_prev + domain->owned[d];

    domain->wrap_send_to[d] = MPI_PROC_NULL;
    if (periods[d] && dims[d] > 1 && N == dims[d])
    {
      // The first block owns only node 0. Send node 1 directly from the second block.
      if (coords[d] == 0)
        prev->send_to = MPI_PROC_NULL;
      if (coords[d] == 1)
      {
        int unused;
        MPI_Cart_shift(domain->comm, d, 2, &domain->wrap_send_to[d], &unused);
      }
      if (last)
      {
        int unused;
        MPI_Cart_shift(domain->comm, d, 2, &unused, &next->recv_from);
      }
    }
  }
}

#if MPI_OVERLAP
static void split_update_regions(Solver* solver)
{
  struct SolverBox interior = solver->domain.update;
  // Peel off X, Y, and Z faces in order so each edge and corner is updated once.
  for (int d = 0; d < AXIS_COUNT; ++d)
  {
    if (
      solver->domain.faces[2 * d].recv_from != MPI_PROC_NULL && interior.begin[d] < interior.end[d])
    {
      struct SolverBox* face = &solver->boundary[solver->boundary_count++];
      *face = interior;
      face->end[d] = ++interior.begin[d];
    }
    if (
      solver->domain.faces[2 * d + 1].recv_from != MPI_PROC_NULL &&
      interior.begin[d] < interior.end[d])
    {
      struct SolverBox* face = &solver->boundary[solver->boundary_count++];
      *face = interior;
      face->begin[d] = --interior.end[d];
    }
  }
#if MPI_OVERLAP != 1
  for (int d = 0; d < AXIS_COUNT; ++d)
  {
    const int halo_prev = solver->domain.halo_prev[d];
    const int halo_next = solver->domain.faces[2 * d + 1].recv_from != MPI_PROC_NULL;
    interior.begin[d] = solver->domain.update.begin[d] + MPI_OVERLAP * halo_prev;
    interior.end[d] = solver->domain.update.end[d] - MPI_OVERLAP * halo_next;
  }
#endif
  solver->interior = interior;
}
#endif

static void init_analytical_solution(
  struct SolverDomain* domain, const struct SolverParams* params, const INT offsets[AXIS_COUNT])
{
  const FLOAT x = params->L[0] * params->L[0];
  const FLOAT y = params->L[1] * params->L[1];
  const FLOAT z = params->L[2] * params->L[2];
  domain->at = FLOAT_V(M_PI) * SQRT(FLOAT_V(4.0) / x + FLOAT_V(1.0) / y + FLOAT_V(4.0) / z);

  FLOAT* samples = malloc((domain->owned[0] + domain->owned[1] + domain->owned[2]) * sizeof(FLOAT));
  if (samples == NULL)
  {
    fprintf(stderr, "Memory allocation failed for sin arrays\n");
    exit(EXIT_FAILURE);
  }
  domain->sin_axis[0] = samples;
  domain->sin_axis[1] = samples + domain->owned[0];
  domain->sin_axis[2] = domain->sin_axis[1] + domain->owned[1];

  for (INT i = 0; i < domain->owned[0]; ++i)
  {
    domain->sin_axis[0][i] =
      SIN(FLOAT_V(2.0 * M_PI) / params->L[0] * ((i + offsets[0]) * domain->h[0]));
  }
  for (INT i = 0; i < domain->owned[1]; ++i)
  {
    domain->sin_axis[1][i] =
      SIN(FLOAT_V(M_PI) * (((i + offsets[1]) * domain->h[1]) / params->L[1] + FLOAT_V(1.f)));
  }
  for (INT i = 0; i < domain->owned[2]; ++i)
  {
    domain->sin_axis[2][i] =
      SIN(FLOAT_V(2.0 * M_PI) * (((i + offsets[2]) * domain->h[2]) / params->L[2] + FLOAT_V(1.f)));
  }
}

static void check_cfl(const struct SolverDomain* domain)
{
  const FLOAT hx = domain->h[0];
  const FLOAT hy = domain->h[1];
  const FLOAT hz = domain->h[2];
  const FLOAT tau = domain->tau;
  const FLOAT cfl2 = tau * tau * (1.0 / (hx * hx) + 1.0 / (hy * hy) + 1.0 / (hz * hz));
  if (cfl2 > FLOAT_V(1.0))
  {
    fprintf(stderr, "Error: stability condition violated! CFL = sqrt(%g)\n", cfl2);
    exit(EXIT_FAILURE);
  }
}

Solver* solver_create(MPI_Comm comm, const struct SolverParams* params)
{
  Solver* solver = calloc(1, sizeof(*solver));
  if (solver == NULL)
  {
    fprintf(stderr, "Memory allocation failed for solver\n");
    exit(EXIT_FAILURE);
  }
  struct SolverDomain* domain = &solver->domain;
  domain->comm = comm;
  for (int d = 0; d < AXIS_COUNT; ++d)
    domain->h[d] = params->L[d] / FLOAT_V(params->N);
  domain->tau = params->T / FLOAT_V(params->K);
  INT offsets[AXIS_COUNT];
  init_geometry(domain, params->N, offsets);
  init_analytical_solution(domain, params, offsets);
  check_cfl(domain);
#if MPI_OVERLAP
  split_update_regions(solver);
#endif
  solver->backend = solver_backend_create(domain);
  return solver;
}

void solver_destroy(Solver* solver)
{
  solver_backend_destroy(solver->backend);
  free(solver->domain.sin_axis[0]);
  free(solver);
}

void solver_zero_step(Solver* solver)
{
  solver_backend_zero_step(solver->backend);
}

static FLOAT advance(Solver* solver, INT step)
{
  SolverBackend* backend = solver->backend;
  solver_backend_begin_exchange(backend);
#if MPI_OVERLAP
  solver_backend_compute(backend, &solver->interior, 1, step);
  solver_backend_finish_exchange(backend);
  if (solver->boundary_count > 0)
    solver_backend_compute(backend, solver->boundary, solver->boundary_count, step);
#else
  solver_backend_finish_exchange(backend);
  solver_backend_compute(backend, &solver->domain.update, 1, step);
#endif

  const FLOAT local_error = solver_backend_finish_step(backend);
  FLOAT error = local_error;
  MPI_TIMER_BEGIN(reduce);
  MPI_Reduce(&local_error, &error, 1, SOLVER_MPI_FLOAT, MPI_MAX, 0, solver->domain.comm);
  MPI_TIMER_END(reduce, mpi_reduce);
  return error;
}

FLOAT solver_first_step(Solver* solver)
{
  return advance(solver, 1);
}

FLOAT solver_next_step(Solver* solver, INT step)
{
  return advance(solver, step);
}
