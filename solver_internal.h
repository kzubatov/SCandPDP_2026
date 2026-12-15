#ifndef SOLVER_INTERNAL_H
#define SOLVER_INTERNAL_H

#include "solver.h"
#include "profile.h"

#ifndef MPI_OVERLAP
#define MPI_OVERLAP 1
#endif

#define MAX(a, b) ((a) > (b) ? (a) : (b))

enum
{
  AXIS_COUNT = 3,
  FACE_COUNT = 2 * AXIS_COUNT
};

/* Half-open ranges in local storage coordinates, including the halo offset. */
struct SolverBox
{
  INT begin[AXIS_COUNT];
  INT end[AXIS_COUNT];
};

struct SolverFace
{
  int send_to;
  int recv_from;
  INT send_plane;
  INT recv_plane;
};

struct SolverDomain
{
  MPI_Comm comm;
  INT size[AXIS_COUNT];
  INT owned[AXIS_COUNT];
  int halo_prev[AXIS_COUNT];
  struct SolverFace faces[FACE_COUNT];
  int wrap_send_to[AXIS_COUNT];
  struct SolverBox update;
  FLOAT h[AXIS_COUNT];
  FLOAT tau, at;
  FLOAT* sin_axis[AXIS_COUNT];
};

typedef struct SolverBackend SolverBackend;

#ifdef __cplusplus
extern "C"
{
#endif

  SolverBackend* solver_backend_create(const struct SolverDomain* domain);
  void solver_backend_destroy(SolverBackend* backend);
  void solver_backend_zero_step(SolverBackend* backend);
  void solver_backend_begin_exchange(SolverBackend* backend);
  void solver_backend_finish_exchange(SolverBackend* backend);
  /* Compute into the other time layer and accumulate the local error across regions. */
  void solver_backend_compute(
    SolverBackend* backend, const struct SolverBox boxes[], int count, INT step);
  /* Complete the step, rotate the time layers, and return the accumulated local error. */
  FLOAT solver_backend_finish_step(SolverBackend* backend);

#ifdef __cplusplus
}
#endif

#endif
