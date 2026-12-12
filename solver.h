#ifndef SOLVER_H
#define SOLVER_H

#include <math.h>
#include <stdlib.h>

#ifdef MPI_STUB
#include "mpiStub.h"
#else
#include <mpi.h>
#endif

#ifndef USE_FLOAT
typedef double FLOAT;
#define SIN sin
#define COS cos
#define SQRT sqrt
#define ABS fabs
#define STRTOF strtod
#define SOLVER_MPI_FLOAT MPI_DOUBLE
#else
typedef float FLOAT;
#define SIN sinf
#define COS cosf
#define SQRT sqrtf
#define ABS fabsf
#define STRTOF strtof
#define SOLVER_MPI_FLOAT MPI_FLOAT
#endif

#define FLOAT_V(x) ((FLOAT)(x))
typedef long INT;

#define PERIODIC_X 1
#define PERIODIC_Y 0
#define PERIODIC_Z 1

typedef struct Solver Solver;

struct SolverParams
{
  INT N, K;
  FLOAT L[3];
  FLOAT T;
};

#ifdef __cplusplus
extern "C"
{
#endif

  /* The caller owns the 3D Cartesian communicator with the PERIODIC_* settings. */
  Solver* solver_create(MPI_Comm comm, const struct SolverParams* params);
  void solver_destroy(Solver* solver);

  void solver_zero_step(Solver* solver);
  /* All ranks call the steps in order. The returned error is global on Cartesian rank 0. */
  FLOAT solver_first_step(Solver* solver);
  FLOAT solver_next_step(Solver* solver, INT step);

#ifdef __cplusplus
}
#endif

#endif
