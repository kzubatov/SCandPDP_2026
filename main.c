#include "helpers.h"
#include "solver.h"
#include "profile.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef SOLVER_PROFILE
#include <time.h>

double profile_seconds[STAT_COUNT];

static double wall_time(void)
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static void print_profile(const double* maxima, double finalize, double total)
{
#define STAT_NAME(name) #name,
  static const char* names[] = {PROFILE_FIELDS(STAT_NAME)};
#undef STAT_NAME
  for (int i = 0; i < STAT_COUNT; ++i)
    printf("profile %s %.12g\n", names[i], maxima[i]);
  printf("profile finalize_root %.12g\nprofile total_root %.12g\n", finalize, total);
}
#endif

static void process_cla(int argc, char* argv[], struct SolverParams* params)
{
  if (argc != 7)
  {
    fprintf(stderr, "Usage: %s <N> <Lx> <Ly> <Lz> <T> <K>\n", argv[0]);
    exit(EXIT_FAILURE);
  }

  errno = 0;
  {
    params->N = strtol(argv[1], NULL, 10);
    if (errno != 0 || params->N <= 0L)
    {
      fprintf(stderr, "Invalid value for N: %s\n", argv[1]);
      exit(EXIT_FAILURE);
    }
  }

  {
    for (int i = 0; i < 3; i++)
    {
      params->L[i] = STRTOF(argv[i + 2], NULL);
      if (errno != 0 || params->L[i] <= 0)
      {
        fprintf(stderr, "Invalid value for L[%d]: %s\n", i, argv[i + 2]);
        exit(EXIT_FAILURE);
      }
    }
  }

  {
    params->T = STRTOF(argv[5], NULL);
    if (errno != 0 || params->T <= 0)
    {
      fprintf(stderr, "Invalid value for T: %s\n", argv[5]);
      exit(EXIT_FAILURE);
    }
  }

  {
    params->K = strtol(argv[6], NULL, 10);
    if (errno != 0 || params->K <= 0L)
    {
      fprintf(stderr, "Invalid value for K: %s\n", argv[6]);
      exit(EXIT_FAILURE);
    }
  }
}

#ifndef TEST_CORRECTNESS
static double get_time(void)
{
#ifdef _OPENMP
  return omp_get_wtime();
#else
  return MPI_Wtime();
#endif
}
#endif

static void print_proc_info(int mpi_size, int mpi_rank)
{
  if (mpi_rank == 0)
  {
    if (mpi_size > 1)
    {
      PRINT_VERBOSE("Running with %d MPI processes\n", mpi_size);
    }
#ifdef _OPENMP
    PRINT_VERBOSE("Running with OpenMP using %d threads\n", omp_get_max_threads());
#endif
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

int main(int argc, char* argv[])
{
#ifdef SOLVER_PROFILE
  const double start = wall_time();
#endif
  {
    const int code = MPI_Init(&argc, &argv);
    G_ASSERTF(code == MPI_SUCCESS, "MPI_Init failed with %d!", code);
  }

  int size, myrank;
  MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  print_proc_info(size, myrank);

  int dims[3] = {0};
  MPI_Dims_create(size, 3, dims);
  G_ASSERTF(
    dims[0] * dims[1] * dims[2] == size,
    "Dims (%d, %d, %d) don't match to num proc %d!",
    dims[0],
    dims[1],
    dims[2],
    size);

  if (myrank == 0 && size > 1)
  {
    PRINT_VERBOSE("MPI Grid (XYZ) (%d, %d, %d)\n", dims[0], dims[1], dims[2]);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  MPI_Comm cube_comm = MPI_COMM_NULL;
  {
    int period[] = {PERIODIC_X, PERIODIC_Y, PERIODIC_Z};
    int reorder = 0;
    const int code = MPI_Cart_create(MPI_COMM_WORLD, 3, dims, period, reorder, &cube_comm);
    G_ASSERTF(code == MPI_SUCCESS, "Failed to create cube comm %d!", code);
    G_ASSERTF(cube_comm != MPI_COMM_NULL, "Cube comm is MPI_COMM_NULL, impossible!");
  }

  struct SolverParams params;
  process_cla(argc, argv, &params);
  Solver* solver = solver_create(cube_comm, &params);
#ifdef SOLVER_PROFILE
  profile_seconds[STAT_init] = wall_time() - start;
  MPI_Barrier(cube_comm);
#endif

#ifndef TEST_CORRECTNESS
  const double before = get_time();
#endif

  solver_zero_step(solver);
  FLOAT maxError = solver_first_step(solver);
  for (INT t = 2; t <= params.K; ++t)
  {
    const FLOAT error = solver_next_step(solver, t);
    maxError = maxError > error ? maxError : error;
  }

#ifndef TEST_CORRECTNESS
  const double myTimeTotal = get_time() - before;
#ifdef SOLVER_PROFILE
  profile_seconds[STAT_solve] = myTimeTotal;
#endif
  double timeTotal = myTimeTotal;
  MPI_Reduce(&myTimeTotal, &timeTotal, 1, MPI_DOUBLE, MPI_MAX, 0, cube_comm);
  if (myrank == 0)
    PRINT_TIME("Total time: %g seconds\n", timeTotal);
#endif

  if (myrank == 0)
    printf("Max error: %g\n", maxError);
  MPI_Barrier(cube_comm);

#ifdef SOLVER_PROFILE
  const double cleanup = wall_time();
#endif
  solver_destroy(solver);
  MPI_Comm_free(&cube_comm);
#ifdef SOLVER_PROFILE
  profile_seconds[STAT_cleanup] = wall_time() - cleanup;
  double maxima[STAT_COUNT];
  MPI_Reduce(profile_seconds, maxima, STAT_COUNT, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  const double finalizing = wall_time();
#endif

  {
    int code = MPI_Finalize();
    G_ASSERTF(code == MPI_SUCCESS, "MPI_Finalize failed with code %d!", code);
  }

#ifdef SOLVER_PROFILE
  const double end = wall_time();
  if (myrank == 0)
    print_profile(maxima, end - finalizing, end - start);
#endif
  return 0;
}
