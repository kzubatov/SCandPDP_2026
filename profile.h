#ifndef SOLVER_PROFILE_H
#define SOLVER_PROFILE_H

#if defined(PROFILE) && !defined(TEST_CORRECTNESS)
#define SOLVER_PROFILE

// clang-format off
#define PROFILE_FIELDS(X) \
  X(init) \
  X(solve) \
  X(cleanup) \
  X(zero_step) \
  X(first_update) \
  X(next_update) \
  X(mpi_post) \
  X(mpi_wait) \
  X(mpi_reduce) \
  X(pack) \
  X(unpack) \
  X(copy_plane) \
  X(halo_wait) \
  X(host_halo_sync) \
  X(h2d_init) \
  X(h2d_halo) \
  X(d2h_halo) \
  X(d2h_error) \
  X(reduce_error) \
  X(reduce_partials) \
  X(gpu_memset)
// clang-format on

#define STAT_ENUM(name) STAT_##name,
enum ProfileField
{
  PROFILE_FIELDS(STAT_ENUM) STAT_COUNT
};
#undef STAT_ENUM

#ifdef __cplusplus
extern "C"
{
#endif
  extern double profile_seconds[STAT_COUNT];
#ifdef __cplusplus
}
#endif

#define TIMER_BEGIN(id) const double start_##id = MPI_Wtime()
#define TIMER_END(id, field) (profile_seconds[field] += MPI_Wtime() - start_##id)
#else
#define TIMER_BEGIN(id) ((void)0)
#define TIMER_END(id, field) ((void)0)
#endif

#if defined(SOLVER_PROFILE) && !defined(MPI_STUB)
#define MPI_TIMER_BEGIN(id) TIMER_BEGIN(id)
#define MPI_TIMER_END(id, field) TIMER_END(id, STAT_##field)
#else
#define MPI_TIMER_BEGIN(id) ((void)0)
#define MPI_TIMER_END(id, field) ((void)0)
#endif

#endif
