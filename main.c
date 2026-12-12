#include "helpers.h"

#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <errno.h>

#ifdef MPI_STUB
#include "mpiStub.h"
#else
#include <mpi.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef MPI_OVERLAP
#define MPI_OVERLAP 1
#endif

#ifndef USE_FLOAT
#define FLOAT double
#define SIN sin
#define COS cos
#define SQRT sqrt
#define STRTOF strtod
#define ABS fabs
#else
#define FLOAT float
#define SIN sinf
#define COS cosf
#define SQRT sqrtf
#define STRTOF strtof
#define ABS fabsf
#endif

#ifdef _OPENMP
#define PRAGMA_OMP(x) _Pragma(#x)
#else
#define PRAGMA_OMP(x)
#endif

#define FLOAT_FMT "%g"
#define FLOAT_V(x) ((FLOAT)(x))
#define INT long
#define STRTOI strtol

#define PERIODIC_X 1
#define PERIODIC_Y 0
#define PERIODIC_Z 1

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) > (b) ? (b) : (a))
#define PREV(AXIS, i, N) (PERIODIC_##AXIS ? (((i) == 0 ? ((N) - 2) : ((i) - 1))) : ((i) - 1))
#define NEXT(AXIS, i, N) (PERIODIC_##AXIS ? (((i) == ((N) - 1) ? 1 : ((i) + 1))) : ((i) + 1))

#define AT(i, j, k, Nx, Ny, Nz) ((i) * (Ny) * (Nz) + (j) * (Nz) + (k))

struct L
{
  FLOAT x, y, z;
};

struct SubBlockInfo
{
  int mpi_cube_rank;
  int mpi_cube_coords[3];

  INT x_offset;
  INT y_offset;
  INT z_offset;

  INT x_len;
  INT y_len;
  INT z_len;
};

struct TransferInfo
{
  int x_prev, x_next;
  int y_prev, y_next;
  int z_prev, z_next;
};

struct Context
{
  struct SubBlockInfo info;
  struct TransferInfo send_to;
  struct TransferInfo recv_from;
  int wrap_send_to[3];
  INT N, K;
  FLOAT T;
  struct L l;
  FLOAT at;
  FLOAT hx, hy, hz;
  FLOAT tau;
  FLOAT* sinX;
  FLOAT* sinY;
  FLOAT* sinZ;
};

MPI_Comm cube_comm = MPI_COMM_NULL;

enum
{
  X_PREV,
  X_NEXT,
  Y_PREV,
  Y_NEXT,
  Z_PREV,
  Z_NEXT,
  FACE_COUNT,
  MAX_HALO_REQUESTS = 2 * FACE_COUNT + 3
};

MPI_Datatype send_slice[FACE_COUNT];
MPI_Datatype recv_slice[FACE_COUNT];

static FLOAT calc_at(const struct L* l)
{
  const FLOAT x = l->x * l->x;
  const FLOAT y = l->y * l->y;
  const FLOAT z = l->z * l->z;
  return FLOAT_V(M_PI) * SQRT(FLOAT_V(4.0) / x + FLOAT_V(1.0) / y + FLOAT_V(4.0) / z);
}

static FLOAT analytical_solution(INT x, INT y, INT z, FLOAT t, const struct Context* ctx)
{
  const FLOAT cosAt = COS(ctx->at * t + FLOAT_V(M_PI));
  return ctx->sinX[x - ctx->info.x_offset] * ctx->sinY[y - ctx->info.y_offset] *
    ctx->sinZ[z - ctx->info.z_offset] * cosAt;
}

static void partition(INT N, int parts, int coord, INT* offset, INT* len)
{
  const INT base = N / parts;
  const INT rem = N % parts;
  *len = base + (coord < rem);
  *offset = coord * base + MIN(coord, rem);
}

static void create_slice(
  const int sizes[3],
  const int subsizes[3],
  const int starts[3],
  MPI_Datatype base_type,
  MPI_Datatype* result)
{
  MPI_Type_create_subarray(3, sizes, subsizes, starts, MPI_ORDER_C, base_type, result);

  MPI_Type_commit(result);
}


static void process_cla(int argc, char* argv[], struct Context* ctx)
{
  if (argc != 7)
  {
    fprintf(stderr, "Usage: %s <N> <Lx> <Ly> <Lz> <T> <K>\n", argv[0]);
    exit(EXIT_FAILURE);
  }

  errno = 0;
  {
    ctx->N = STRTOI(argv[1], NULL, 10);
    if (errno != 0 || ctx->N <= 0L)
    {
      fprintf(stderr, "Invalid value for N: %s\n", argv[1]);
      exit(EXIT_FAILURE);
    }
  }

  {
    FLOAT lValues[3];
    for (int i = 0; i < 3; i++)
    {
      lValues[i] = STRTOF(argv[i + 2], NULL);
      if (errno != 0 || lValues[i] <= FLOAT_V(0))
      {
        fprintf(stderr, "Invalid value for L[%d]: %s\n", i, argv[i + 2]);
        exit(EXIT_FAILURE);
      }
    }
    ctx->l.x = lValues[0];
    ctx->l.y = lValues[1];
    ctx->l.z = lValues[2];
  }

  {
    ctx->T = STRTOF(argv[5], NULL);
    if (errno != 0 || ctx->T <= FLOAT_V(0))
    {
      fprintf(stderr, "Invalid value for T: %s\n", argv[5]);
      exit(EXIT_FAILURE);
    }
  }

  {
    ctx->K = STRTOI(argv[6], NULL, 10);
    if (errno != 0 || ctx->K <= 0L)
    {
      fprintf(stderr, "Invalid value for K: %s\n", argv[6]);
      exit(EXIT_FAILURE);
    }
  }

  ctx->at = calc_at(&ctx->l);

  ctx->hx = ctx->l.x / FLOAT_V(ctx->N);
  ctx->hy = ctx->l.y / FLOAT_V(ctx->N);
  ctx->hz = ctx->l.z / FLOAT_V(ctx->N);

  ctx->tau = ctx->T / FLOAT_V(ctx->K);

  int dims[3];
  int coords[3];
  int periods[3];
  MPI_Cart_get(cube_comm, 3, dims, periods, coords);

  for (int d = 0; d < 3; ++d)
  {
    if (dims[d] > ctx->N)
    {
      fprintf(stderr, "MPI grid has more blocks than grid intervals along axis %d\n", d);
      MPI_Finalize();
      exit(EXIT_FAILURE);
    }
  }

  partition(ctx->N, dims[0], coords[0], &ctx->info.x_offset, &ctx->info.x_len);
  partition(ctx->N, dims[1], coords[1], &ctx->info.y_offset, &ctx->info.y_len);
  partition(ctx->N, dims[2], coords[2], &ctx->info.z_offset, &ctx->info.z_len);

  const int additionX = (ctx->info.x_offset + ctx->info.x_len == ctx->N);
  const int additionY = (ctx->info.y_offset + ctx->info.y_len == ctx->N);
  const int additionZ = (ctx->info.z_offset + ctx->info.z_len == ctx->N);

  FLOAT* sn = malloc(
    (ctx->info.x_len + additionX + ctx->info.y_len + additionY + ctx->info.z_len + additionZ) *
    sizeof(FLOAT));
  if (sn == NULL)
  {
    fprintf(stderr, "Memory allocation failed for sin arrays\n");
    exit(EXIT_FAILURE);
  }

  ctx->sinX = sn;
  ctx->sinY = sn + ctx->info.x_len + additionX;
  ctx->sinZ = sn + ctx->info.x_len + additionX + ctx->info.y_len + additionY;

  for (INT i = 0; i < ctx->info.x_len + additionX; ++i)
  {
    ctx->sinX[i] = SIN(FLOAT_V(2.0 * M_PI) / ctx->l.x * ((i + ctx->info.x_offset) * ctx->hx));
  }
  for (INT i = 0; i < ctx->info.y_len + additionY; ++i)
  {
    ctx->sinY[i] =
      SIN(FLOAT_V(M_PI) * (((i + ctx->info.y_offset) * ctx->hy) / ctx->l.y + FLOAT_V(1.f)));
  }
  for (INT i = 0; i < ctx->info.z_len + additionZ; ++i)
  {
    ctx->sinZ[i] =
      SIN(FLOAT_V(2.0 * M_PI) * (((i + ctx->info.z_offset) * ctx->hz) / ctx->l.z + FLOAT_V(1.f)));
  }

  MPI_Cart_shift(cube_comm, 0, 1, &ctx->recv_from.x_prev, &ctx->send_to.x_next);
  MPI_Cart_shift(cube_comm, 1, 1, &ctx->recv_from.y_prev, &ctx->send_to.y_next);
  MPI_Cart_shift(cube_comm, 2, 1, &ctx->recv_from.z_prev, &ctx->send_to.z_next);

  ctx->send_to.x_prev = ctx->recv_from.x_prev;
  ctx->send_to.y_prev = ctx->recv_from.y_prev;
  ctx->send_to.z_prev = ctx->recv_from.z_prev;

  ctx->recv_from.x_next = ctx->send_to.x_next;
  ctx->recv_from.y_next = ctx->send_to.y_next;
  ctx->recv_from.z_next = ctx->send_to.z_next;

  const int swapPrev[3] = {
    ctx->recv_from.x_prev != MPI_PROC_NULL,
    ctx->recv_from.y_prev != MPI_PROC_NULL,
    ctx->recv_from.z_prev != MPI_PROC_NULL};

  const int swapNext[3] = {
    ctx->recv_from.x_next != MPI_PROC_NULL,
    ctx->recv_from.y_next != MPI_PROC_NULL,
    ctx->recv_from.z_next != MPI_PROC_NULL};

  const int addition[3] = {additionX, additionY, additionZ};

  const INT len[3] = {(int)ctx->info.x_len, (int)ctx->info.y_len, (int)ctx->info.z_len};

  int sizes[3];
  int owned[3];

  for (int d = 0; d < 3; ++d)
  {
    sizes[d] = len[d] + swapPrev[d] + swapNext[d] + addition[d];
    owned[d] = len[d] + addition[d];
  }

  const MPI_Datatype base_type = sizeof(FLOAT) == 8 ? MPI_DOUBLE : MPI_FLOAT;

  const int prev[3] = {ctx->recv_from.x_prev, ctx->recv_from.y_prev, ctx->recv_from.z_prev};

  int* const send_prev[3] = {&ctx->send_to.x_prev, &ctx->send_to.y_prev, &ctx->send_to.z_prev};
  int* const recv_next[3] = {
    &ctx->recv_from.x_next, &ctx->recv_from.y_next, &ctx->recv_from.z_next};

  for (int d = 0; d < 3; ++d)
  {
    ctx->wrap_send_to[d] = MPI_PROC_NULL;
    if (periods[d] && dims[d] > 1 && ctx->N == dims[d])
    {
      // The first block owns only node 0. Send node 1 directly from the second block.
      if (coords[d] == 0)
        *send_prev[d] = MPI_PROC_NULL;
      if (coords[d] == 1)
      {
        int unused;
        MPI_Cart_shift(cube_comm, d, 2, &ctx->wrap_send_to[d], &unused);
      }
      if (coords[d] == dims[d] - 1)
      {
        int unused;
        MPI_Cart_shift(cube_comm, d, 2, &unused, recv_next[d]);
      }
    }

    int subsizes[3] = {owned[0], owned[1], owned[2]};
    int starts[3] = {swapPrev[0], swapPrev[1], swapPrev[2]};

    subsizes[d] = 1;

    send_slice[2 * d] = MPI_DATATYPE_NULL;
    send_slice[2 * d + 1] = MPI_DATATYPE_NULL;
    recv_slice[2 * d] = MPI_DATATYPE_NULL;
    recv_slice[2 * d + 1] = MPI_DATATYPE_NULL;

    if (prev[d] != MPI_PROC_NULL)
    {
      if (*send_prev[d] != MPI_PROC_NULL)
      {
        starts[d] = swapPrev[d] + (periods[d] && coords[d] == 0 ? 1 : 0);
        create_slice(sizes, subsizes, starts, base_type, &send_slice[2 * d]);
      }

      starts[d] = 0;
      create_slice(sizes, subsizes, starts, base_type, &recv_slice[2 * d]);
    }

    if (*recv_next[d] != MPI_PROC_NULL)
    {
      starts[d] = swapPrev[d] + len[d] - 1;
      create_slice(sizes, subsizes, starts, base_type, &send_slice[2 * d + 1]);

      starts[d] = swapPrev[d] + len[d] + addition[d];
      create_slice(sizes, subsizes, starts, base_type, &recv_slice[2 * d + 1]);
    }
  }
}

static FLOAT* init_grid_zeros(const struct Context* ctx)
{
  const int additionX = (ctx->info.x_offset + ctx->info.x_len == ctx->N);
  const int additionY = (ctx->info.y_offset + ctx->info.y_len == ctx->N);
  const int additionZ = (ctx->info.z_offset + ctx->info.z_len == ctx->N);

  const INT Nx = ctx->info.x_len + (ctx->recv_from.x_prev != MPI_PROC_NULL) +
    (ctx->recv_from.x_next != MPI_PROC_NULL) + additionX;
  const INT Ny = ctx->info.y_len + (ctx->recv_from.y_prev != MPI_PROC_NULL) +
    (ctx->recv_from.y_next != MPI_PROC_NULL) + additionY;
  const INT Nz = ctx->info.z_len + (ctx->recv_from.z_prev != MPI_PROC_NULL) +
    (ctx->recv_from.z_next != MPI_PROC_NULL) + additionZ;

  FLOAT* grid = (FLOAT*)calloc(Nx * Ny * Nz, sizeof(FLOAT));
  if (grid == NULL)
  {
    fprintf(stderr, "Memory allocation failed for grid\n");
    exit(EXIT_FAILURE);
  }
  return grid;
}

static void get_zero_step(FLOAT* grid, struct Context ctx)
{
  INT i, j, k;

  const int prevBufferXoffset = (ctx.recv_from.x_prev != MPI_PROC_NULL);
  const int nextBufferXoffset = (ctx.recv_from.x_next != MPI_PROC_NULL);
  const int prevBufferYoffset = (ctx.recv_from.y_prev != MPI_PROC_NULL);
  const int nextBufferYoffset = (ctx.recv_from.y_next != MPI_PROC_NULL);
  const int prevBufferZoffset = (ctx.recv_from.z_prev != MPI_PROC_NULL);
  const int nextBufferZoffset = (ctx.recv_from.z_next != MPI_PROC_NULL);

  const int additionX = (ctx.info.x_offset + ctx.info.x_len == ctx.N);
  const int additionY = (ctx.info.y_offset + ctx.info.y_len == ctx.N);
  const int additionZ = (ctx.info.z_offset + ctx.info.z_len == ctx.N);

  const INT iStart = ctx.info.x_offset == 0 ? 1 - PERIODIC_X : 0;
  const INT jStart = ctx.info.y_offset == 0 ? 1 - PERIODIC_Y : 0;
  const INT kStart = ctx.info.z_offset == 0 ? 1 - PERIODIC_Z : 0;
  const INT iEnd = additionX ? ctx.info.x_len + PERIODIC_X : ctx.info.x_len;
  const INT jEnd = additionY ? ctx.info.y_len + PERIODIC_Y : ctx.info.y_len;
  const INT kEnd = additionZ ? ctx.info.z_len + PERIODIC_Z : ctx.info.z_len;

  const INT Nx = ctx.info.x_len + additionX + prevBufferXoffset + nextBufferXoffset;
  G_UNUSED(Nx);
  const INT Ny = ctx.info.y_len + additionY + prevBufferYoffset + nextBufferYoffset;
  const INT Nz = ctx.info.z_len + additionZ + prevBufferZoffset + nextBufferZoffset;

  PRAGMA_OMP(omp parallel for collapse(2) default(shared) private(i, j, k) firstprivate(ctx))
  for (i = iStart; i < iEnd; ++i)
    for (j = jStart; j < jEnd; ++j)
      for (k = kStart; k < kEnd; ++k)
        grid[AT(i + prevBufferXoffset, j + prevBufferYoffset, k + prevBufferZoffset, Nx, Ny, Nz)] =
          analytical_solution(
            i + ctx.info.x_offset, j + ctx.info.y_offset, k + ctx.info.z_offset, FLOAT_V(0), &ctx);
}

static void exchange_borders(
  FLOAT* grid, const struct Context* ctx, MPI_Request requests[], int* count)
{
  const int send_to[6] = {
    ctx->send_to.x_prev,
    ctx->send_to.x_next,
    ctx->send_to.y_prev,
    ctx->send_to.y_next,
    ctx->send_to.z_prev,
    ctx->send_to.z_next};

  const int recv_from[6] = {
    ctx->recv_from.x_prev,
    ctx->recv_from.x_next,
    ctx->recv_from.y_prev,
    ctx->recv_from.y_next,
    ctx->recv_from.z_prev,
    ctx->recv_from.z_next};

  *count = 0;

  for (int d = 0; d < FACE_COUNT; ++d)
  {
    if (recv_from[d] == MPI_PROC_NULL)
      continue;

    MPI_Irecv(grid, 1, recv_slice[d], recv_from[d], d ^ 1, cube_comm, &requests[(*count)++]);
  }

  for (int d = 0; d < FACE_COUNT; ++d)
  {
    if (send_to[d] == MPI_PROC_NULL)
      continue;

    MPI_Isend(grid, 1, send_slice[d], send_to[d], d, cube_comm, &requests[(*count)++]);
  }

  for (int d = 0; d < 3; ++d)
  {
    if (ctx->wrap_send_to[d] != MPI_PROC_NULL)
    {
      MPI_Isend(
        grid, 1, send_slice[2 * d], ctx->wrap_send_to[d], 2 * d, cube_comm, &requests[(*count)++]);
    }
  }

#if !MPI_OVERLAP
  MPI_Waitall(*count, requests, MPI_STATUSES_IGNORE);
#endif
}

#if MPI_OVERLAP
static int should_update_face(INT start, INT end, int has_prev, int has_next, int side)
{
  // An empty interval has no faces, and both sides of a one-node interval share a face.
  return start < end && (side == 0 ? has_prev : has_next && (!has_prev || end - start > 1));
}
#endif

static FLOAT get_first_step(FLOAT* next_grid, FLOAT* grid, struct Context ctx)
{
  const FLOAT hx = ctx.hx;
  const FLOAT hy = ctx.hy;
  const FLOAT hz = ctx.hz;

  const FLOAT hx2 = hx * hx;
  const FLOAT hy2 = hy * hy;
  const FLOAT hz2 = hz * hz;

  const FLOAT tau = ctx.T / FLOAT_V(ctx.K);
  const FLOAT halfTau2 = FLOAT_V(0.5) * tau * tau;

  const int prevBufferXoffset = (ctx.recv_from.x_prev != MPI_PROC_NULL);
  const int nextBufferXoffset = (ctx.recv_from.x_next != MPI_PROC_NULL);
  const int prevBufferYoffset = (ctx.recv_from.y_prev != MPI_PROC_NULL);
  const int nextBufferYoffset = (ctx.recv_from.y_next != MPI_PROC_NULL);
  const int prevBufferZoffset = (ctx.recv_from.z_prev != MPI_PROC_NULL);
  const int nextBufferZoffset = (ctx.recv_from.z_next != MPI_PROC_NULL);

  const int additionX = (ctx.info.x_offset + ctx.info.x_len == ctx.N);
  const int additionY = (ctx.info.y_offset + ctx.info.y_len == ctx.N);
  const int additionZ = (ctx.info.z_offset + ctx.info.z_len == ctx.N);

  const INT iStart = ctx.info.x_offset == 0 ? 1 - PERIODIC_X : 0;
  const INT jStart = ctx.info.y_offset == 0 ? 1 - PERIODIC_Y : 0;
  const INT kStart = ctx.info.z_offset == 0 ? 1 - PERIODIC_Z : 0;
  const INT iEnd = additionX ? ctx.info.x_len + PERIODIC_X : ctx.info.x_len;
  const INT jEnd = additionY ? ctx.info.y_len + PERIODIC_Y : ctx.info.y_len;
  const INT kEnd = additionZ ? ctx.info.z_len + PERIODIC_Z : ctx.info.z_len;

  const INT Nx = ctx.info.x_len + additionX + prevBufferXoffset + nextBufferXoffset;
  const INT Ny = ctx.info.y_len + additionY + prevBufferYoffset + nextBufferYoffset;
  const INT Nz = ctx.info.z_len + additionZ + prevBufferZoffset + nextBufferZoffset;

  INT i, j, k;
  FLOAT maxError = FLOAT_V(0.0);

  int counter = 0;
  MPI_Request requests[MAX_HALO_REQUESTS];
  exchange_borders(grid, &ctx, requests, &counter);

  PRAGMA_OMP(omp parallel for collapse(2) default(shared) private(i, j, k) firstprivate(ctx) reduction(max : maxError))
  for (i = iStart + MPI_OVERLAP * prevBufferXoffset; i < iEnd - MPI_OVERLAP * nextBufferXoffset;
       ++i)
  {
    for (j = jStart + MPI_OVERLAP * prevBufferYoffset; j < jEnd - MPI_OVERLAP * nextBufferYoffset;
         ++j)
    {
      for (k = kStart + MPI_OVERLAP * prevBufferZoffset; k < kEnd - MPI_OVERLAP * nextBufferZoffset;
           ++k)
      {
        const INT iGrid = i + prevBufferXoffset;
        const INT jGrid = j + prevBufferYoffset;
        const INT kGrid = k + prevBufferZoffset;

        const FLOAT phi_prev_i_jk = grid[AT(PREV(X, iGrid, Nx), jGrid, kGrid, Nx, Ny, Nz)];
        const FLOAT phi_next_i_jk = grid[AT(NEXT(X, iGrid, Nx), jGrid, kGrid, Nx, Ny, Nz)];
        const FLOAT phi_i_prev_jk = grid[AT(iGrid, PREV(Y, jGrid, Ny), kGrid, Nx, Ny, Nz)];
        const FLOAT phi_i_next_jk = grid[AT(iGrid, NEXT(Y, jGrid, Ny), kGrid, Nx, Ny, Nz)];
        const FLOAT phi_i_j_prev_k = grid[AT(iGrid, jGrid, PREV(Z, kGrid, Nz), Nx, Ny, Nz)];
        const FLOAT phi_i_j_next_k = grid[AT(iGrid, jGrid, NEXT(Z, kGrid, Nz), Nx, Ny, Nz)];
        const FLOAT phi_ijk = grid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)];

        const FLOAT laplacian = (phi_prev_i_jk - FLOAT_V(2.0) * phi_ijk + phi_next_i_jk) / hx2 +
          (phi_i_prev_jk - FLOAT_V(2.0) * phi_ijk + phi_i_next_jk) / hy2 +
          (phi_i_j_prev_k - FLOAT_V(2.0) * phi_ijk + phi_i_j_next_k) / hz2;

        next_grid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)] = phi_ijk + halfTau2 * laplacian;

        const FLOAT analytical = analytical_solution(
          ctx.info.x_offset + i, ctx.info.y_offset + j, ctx.info.z_offset + k, tau, &ctx);
        const FLOAT error = ABS(next_grid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)] - analytical);
        maxError = MAX(maxError, error);
      }
    }
  }

#if MPI_OVERLAP
  MPI_Waitall(counter, requests, MPI_STATUSES_IGNORE);

  if (
    prevBufferXoffset || nextBufferXoffset || prevBufferYoffset || nextBufferYoffset ||
    prevBufferZoffset || nextBufferZoffset)
  {
    PRAGMA_OMP(omp parallel default(shared) private(i, j, k) firstprivate(ctx)
                 reduction(max
                           : maxError))

    for (int idx = 0; idx < 2; ++idx)
    {
      if (!should_update_face(iStart, iEnd, prevBufferXoffset, nextBufferXoffset, idx))
        continue;
      i = idx == 0 ? iStart : iEnd - 1;

      PRAGMA_OMP(omp for)
      for (j = jStart; j < jEnd; ++j)
      {
        for (k = kStart; k < kEnd; ++k)
        {
          const INT iGrid = i + prevBufferXoffset;
          const INT jGrid = j + prevBufferYoffset;
          const INT kGrid = k + prevBufferZoffset;

          const FLOAT phi_prev_i_jk = grid[AT(PREV(X, iGrid, Nx), jGrid, kGrid, Nx, Ny, Nz)];
          const FLOAT phi_next_i_jk = grid[AT(NEXT(X, iGrid, Nx), jGrid, kGrid, Nx, Ny, Nz)];
          const FLOAT phi_i_prev_jk = grid[AT(iGrid, PREV(Y, jGrid, Ny), kGrid, Nx, Ny, Nz)];
          const FLOAT phi_i_next_jk = grid[AT(iGrid, NEXT(Y, jGrid, Ny), kGrid, Nx, Ny, Nz)];
          const FLOAT phi_i_j_prev_k = grid[AT(iGrid, jGrid, PREV(Z, kGrid, Nz), Nx, Ny, Nz)];
          const FLOAT phi_i_j_next_k = grid[AT(iGrid, jGrid, NEXT(Z, kGrid, Nz), Nx, Ny, Nz)];
          const FLOAT phi_ijk = grid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)];

          const FLOAT laplacian = (phi_prev_i_jk - FLOAT_V(2.0) * phi_ijk + phi_next_i_jk) / hx2 +
            (phi_i_prev_jk - FLOAT_V(2.0) * phi_ijk + phi_i_next_jk) / hy2 +
            (phi_i_j_prev_k - FLOAT_V(2.0) * phi_ijk + phi_i_j_next_k) / hz2;

          next_grid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)] = phi_ijk + halfTau2 * laplacian;

          const FLOAT analytical = analytical_solution(
            ctx.info.x_offset + i, ctx.info.y_offset + j, ctx.info.z_offset + k, tau, &ctx);
          const FLOAT error = ABS(next_grid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)] - analytical);
          maxError = MAX(maxError, error);
        }
      }
    }

    for (int idx = 0; idx < 2; ++idx)
    {
      if (!should_update_face(jStart, jEnd, prevBufferYoffset, nextBufferYoffset, idx))
        continue;
      j = idx == 0 ? jStart : jEnd - 1;

      PRAGMA_OMP(omp for)
      for (i = iStart + prevBufferXoffset; i < iEnd - nextBufferXoffset; ++i)
      {
        for (k = kStart; k < kEnd; ++k)
        {
          const INT iGrid = i + prevBufferXoffset;
          const INT jGrid = j + prevBufferYoffset;
          const INT kGrid = k + prevBufferZoffset;

          const FLOAT phi_prev_i_jk = grid[AT(PREV(X, iGrid, Nx), jGrid, kGrid, Nx, Ny, Nz)];
          const FLOAT phi_next_i_jk = grid[AT(NEXT(X, iGrid, Nx), jGrid, kGrid, Nx, Ny, Nz)];
          const FLOAT phi_i_prev_jk = grid[AT(iGrid, PREV(Y, jGrid, Ny), kGrid, Nx, Ny, Nz)];
          const FLOAT phi_i_next_jk = grid[AT(iGrid, NEXT(Y, jGrid, Ny), kGrid, Nx, Ny, Nz)];
          const FLOAT phi_i_j_prev_k = grid[AT(iGrid, jGrid, PREV(Z, kGrid, Nz), Nx, Ny, Nz)];
          const FLOAT phi_i_j_next_k = grid[AT(iGrid, jGrid, NEXT(Z, kGrid, Nz), Nx, Ny, Nz)];
          const FLOAT phi_ijk = grid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)];

          const FLOAT laplacian = (phi_prev_i_jk - FLOAT_V(2.0) * phi_ijk + phi_next_i_jk) / hx2 +
            (phi_i_prev_jk - FLOAT_V(2.0) * phi_ijk + phi_i_next_jk) / hy2 +
            (phi_i_j_prev_k - FLOAT_V(2.0) * phi_ijk + phi_i_j_next_k) / hz2;

          next_grid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)] = phi_ijk + halfTau2 * laplacian;

          const FLOAT analytical = analytical_solution(
            ctx.info.x_offset + i, ctx.info.y_offset + j, ctx.info.z_offset + k, tau, &ctx);
          const FLOAT error = ABS(next_grid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)] - analytical);
          maxError = MAX(maxError, error);
        }
      }
    }

    for (int idx = 0; idx < 2; ++idx)
    {
      if (!should_update_face(kStart, kEnd, prevBufferZoffset, nextBufferZoffset, idx))
        continue;
      k = idx == 0 ? kStart : kEnd - 1;

      PRAGMA_OMP(omp for)
      for (i = iStart + prevBufferXoffset; i < iEnd - nextBufferXoffset; ++i)
      {
        for (j = jStart + prevBufferYoffset; j < jEnd - nextBufferYoffset; ++j)
        {
          const INT iGrid = i + prevBufferXoffset;
          const INT jGrid = j + prevBufferYoffset;
          const INT kGrid = k + prevBufferZoffset;

          const FLOAT phi_prev_i_jk = grid[AT(PREV(X, iGrid, Nx), jGrid, kGrid, Nx, Ny, Nz)];
          const FLOAT phi_next_i_jk = grid[AT(NEXT(X, iGrid, Nx), jGrid, kGrid, Nx, Ny, Nz)];
          const FLOAT phi_i_prev_jk = grid[AT(iGrid, PREV(Y, jGrid, Ny), kGrid, Nx, Ny, Nz)];
          const FLOAT phi_i_next_jk = grid[AT(iGrid, NEXT(Y, jGrid, Ny), kGrid, Nx, Ny, Nz)];
          const FLOAT phi_i_j_prev_k = grid[AT(iGrid, jGrid, PREV(Z, kGrid, Nz), Nx, Ny, Nz)];
          const FLOAT phi_i_j_next_k = grid[AT(iGrid, jGrid, NEXT(Z, kGrid, Nz), Nx, Ny, Nz)];
          const FLOAT phi_ijk = grid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)];

          const FLOAT laplacian = (phi_prev_i_jk - FLOAT_V(2.0) * phi_ijk + phi_next_i_jk) / hx2 +
            (phi_i_prev_jk - FLOAT_V(2.0) * phi_ijk + phi_i_next_jk) / hy2 +
            (phi_i_j_prev_k - FLOAT_V(2.0) * phi_ijk + phi_i_j_next_k) / hz2;

          next_grid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)] = phi_ijk + halfTau2 * laplacian;

          const FLOAT analytical = analytical_solution(
            ctx.info.x_offset + i, ctx.info.y_offset + j, ctx.info.z_offset + k, tau, &ctx);
          const FLOAT error = ABS(next_grid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)] - analytical);
          maxError = MAX(maxError, error);
        }
      }
    }
  }
#endif

  FLOAT maxErrorRecv = maxError;
  const MPI_Datatype mpiFloatType = sizeof(FLOAT) == 4 ? MPI_FLOAT : MPI_DOUBLE;
  MPI_Reduce(&maxError, &maxErrorRecv, 1, mpiFloatType, MPI_MAX, 0, cube_comm);

  return maxErrorRecv;
}

// assign cur_grid to prev_grid, save next value at cur_grid
static FLOAT calc_next_step(FLOAT** cur_grid, FLOAT** prev_grid, struct Context ctx, INT t)
{
  const FLOAT hx = ctx.hx;
  const FLOAT hy = ctx.hy;
  const FLOAT hz = ctx.hz;

  const FLOAT hx2Inv = FLOAT_V(1) / (hx * hx);
  const FLOAT hy2Inv = FLOAT_V(1) / (hy * hy);
  const FLOAT hz2Inv = FLOAT_V(1) / (hz * hz);

  const FLOAT tau2 = ctx.tau * ctx.tau;

  FLOAT* prevGrid = *prev_grid;
  FLOAT* curGrid = *cur_grid;
  FLOAT* nextGrid = prevGrid;
  const FLOAT tCur = ctx.tau * FLOAT_V(t);
  FLOAT maxError = FLOAT_V(0.0);

  const int prevBufferXoffset = (ctx.recv_from.x_prev != MPI_PROC_NULL);
  const int nextBufferXoffset = (ctx.recv_from.x_next != MPI_PROC_NULL);
  const int prevBufferYoffset = (ctx.recv_from.y_prev != MPI_PROC_NULL);
  const int nextBufferYoffset = (ctx.recv_from.y_next != MPI_PROC_NULL);
  const int prevBufferZoffset = (ctx.recv_from.z_prev != MPI_PROC_NULL);
  const int nextBufferZoffset = (ctx.recv_from.z_next != MPI_PROC_NULL);

  const int additionX = (ctx.info.x_offset + ctx.info.x_len == ctx.N);
  const int additionY = (ctx.info.y_offset + ctx.info.y_len == ctx.N);
  const int additionZ = (ctx.info.z_offset + ctx.info.z_len == ctx.N);

  const INT iStart = ctx.info.x_offset == 0 ? 1 - PERIODIC_X : 0;
  const INT jStart = ctx.info.y_offset == 0 ? 1 - PERIODIC_Y : 0;
  const INT kStart = ctx.info.z_offset == 0 ? 1 - PERIODIC_Z : 0;
  const INT iEnd = additionX ? ctx.info.x_len + PERIODIC_X : ctx.info.x_len;
  const INT jEnd = additionY ? ctx.info.y_len + PERIODIC_Y : ctx.info.y_len;
  const INT kEnd = additionZ ? ctx.info.z_len + PERIODIC_Z : ctx.info.z_len;

  const INT Nx = ctx.info.x_len + additionX + prevBufferXoffset + nextBufferXoffset;
  const INT Ny = ctx.info.y_len + additionY + prevBufferYoffset + nextBufferYoffset;
  const INT Nz = ctx.info.z_len + additionZ + prevBufferZoffset + nextBufferZoffset;

  INT i, j, k;

  int counter = 0;
  MPI_Request requests[MAX_HALO_REQUESTS];
  exchange_borders(curGrid, &ctx, requests, &counter);

  PRAGMA_OMP(omp parallel for default(shared) private(i, j, k) firstprivate(ctx) reduction(max : maxError) collapse(2))
  for (i = iStart + MPI_OVERLAP * prevBufferXoffset; i < iEnd - MPI_OVERLAP * nextBufferXoffset;
       ++i)
  {
    for (j = jStart + MPI_OVERLAP * prevBufferYoffset; j < jEnd - MPI_OVERLAP * nextBufferYoffset;
         ++j)
    {
      for (k = kStart + MPI_OVERLAP * prevBufferZoffset; k < kEnd - MPI_OVERLAP * nextBufferZoffset;
           ++k)
      {
        const INT iGrid = i + prevBufferXoffset;
        const INT jGrid = j + prevBufferYoffset;
        const INT kGrid = k + prevBufferZoffset;

        const FLOAT phi_prev_i_jk = curGrid[AT(PREV(X, iGrid, Nx), jGrid, kGrid, Nx, Ny, Nz)];
        const FLOAT phi_next_i_jk = curGrid[AT(NEXT(X, iGrid, Nx), jGrid, kGrid, Nx, Ny, Nz)];
        const FLOAT phi_i_prev_jk = curGrid[AT(iGrid, PREV(Y, jGrid, Ny), kGrid, Nx, Ny, Nz)];
        const FLOAT phi_i_next_jk = curGrid[AT(iGrid, NEXT(Y, jGrid, Ny), kGrid, Nx, Ny, Nz)];
        const FLOAT phi_i_j_prev_k = curGrid[AT(iGrid, jGrid, PREV(Z, kGrid, Nz), Nx, Ny, Nz)];
        const FLOAT phi_i_j_next_k = curGrid[AT(iGrid, jGrid, NEXT(Z, kGrid, Nz), Nx, Ny, Nz)];
        const FLOAT phi_ijkTwice = FLOAT_V(2) * curGrid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)];
        const FLOAT phi_ijk_prev = prevGrid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)];

        const FLOAT laplacian = (phi_prev_i_jk - phi_ijkTwice + phi_next_i_jk) * hx2Inv +
          (phi_i_prev_jk - phi_ijkTwice + phi_i_next_jk) * hy2Inv +
          (phi_i_j_prev_k - phi_ijkTwice + phi_i_j_next_k) * hz2Inv;
        nextGrid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)] =
          tau2 * laplacian + phi_ijkTwice - phi_ijk_prev;

        const FLOAT analytical = analytical_solution(
          ctx.info.x_offset + i, ctx.info.y_offset + j, ctx.info.z_offset + k, tCur, &ctx);
        const FLOAT error = ABS(nextGrid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)] - analytical);
        maxError = MAX(maxError, error);
      }
    }
  }

#if MPI_OVERLAP
  MPI_Waitall(counter, requests, MPI_STATUSES_IGNORE);

  if (
    prevBufferXoffset || nextBufferXoffset || prevBufferYoffset || nextBufferYoffset ||
    prevBufferZoffset || nextBufferZoffset)
  {
    PRAGMA_OMP(omp parallel default(shared) private(i, j, k) firstprivate(ctx)
                 reduction(max
                           : maxError))

    for (int idx = 0; idx < 2; ++idx)
    {
      if (!should_update_face(iStart, iEnd, prevBufferXoffset, nextBufferXoffset, idx))
        continue;
      i = idx == 0 ? iStart : iEnd - 1;

      PRAGMA_OMP(omp for)
      for (j = jStart; j < jEnd; ++j)
      {
        for (k = kStart; k < kEnd; ++k)
        {
          const INT iGrid = i + prevBufferXoffset;
          const INT jGrid = j + prevBufferYoffset;
          const INT kGrid = k + prevBufferZoffset;

          const FLOAT phi_prev_i_jk = curGrid[AT(PREV(X, iGrid, Nx), jGrid, kGrid, Nx, Ny, Nz)];
          const FLOAT phi_next_i_jk = curGrid[AT(NEXT(X, iGrid, Nx), jGrid, kGrid, Nx, Ny, Nz)];
          const FLOAT phi_i_prev_jk = curGrid[AT(iGrid, PREV(Y, jGrid, Ny), kGrid, Nx, Ny, Nz)];
          const FLOAT phi_i_next_jk = curGrid[AT(iGrid, NEXT(Y, jGrid, Ny), kGrid, Nx, Ny, Nz)];
          const FLOAT phi_i_j_prev_k = curGrid[AT(iGrid, jGrid, PREV(Z, kGrid, Nz), Nx, Ny, Nz)];
          const FLOAT phi_i_j_next_k = curGrid[AT(iGrid, jGrid, NEXT(Z, kGrid, Nz), Nx, Ny, Nz)];
          const FLOAT phi_ijkTwice = FLOAT_V(2) * curGrid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)];
          const FLOAT phi_ijk_prev = prevGrid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)];

          const FLOAT laplacian = (phi_prev_i_jk - phi_ijkTwice + phi_next_i_jk) * hx2Inv +
            (phi_i_prev_jk - phi_ijkTwice + phi_i_next_jk) * hy2Inv +
            (phi_i_j_prev_k - phi_ijkTwice + phi_i_j_next_k) * hz2Inv;
          nextGrid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)] =
            tau2 * laplacian + phi_ijkTwice - phi_ijk_prev;

          const FLOAT analytical = analytical_solution(
            ctx.info.x_offset + i, ctx.info.y_offset + j, ctx.info.z_offset + k, tCur, &ctx);
          const FLOAT error = ABS(nextGrid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)] - analytical);
          maxError = MAX(maxError, error);
        }
      }
    }

    for (int idx = 0; idx < 2; ++idx)
    {
      if (!should_update_face(jStart, jEnd, prevBufferYoffset, nextBufferYoffset, idx))
        continue;
      j = idx == 0 ? jStart : jEnd - 1;

      PRAGMA_OMP(omp for)
      for (i = iStart + prevBufferXoffset; i < iEnd - nextBufferXoffset; ++i)
      {
        for (k = kStart; k < kEnd; ++k)
        {
          const INT iGrid = i + prevBufferXoffset;
          const INT jGrid = j + prevBufferYoffset;
          const INT kGrid = k + prevBufferZoffset;

          const FLOAT phi_prev_i_jk = curGrid[AT(PREV(X, iGrid, Nx), jGrid, kGrid, Nx, Ny, Nz)];
          const FLOAT phi_next_i_jk = curGrid[AT(NEXT(X, iGrid, Nx), jGrid, kGrid, Nx, Ny, Nz)];
          const FLOAT phi_i_prev_jk = curGrid[AT(iGrid, PREV(Y, jGrid, Ny), kGrid, Nx, Ny, Nz)];
          const FLOAT phi_i_next_jk = curGrid[AT(iGrid, NEXT(Y, jGrid, Ny), kGrid, Nx, Ny, Nz)];
          const FLOAT phi_i_j_prev_k = curGrid[AT(iGrid, jGrid, PREV(Z, kGrid, Nz), Nx, Ny, Nz)];
          const FLOAT phi_i_j_next_k = curGrid[AT(iGrid, jGrid, NEXT(Z, kGrid, Nz), Nx, Ny, Nz)];
          const FLOAT phi_ijkTwice = FLOAT_V(2) * curGrid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)];
          const FLOAT phi_ijk_prev = prevGrid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)];

          const FLOAT laplacian = (phi_prev_i_jk - phi_ijkTwice + phi_next_i_jk) * hx2Inv +
            (phi_i_prev_jk - phi_ijkTwice + phi_i_next_jk) * hy2Inv +
            (phi_i_j_prev_k - phi_ijkTwice + phi_i_j_next_k) * hz2Inv;
          nextGrid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)] =
            tau2 * laplacian + phi_ijkTwice - phi_ijk_prev;

          const FLOAT analytical = analytical_solution(
            ctx.info.x_offset + i, ctx.info.y_offset + j, ctx.info.z_offset + k, tCur, &ctx);
          const FLOAT error = ABS(nextGrid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)] - analytical);
          maxError = MAX(maxError, error);
        }
      }
    }

    for (int idx = 0; idx < 2; ++idx)
    {
      if (!should_update_face(kStart, kEnd, prevBufferZoffset, nextBufferZoffset, idx))
        continue;
      k = idx == 0 ? kStart : kEnd - 1;

      PRAGMA_OMP(omp for)
      for (i = iStart + prevBufferXoffset; i < iEnd - nextBufferXoffset; ++i)
      {
        for (j = jStart + prevBufferYoffset; j < jEnd - nextBufferYoffset; ++j)
        {
          const INT iGrid = i + prevBufferXoffset;
          const INT jGrid = j + prevBufferYoffset;
          const INT kGrid = k + prevBufferZoffset;

          const FLOAT phi_prev_i_jk = curGrid[AT(PREV(X, iGrid, Nx), jGrid, kGrid, Nx, Ny, Nz)];
          const FLOAT phi_next_i_jk = curGrid[AT(NEXT(X, iGrid, Nx), jGrid, kGrid, Nx, Ny, Nz)];
          const FLOAT phi_i_prev_jk = curGrid[AT(iGrid, PREV(Y, jGrid, Ny), kGrid, Nx, Ny, Nz)];
          const FLOAT phi_i_next_jk = curGrid[AT(iGrid, NEXT(Y, jGrid, Ny), kGrid, Nx, Ny, Nz)];
          const FLOAT phi_i_j_prev_k = curGrid[AT(iGrid, jGrid, PREV(Z, kGrid, Nz), Nx, Ny, Nz)];
          const FLOAT phi_i_j_next_k = curGrid[AT(iGrid, jGrid, NEXT(Z, kGrid, Nz), Nx, Ny, Nz)];
          const FLOAT phi_ijkTwice = FLOAT_V(2) * curGrid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)];
          const FLOAT phi_ijk_prev = prevGrid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)];

          const FLOAT laplacian = (phi_prev_i_jk - phi_ijkTwice + phi_next_i_jk) * hx2Inv +
            (phi_i_prev_jk - phi_ijkTwice + phi_i_next_jk) * hy2Inv +
            (phi_i_j_prev_k - phi_ijkTwice + phi_i_j_next_k) * hz2Inv;
          nextGrid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)] =
            tau2 * laplacian + phi_ijkTwice - phi_ijk_prev;

          const FLOAT analytical = analytical_solution(
            ctx.info.x_offset + i, ctx.info.y_offset + j, ctx.info.z_offset + k, tCur, &ctx);
          const FLOAT error = ABS(nextGrid[AT(iGrid, jGrid, kGrid, Nx, Ny, Nz)] - analytical);
          maxError = MAX(maxError, error);
        }
      }
    }
  }
#endif

  *prev_grid = curGrid;
  *cur_grid = nextGrid;

  FLOAT maxErrorRecv = maxError;
  const MPI_Datatype mpiFloatType = sizeof(FLOAT) == 4 ? MPI_FLOAT : MPI_DOUBLE;
  MPI_Reduce(&maxError, &maxErrorRecv, 1, mpiFloatType, MPI_MAX, 0, cube_comm);

  return maxErrorRecv;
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

static void check_cfl(struct Context* const ctx)
{
  const FLOAT hx = ctx->hx;
  const FLOAT hy = ctx->hy;
  const FLOAT hz = ctx->hz;
  const FLOAT tau = ctx->tau;

  const FLOAT cfl2 = tau * tau * (1.0 / (hx * hx) + 1.0 / (hy * hy) + 1.0 / (hz * hz));

  if (cfl2 > FLOAT_V(1.0))
  {
    fprintf(stderr, "Error: stability condition violated! CFL = sqrt(%g)\n", cfl2);
    exit(EXIT_FAILURE);
  }
}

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

  {
    int period[] = {PERIODIC_X, PERIODIC_Y, PERIODIC_Z};
    int reorder = 0;
    const int code = MPI_Cart_create(MPI_COMM_WORLD, 3, dims, period, reorder, &cube_comm);
    G_ASSERTF(code == MPI_SUCCESS, "Failed to create cube comm %d!", code);
    G_ASSERTF(cube_comm != MPI_COMM_NULL, "Cube comm is MPI_COMM_NULL, impossible!");
  }

  struct Context ctx;
  MPI_Comm_rank(cube_comm, &ctx.info.mpi_cube_rank);
  MPI_Cart_coords(cube_comm, ctx.info.mpi_cube_rank, 3, ctx.info.mpi_cube_coords);

  process_cla(argc, argv, &ctx);
  check_cfl(&ctx);

  {
    FLOAT* grid = init_grid_zeros(&ctx);
    FLOAT* nextGrid = init_grid_zeros(&ctx);

#ifndef TEST_CORRECTNESS
    const double before = get_time();
#endif

    get_zero_step(grid, ctx);
    FLOAT maxError = get_first_step(nextGrid, grid, ctx);
    // if (myrank == 0)
    //   printf("Step %ld, max error: " FLOAT_FMT "\n", (INT)1, maxError);
    // MPI_Barrier(cube_comm);

    for (INT t = 2; t <= ctx.K; ++t)
    {
      const FLOAT err = calc_next_step(&nextGrid, &grid, ctx, t);
      maxError = MAX(maxError, err);
      // if (myrank == 0)
      //   printf("Step %ld, max error: " FLOAT_FMT "\n", t, err);
      // MPI_Barrier(cube_comm);
    }

#ifndef TEST_CORRECTNESS
    const double after = get_time();
    const double myTimeTotal = after - before;
    double timeTotal = myTimeTotal;
    MPI_Reduce(&myTimeTotal, &timeTotal, 1, MPI_DOUBLE, MPI_MAX, 0, cube_comm);
    if (myrank == 0)
      PRINT_TIME("Total time: %g seconds\n", timeTotal);
#endif

    if (myrank == 0)
    {
      printf("Max error: " FLOAT_FMT "\n", maxError);
    }
    MPI_Barrier(cube_comm);

    for (int d = 0; d < FACE_COUNT; ++d)
    {
      if (send_slice[d] != MPI_DATATYPE_NULL)
        MPI_Type_free(&send_slice[d]);

      if (recv_slice[d] != MPI_DATATYPE_NULL)
        MPI_Type_free(&recv_slice[d]);
    }
    MPI_Comm_free(&cube_comm);

    free(nextGrid);
    free(grid);
  }
  free(ctx.sinX);

  {
    int code = MPI_Finalize();
    G_ASSERTF(code == MPI_SUCCESS, "MPI_Finalize failed with code %d!", code);
  }

  return 0;
}
