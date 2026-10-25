#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <errno.h>

#ifdef _OPENMP
#include <omp.h>
#else
#include <time.h>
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
#define NEXT(AXIS, i, N) (PERIODIC_##AXIS ? (((i) == (N) ? 1 : ((i) + 1))) : ((i) + 1))
#define AXIS_CYCLE(AXIS, start, idx, N) for (idx = (start); idx < ((N) + (PERIODIC_##AXIS)); ++idx)
#define PERIODIC_BOUNDARY(AXIS, idx, N) ((PERIODIC_##AXIS) ? ((idx) == 0 ? (N) : (idx)) : (idx))

#define AT(i, j, k, Nx, Ny, Nz) ((i) * ((Ny) + 1) * ((Nz) + 1) + (j) * ((Nz) + 1) + (k))

struct L
{
  FLOAT x, y, z;
};

struct Context
{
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
  return ctx->sinX[x] * ctx->sinY[y] * ctx->sinZ[z] * cosAt;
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

  FLOAT* sn = malloc(3 * (ctx->N + 1) * sizeof(FLOAT));
  if (sn == NULL)
  {
    fprintf(stderr, "Memory allocation failed for sin arrays\n");
    exit(EXIT_FAILURE);
  }
  for (INT i = 0; i <= ctx->N; ++i)
  {
    sn[i] = SIN(FLOAT_V(2.0 * M_PI) / ctx->l.x * (i * ctx->hx));
    sn[(ctx->N + 1) + i] = SIN(FLOAT_V(M_PI) * ((i * ctx->hy) / ctx->l.y + FLOAT_V(1.f)));
    sn[2 * (ctx->N + 1) + i] = SIN(FLOAT_V(2.0 * M_PI) * ((i * ctx->hz) / ctx->l.z + FLOAT_V(1.f)));
  }
  ctx->sinX = sn;
  ctx->sinY = sn + (ctx->N + 1);
  ctx->sinZ = sn + 2 * (ctx->N + 1);
}

static FLOAT* init_grid_zeros(INT Nx, INT Ny, INT Nz)
{
  FLOAT* grid = (FLOAT*)calloc((Nx + 1) * (Ny + 1) * (Nz + 1), sizeof(FLOAT));
  if (grid == NULL)
  {
    fprintf(stderr, "Memory allocation failed for grid\n");
    exit(EXIT_FAILURE);
  }
  return grid;
}

static void get_zero_step(FLOAT* grid, INT Nx, INT Ny, INT Nz, struct Context ctx)
{
  INT i, j, k;
  PRAGMA_OMP(omp parallel for collapse(2) default(shared) private(i, j, k) firstprivate(ctx))
  for (i = 1 - PERIODIC_X; i < Nx + PERIODIC_X; ++i)
    for (j = 1 - PERIODIC_Y; j < Ny + PERIODIC_Y; ++j)
      for (k = 1 - PERIODIC_Z; k < Nz + PERIODIC_Z; ++k)
        grid[AT(i, j, k, Nx, Ny, Nz)] = analytical_solution(i, j, k, FLOAT_V(0), &ctx);
}

static FLOAT get_first_step(
  FLOAT* next_grid, const FLOAT* grid, INT Nx, INT Ny, INT Nz, struct Context ctx)
{
  const FLOAT hx = ctx.hx;
  const FLOAT hy = ctx.hy;
  const FLOAT hz = ctx.hz;

  const FLOAT hx2 = hx * hx;
  const FLOAT hy2 = hy * hy;
  const FLOAT hz2 = hz * hz;

  const FLOAT tau = ctx.T / FLOAT_V(ctx.K);
  const FLOAT halfTau2 = FLOAT_V(0.5) * tau * tau;

  INT i, j, k;
  FLOAT maxError = FLOAT_V(0.0);

  PRAGMA_OMP(omp parallel for collapse(2) default(shared) private(i, j, k) firstprivate(ctx) reduction(max : maxError))
  AXIS_CYCLE(X, 1, i, Nx)
  {
    AXIS_CYCLE(Y, 1, j, Ny)
    {
      AXIS_CYCLE(Z, 1, k, Nz)
      {
        const FLOAT phi_prev_i_jk = grid[AT(i - 1, j, k, Nx, Ny, Nz)];
        const FLOAT phi_next_i_jk = grid[AT(NEXT(X, i, Nx), j, k, Nx, Ny, Nz)];
        const FLOAT phi_i_prev_jk = grid[AT(i, j - 1, k, Nx, Ny, Nz)];
        const FLOAT phi_i_next_jk = grid[AT(i, NEXT(Y, j, Ny), k, Nx, Ny, Nz)];
        const FLOAT phi_i_j_prev_k = grid[AT(i, j, k - 1, Nx, Ny, Nz)];
        const FLOAT phi_i_j_next_k = grid[AT(i, j, NEXT(Z, k, Nz), Nx, Ny, Nz)];
        const FLOAT phi_ijk = grid[AT(i, j, k, Nx, Ny, Nz)];

        const FLOAT laplacian = (phi_prev_i_jk - FLOAT_V(2.0) * phi_ijk + phi_next_i_jk) / hx2 +
          (phi_i_prev_jk - FLOAT_V(2.0) * phi_ijk + phi_i_next_jk) / hy2 +
          (phi_i_j_prev_k - FLOAT_V(2.0) * phi_ijk + phi_i_j_next_k) / hz2;

        next_grid[AT(i, j, k, Nx, Ny, Nz)] = phi_ijk + halfTau2 * laplacian;

        const FLOAT analytical = analytical_solution(i, j, k, tau, &ctx);
        const FLOAT error = ABS(next_grid[AT(i, j, k, Nx, Ny, Nz)] - analytical);
        maxError = MAX(maxError, error);
      }
#if PERIODIC_Z
      next_grid[AT(i, j, 0, Nx, Ny, Nz)] = next_grid[AT(i, j, Nz, Nx, Ny, Nz)];
#endif
    }
  }

#if PERIODIC_Y
  PRAGMA_OMP(omp parallel for default(shared) private(i, k))
  AXIS_CYCLE(X, 1, i, Nx)
  for (k = 0; k <= Nz; ++k)
    next_grid[AT(i, 0, k, Nx, Ny, Nz)] =
      next_grid[AT(i, Ny, PERIODIC_BOUNDARY(Z, k, Nz), Nx, Ny, Nz)];
#endif

#if PERIODIC_X
  PRAGMA_OMP(omp parallel for default(shared) private(j, k))
  for (j = 0; j <= Ny; ++j)
    for (k = 0; k <= Nz; ++k)
      next_grid[AT(0, j, k, Nx, Ny, Nz)] =
        next_grid[AT(Nx, PERIODIC_BOUNDARY(Y, j, Ny), PERIODIC_BOUNDARY(Z, k, Nz), Nx, Ny, Nz)];
#endif

  return maxError;
}

// assign cur_grid to prev_grid, save next value at cur_grid
static FLOAT calc_next_step(
  FLOAT** cur_grid, FLOAT** prev_grid, INT Nx, INT Ny, INT Nz, struct Context ctx, INT t)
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

  INT i, j, k;

  PRAGMA_OMP(omp parallel for default(shared) private(i, j, k) firstprivate(ctx) reduction(max : maxError) collapse(2))
  AXIS_CYCLE(X, 1, i, Nx)
  {
    AXIS_CYCLE(Y, 1, j, Ny)
    {
      AXIS_CYCLE(Z, 1, k, Nz)
      {
        const FLOAT phi_prev_i_jk = curGrid[AT(i - 1, j, k, Nx, Ny, Nz)];
        const FLOAT phi_next_i_jk = curGrid[AT(NEXT(X, i, Nx), j, k, Nx, Ny, Nz)];
        const FLOAT phi_i_prev_jk = curGrid[AT(i, j - 1, k, Nx, Ny, Nz)];
        const FLOAT phi_i_next_jk = curGrid[AT(i, NEXT(Y, j, Ny), k, Nx, Ny, Nz)];
        const FLOAT phi_i_j_prev_k = curGrid[AT(i, j, k - 1, Nx, Ny, Nz)];
        const FLOAT phi_i_j_next_k = curGrid[AT(i, j, NEXT(Z, k, Nz), Nx, Ny, Nz)];
        const FLOAT phi_ijkTwice = FLOAT_V(2) * curGrid[AT(i, j, k, Nx, Ny, Nz)];
        const FLOAT phi_ijk_prev = prevGrid[AT(i, j, k, Nx, Ny, Nz)];

        const FLOAT laplacian = (phi_prev_i_jk - phi_ijkTwice + phi_next_i_jk) * hx2Inv +
          (phi_i_prev_jk - phi_ijkTwice + phi_i_next_jk) * hy2Inv +
          (phi_i_j_prev_k - phi_ijkTwice + phi_i_j_next_k) * hz2Inv;
        nextGrid[AT(i, j, k, Nx, Ny, Nz)] = tau2 * laplacian + phi_ijkTwice - phi_ijk_prev;

        const FLOAT analytical = analytical_solution(i, j, k, tCur, &ctx);
        const FLOAT error = ABS(nextGrid[AT(i, j, k, Nx, Ny, Nz)] - analytical);
        maxError = MAX(maxError, error);
      }
#if PERIODIC_Z
      nextGrid[AT(i, j, 0, Nx, Ny, Nz)] = nextGrid[AT(i, j, Nz, Nx, Ny, Nz)];
#endif
    }
  }

#if PERIODIC_Y
  PRAGMA_OMP(omp parallel for default(shared) private(i, k))
  AXIS_CYCLE(X, 1, i, Nx)
  for (k = 0; k <= Nz; ++k)
    nextGrid[AT(i, 0, k, Nx, Ny, Nz)] =
      nextGrid[AT(i, Ny, PERIODIC_BOUNDARY(Z, k, Nz), Nx, Ny, Nz)];
#endif

#if PERIODIC_X
  PRAGMA_OMP(omp parallel for default(shared) private(j, k))
  for (j = 0; j <= Ny; ++j)
    for (k = 0; k <= Nz; ++k)
      nextGrid[AT(0, j, k, Nx, Ny, Nz)] =
        nextGrid[AT(Nx, PERIODIC_BOUNDARY(Y, j, Ny), PERIODIC_BOUNDARY(Z, k, Nz), Nx, Ny, Nz)];
#endif

  *prev_grid = curGrid;
  *cur_grid = nextGrid;

  return maxError;
}

static double get_time()
{
#ifdef _OPENMP
  return omp_get_wtime();
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
#endif
}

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

int main(int argc, char* argv[])
{
  struct Context ctx;
  process_cla(argc, argv, &ctx);
  check_cfl(&ctx);

#ifdef _OPENMP
  printf("Running with OpenMP using %d threads\n", omp_get_max_threads());
#endif

  {
    FLOAT* grid = init_grid_zeros(ctx.N, ctx.N, ctx.N);
    FLOAT* nextGrid = init_grid_zeros(ctx.N, ctx.N, ctx.N);

    const double before = get_time();

    get_zero_step(grid, ctx.N, ctx.N, ctx.N, ctx);
    FLOAT maxError = get_first_step(nextGrid, grid, ctx.N, ctx.N, ctx.N, ctx);
    // printf("Step %ld, max error: " FLOAT_FMT "\n", (INT)1, maxError);

    for (INT t = 2; t <= ctx.K; ++t)
    {
      const FLOAT err = calc_next_step(&nextGrid, &grid, ctx.N, ctx.N, ctx.N, ctx, t);
      maxError = MAX(maxError, err);
      // printf("Step %ld, max error: " FLOAT_FMT "\n", t, err);
    }

    const double after = get_time();
    printf("Total time: %g seconds\n", after - before);
    printf("Max error: " FLOAT_FMT "\n", maxError);

    free(nextGrid);
    free(grid);
  }
  free(ctx.sinX);

  return 0;
}
