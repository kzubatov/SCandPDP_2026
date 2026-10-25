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

#define NEXT(AXIS, i, N) (PERIODIC_##AXIS ? (((i) + 1) % (N)) : ((i) + 1))
#define AXIS_CYCLE(AXIS, start, idx, N) for (idx = (start); idx < ((N) + (PERIODIC_##AXIS)); ++idx)
#define PERIODIC_BOUNDARY(AXIS, idx, N) ((PERIODIC_##AXIS) ? ((idx) == 0 ? (N) : (idx)) : (idx))

#define AT(i, j, k, Nx, Ny, Nz) ((i) * ((Ny) + 1) * ((Nz) + 1) + (j) * ((Nz) + 1) + (k))

struct L
{
  FLOAT x, y, z;
};

FLOAT calc_at(const struct L* l)
{
  const FLOAT x = l->x * l->x;
  const FLOAT y = l->y * l->y;
  const FLOAT z = l->z * l->z;
  return FLOAT_V(M_PI) * SQRT(FLOAT_V(4.0) / x + FLOAT_V(1.0) / y + FLOAT_V(4.0) / z);
}

FLOAT analytical_solution(FLOAT x, FLOAT y, FLOAT z, FLOAT t, const struct L* l)
{
  const FLOAT at = calc_at(l);
  const FLOAT sinX = SIN(FLOAT_V(2.0 * M_PI) / l->x * x);
  const FLOAT sinY = SIN(FLOAT_V(M_PI) * (y / l->y + FLOAT_V(1.f)));
  const FLOAT sinZ = SIN(FLOAT_V(2.0 * M_PI) * (z / l->z + FLOAT_V(1.f)));
  const FLOAT cosAt = COS(at * t + FLOAT_V(M_PI));
  return sinX * sinY * sinZ * cosAt;
}

void process_cla(int argc, char* argv[], INT* N, struct L* L, FLOAT* T, INT* K)
{
  if (argc != 7)
  {
    fprintf(stderr, "Usage: %s <N> <Lx> <Ly> <Lz> <T> <K>\n", argv[0]);
    exit(EXIT_FAILURE);
  }

  errno = 0;
  *N = STRTOI(argv[1], NULL, 10);
  if (errno != 0 || *N <= 0L)
  {
    fprintf(stderr, "Invalid value for N: %s\n", argv[1]);
    exit(EXIT_FAILURE);
  }

  FLOAT* l_value = (FLOAT*)L;
  for (int i = 0; i < 3; i++)
  {
    l_value[i] = STRTOF(argv[i + 2], NULL);
    if (errno != 0 || l_value[i] <= FLOAT_V(0))
    {
      fprintf(stderr, "Invalid value for L[%d]: %s\n", i, argv[i + 2]);
      exit(EXIT_FAILURE);
    }
  }

  *T = STRTOF(argv[5], NULL);
  if (errno != 0 || *T <= FLOAT_V(0))
  {
    fprintf(stderr, "Invalid value for T: %s\n", argv[5]);
    exit(EXIT_FAILURE);
  }

  *K = STRTOI(argv[6], NULL, 10);
  if (errno != 0 || *K <= 0L)
  {
    fprintf(stderr, "Invalid value for K: %s\n", argv[6]);
    exit(EXIT_FAILURE);
  }
}

FLOAT* init_grid(INT Nx, INT Ny, INT Nz)
{
  FLOAT* grid = (FLOAT*)malloc((Nx + 1) * (Ny + 1) * (Nz + 1) * sizeof(FLOAT));
  if (grid == NULL)
  {
    fprintf(stderr, "Memory allocation failed for grid\n");
    exit(EXIT_FAILURE);
  }
  return grid;
}

FLOAT* init_grid_zeros(INT Nx, INT Ny, INT Nz)
{
  FLOAT* grid = (FLOAT*)calloc((Nx + 1) * (Ny + 1) * (Nz + 1), sizeof(FLOAT));
  if (grid == NULL)
  {
    fprintf(stderr, "Memory allocation failed for grid\n");
    exit(EXIT_FAILURE);
  }
  return grid;
}

void get_zero_step(FLOAT* grid, INT Nx, INT Ny, INT Nz, const struct L* l)
{
  const FLOAT hx = l->x / FLOAT_V(Nx);
  const FLOAT hy = l->y / FLOAT_V(Ny);
  const FLOAT hz = l->z / FLOAT_V(Nz);

  FLOAT xi = FLOAT_V(0);
  for (INT i = 0; i <= Nx; ++i, xi += hx)
  {
    FLOAT yj = FLOAT_V(0);
    for (INT j = 0; j <= Ny; ++j, yj += hy)
    {
      FLOAT zk = FLOAT_V(0);
      for (INT k = 0; k <= Nz; ++k, zk += hz)
        grid[AT(i, j, k, Nx, Ny, Nz)] = analytical_solution(xi, yj, zk, FLOAT_V(0), l);
    }
  }
}

void get_first_step(
  FLOAT* next_grid, const FLOAT* grid, INT Nx, INT Ny, INT Nz, const struct L* l, FLOAT t, INT K)
{
  const FLOAT hx = l->x / FLOAT_V(Nx);
  const FLOAT hy = l->y / FLOAT_V(Ny);
  const FLOAT hz = l->z / FLOAT_V(Nz);

  const FLOAT hx2 = hx * hx;
  const FLOAT hy2 = hy * hy;
  const FLOAT hz2 = hz * hz;

  const FLOAT tau = t / FLOAT_V(K);
  const FLOAT halfTau2 = FLOAT_V(0.5) * tau * tau;

  INT i, j, k;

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
      }
#if PERIODIC_Z
      next_grid[AT(i, j, 0, Nx, Ny, Nz)] = next_grid[AT(i, j, Nz, Nx, Ny, Nz)];
#endif
    }

#if PERIODIC_Y
    for (k = 0; k <= Nz; ++k)
      next_grid[AT(i, 0, k, Nx, Ny, Nz)] =
        next_grid[AT(i, Ny, PERIODIC_BOUNDARY(Z, k, Nz), Nx, Ny, Nz)];
#endif
  }

#if PERIODIC_X
  for (j = 0; j <= Ny; ++j)
    for (k = 0; k <= Nz; ++k)
      next_grid[AT(0, j, k, Nx, Ny, Nz)] =
        next_grid[AT(Nx, PERIODIC_BOUNDARY(Y, j, Ny), PERIODIC_BOUNDARY(Z, k, Nz), Nx, Ny, Nz)];
#endif
}

// assign cur_grid to prev_grid, save next value at cur_grid
FLOAT calc_next_step(
  FLOAT** cur_grid, FLOAT** prev_grid, INT Nx, INT Ny, INT Nz, const struct L* l, FLOAT tau, INT t)
{
  const FLOAT hx = l->x / FLOAT_V(Nx);
  const FLOAT hy = l->y / FLOAT_V(Ny);
  const FLOAT hz = l->z / FLOAT_V(Nz);

  const FLOAT hx2 = hx * hx;
  const FLOAT hy2 = hy * hy;
  const FLOAT hz2 = hz * hz;

  const FLOAT tau2 = tau * tau;

  FLOAT* prevGrid = *prev_grid;
  FLOAT* curGrid = *cur_grid;
  FLOAT* nextGrid = prevGrid;
  const FLOAT tCur = tau * FLOAT_V(t);
  FLOAT maxError = FLOAT_V(0.0);

  INT i, j, k;

  PRAGMA_OMP(omp parallel for private(i, j, k) shared(curGrid, prevGrid) reduction(max : maxError) collapse(2))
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
        const FLOAT phi_ijk = curGrid[AT(i, j, k, Nx, Ny, Nz)];
        const FLOAT phi_ijk_prev = prevGrid[AT(i, j, k, Nx, Ny, Nz)];

        const FLOAT laplacian = (phi_prev_i_jk - FLOAT_V(2.0) * phi_ijk + phi_next_i_jk) / hx2 +
          (phi_i_prev_jk - FLOAT_V(2.0) * phi_ijk + phi_i_next_jk) / hy2 +
          (phi_i_j_prev_k - FLOAT_V(2.0) * phi_ijk + phi_i_j_next_k) / hz2;
        nextGrid[AT(i, j, k, Nx, Ny, Nz)] =
          tau2 * laplacian + FLOAT_V(2.0) * phi_ijk - phi_ijk_prev;

        const FLOAT analytical = analytical_solution(i * hx, j * hy, k * hz, tCur, l);
        const FLOAT error = ABS(nextGrid[AT(i, j, k, Nx, Ny, Nz)] - analytical);
        if (error > maxError)
          maxError = error;
      }
#if PERIODIC_Z
      nextGrid[AT(i, j, 0, Nx, Ny, Nz)] = nextGrid[AT(i, j, Nz, Nx, Ny, Nz)];
#endif
    }

#if PERIODIC_Y
    for (k = 0; k <= Nz; ++k)
      nextGrid[AT(i, 0, k, Nx, Ny, Nz)] =
        nextGrid[AT(i, Ny, PERIODIC_BOUNDARY(Z, k, Nz), Nx, Ny, Nz)];
#endif
  }

#if PERIODIC_X
  PRAGMA_OMP(omp parallel for private(j, k) shared(nextGrid) collapse(2))
  for (j = 0; j <= Ny; ++j)
    for (k = 0; k <= Nz; ++k)
      nextGrid[AT(0, j, k, Nx, Ny, Nz)] =
        nextGrid[AT(Nx, PERIODIC_BOUNDARY(Y, j, Ny), PERIODIC_BOUNDARY(Z, k, Nz), Nx, Ny, Nz)];
#endif

  *prev_grid = curGrid;
  *cur_grid = nextGrid;

  return maxError;
}

double get_time()
{
#ifdef _OPENMP
  return omp_get_wtime();
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
#endif
}

int main(int argc, char* argv[])
{
  FLOAT T;
  INT N, K;
  struct L l;
  process_cla(argc, argv, &N, &l, &T, &K);

  const FLOAT hx = l.x / (FLOAT)N;
  const FLOAT hy = l.y / (FLOAT)N;
  const FLOAT hz = l.z / (FLOAT)N;
  const FLOAT tau = T / (FLOAT)K;

  const FLOAT cfl2 = tau * tau * (1.0 / (hx * hx) + 1.0 / (hy * hy) + 1.0 / (hz * hz));

  if (cfl2 > FLOAT_V(1.0))
  {
    fprintf(stderr, "Error: stability condition violated! CFL = sqrt(%g)\n", cfl2);
    exit(EXIT_FAILURE);
  }

  {
    FLOAT* grid = init_grid(N, N, N);
    FLOAT* nextGrid = init_grid_zeros(N, N, N);

    const double before = get_time();

    get_zero_step(grid, N, N, N, &l);
    get_first_step(nextGrid, grid, N, N, N, &l, T, K);

    for (INT t = 2; t <= K; ++t)
    {
      const FLOAT err = calc_next_step(&nextGrid, &grid, N, N, N, &l, tau, t);
      printf("Step %ld, max error: " FLOAT_FMT "\n", t, err);
    }

    const double after = get_time();
    printf("Total time: %g seconds\n", after - before);

    free(nextGrid);
    free(grid);
  }

  return 0;
}
