#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <errno.h>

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

#define FLOAT_FMT "%g"
#define FLOAT_V(x) ((FLOAT)(x))
#define INT long
#define STRTOI strtol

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

FLOAT get_boundary_value_x(FLOAT y, FLOAT z, FLOAT t, const struct L* l)
{
  return analytical_solution(FLOAT_V(0), y, z, t, l);
}

FLOAT get_boundary_value_y(FLOAT x, FLOAT z, FLOAT t, const struct L* l)
{
  (void)x;
  (void)z;
  (void)t;
  (void)l;
  // uniform boundary condition along y
  return FLOAT_V(0);
}

FLOAT get_boundary_value_z(FLOAT x, FLOAT y, FLOAT t, const struct L* l)
{
  (void)x;
  (void)y;
  (void)t;
  (void)l;
  return analytical_solution(x, y, FLOAT_V(0), t, l);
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

FLOAT* init_grid(INT Nx, INT Ny, INT Nz, const struct L* l)
{
  // init is allocation + first step
  FLOAT* grid = (FLOAT*)malloc((Nx + 1) * (Ny + 1) * (Nz + 1) * sizeof(FLOAT));
  if (grid == NULL)
  {
    fprintf(stderr, "Memory allocation failed for grid\n");
    exit(EXIT_FAILURE);
  }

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
        grid[i * (Ny + 1) * (Nz + 1) + j * (Nz + 1) + k] =
          analytical_solution(xi, yj, zk, FLOAT_V(0), l);
    }
  }

  return grid;
}

FLOAT* get_first_step(const FLOAT* grid, INT Nx, INT Ny, INT Nz, const struct L* l, FLOAT t, INT K)
{
  FLOAT* next_grid = (FLOAT*)malloc((Nx + 1) * (Ny + 1) * (Nz + 1) * sizeof(FLOAT));
  if (next_grid == NULL)
  {
    fprintf(stderr, "Memory allocation failed for next_grid\n");
    exit(EXIT_FAILURE);
  }

  const FLOAT hx = l->x / FLOAT_V(Nx);
  const FLOAT hy = l->y / FLOAT_V(Ny);
  const FLOAT hz = l->z / FLOAT_V(Nz);

  const FLOAT hx2 = hx * hx;
  const FLOAT hy2 = hy * hy;
  const FLOAT hz2 = hz * hz;

  const FLOAT tau = t / FLOAT_V(K);
  const FLOAT halfTau2 = FLOAT_V(0.5) * tau * tau;

  FLOAT xi = FLOAT_V(0);
  for (INT i = 0; i <= Nx; ++i, xi += hx)
  {
    FLOAT yj = FLOAT_V(0);
    for (INT j = 0; j <= Ny; ++j, yj += hy)
    {
      FLOAT zk = FLOAT_V(0);
      for (INT k = 0; k <= Nz; ++k, zk += hz)
      {
        if (i == 0 || i == Nx || j == 0 || j == Ny || k == 0 || k == Nz)
        {
          next_grid[i * (Ny + 1) * (Nz + 1) + j * (Nz + 1) + k] =
            analytical_solution(xi, yj, zk, tau, l);
          continue;
        }

        const FLOAT phi_prev_i_jk = grid[(i - 1) * (Ny + 1) * (Nz + 1) + j * (Nz + 1) + k];
        const FLOAT phi_next_i_jk = grid[(i + 1) * (Ny + 1) * (Nz + 1) + j * (Nz + 1) + k];
        const FLOAT phi_i_prev_jk = grid[i * (Ny + 1) * (Nz + 1) + (j - 1) * (Nz + 1) + k];
        const FLOAT phi_i_next_jk = grid[i * (Ny + 1) * (Nz + 1) + (j + 1) * (Nz + 1) + k];
        const FLOAT phi_i_j_prev_k = grid[i * (Ny + 1) * (Nz + 1) + j * (Nz + 1) + (k - 1)];
        const FLOAT phi_i_j_next_k = grid[i * (Ny + 1) * (Nz + 1) + j * (Nz + 1) + (k + 1)];
        const FLOAT phi_ijk = grid[i * (Ny + 1) * (Nz + 1) + j * (Nz + 1) + k];

        const FLOAT laplacian = (phi_prev_i_jk - FLOAT_V(2.0) * phi_ijk + phi_next_i_jk) / hx2 +
          (phi_i_prev_jk - FLOAT_V(2.0) * phi_ijk + phi_i_next_jk) / hy2 +
          (phi_i_j_prev_k - FLOAT_V(2.0) * phi_ijk + phi_i_j_next_k) / hz2;

        const size_t index = i * (Ny + 1) * (Nz + 1) + j * (Nz + 1) + k;
        next_grid[index] = grid[index] + halfTau2 * laplacian;
      }
    }
  }

  return next_grid;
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

  for (INT i = 1; i < Nx; ++i)
  {
    for (INT j = 1; j < Ny; ++j)
    {
      for (INT k = 1; k < Nz; ++k)
      {
        const size_t index = i * (Ny + 1) * (Nz + 1) + j * (Nz + 1) + k;

        const FLOAT phi_prev_i_jk = curGrid[(i - 1) * (Ny + 1) * (Nz + 1) + j * (Nz + 1) + k];
        const FLOAT phi_next_i_jk = curGrid[(i + 1) * (Ny + 1) * (Nz + 1) + j * (Nz + 1) + k];
        const FLOAT phi_i_prev_jk = curGrid[i * (Ny + 1) * (Nz + 1) + (j - 1) * (Nz + 1) + k];
        const FLOAT phi_i_next_jk = curGrid[i * (Ny + 1) * (Nz + 1) + (j + 1) * (Nz + 1) + k];
        const FLOAT phi_i_j_prev_k = curGrid[i * (Ny + 1) * (Nz + 1) + j * (Nz + 1) + (k - 1)];
        const FLOAT phi_i_j_next_k = curGrid[i * (Ny + 1) * (Nz + 1) + j * (Nz + 1) + (k + 1)];
        const FLOAT phi_ijk_prev = prevGrid[index];

        const FLOAT laplacian =
          (phi_prev_i_jk - FLOAT_V(2.0) * curGrid[index] + phi_next_i_jk) / hx2 +
          (phi_i_prev_jk - FLOAT_V(2.0) * curGrid[index] + phi_i_next_jk) / hy2 +
          (phi_i_j_prev_k - FLOAT_V(2.0) * curGrid[index] + phi_i_j_next_k) / hz2;
        nextGrid[index] = tau2 * laplacian + FLOAT_V(2.0) * curGrid[index] - phi_ijk_prev;

        const FLOAT analytical = analytical_solution(i * hx, j * hy, k * hz, tCur, l);
        const FLOAT error = ABS(nextGrid[index] - analytical);
        if (error > maxError)
          maxError = error;
      }
    }
  }

  *prev_grid = curGrid;
  *cur_grid = nextGrid;

  return maxError;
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

  printf("CFL^2 = %.12e\n", cfl2);

  if (cfl2 > 1.0)
  {
    fprintf(stderr, "Warning: stability condition violated!\n");
  }

  {
    FLOAT* grid = init_grid(N, N, N, &l);
    FLOAT* nextGrid = get_first_step(grid, N, N, N, &l, T, K);

    const FLOAT tau = T / FLOAT_V(K);
    for (INT t = 2; t <= K; ++t)
    {
      const FLOAT err = calc_next_step(&nextGrid, &grid, N, N, N, &l, tau, t);
      printf("Step %ld, max error: " FLOAT_FMT "\n", t, err);
    }

    free(nextGrid);
    free(grid);
  }

  return 0;
}
