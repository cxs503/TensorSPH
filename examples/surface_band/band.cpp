// Eulerian weakly compressible SPH on fixed reference particles. SI units,
// z upwards, kinematic and pressure conditions applied at the mean waterline.
#include <algorithm>
#include <cmath>
#include <vector>
using V = float __attribute__((vector_size(16))); // (u,v,w,p'/(rho0*c))
using std::vector;
namespace {
struct Block {
  int nx, ny, nz, s, p;
  float d;
  vector<V> a, b, base;
  vector<float> source, damp;
  Block(int x, int y, int z, float dx, bool closed, const float *volume)
      : nx(x), ny(y), nz(z), s(nx + 2), p(s * (ny + 2)), d(dx), a(p * (nz + 2)),
        b(a.size()), base(a.size()), source(a.size()), damp(s) {
    for (int i = 1; i <= nx; i++) {
      float r = std::max(0.f, 1.f - (std::min(i - 1, nx - i) + .5f) * d / 8);
      damp[i] = closed ? 0 : 18 * r * r;
    }
    if (volume)
      for (int k = 1; k <= nz; k++)
        for (int j = 1; j <= ny; j++)
          for (int i = 1; i <= nx; i++) {
            int m = ((k - 1) * ny + j - 1) * nx + i - 1;
            source[k * p + j * s + i] = (volume[m + (i == nx ? 1 - nx : 1)] -
                                         volume[m + (i == 1 ? nx - 1 : -1)]) /
                                        (2 * d);
          }
  }
  void boundaries(bool bottom, const vector<float> *eta, float c) {
    if (bottom)
      for (int i = s; i < p - s; i++) {
        a[i] = a[p + i];
        a[i][2] *= -1;
      }
    if (eta)
      for (int j = 1; j <= ny; j++)
        for (int i = 1; i <= nx; i++) {
          int k = (nz + 1) * p + j * s + i;
          a[k] = a[k - p];
          a[k][2] = 2 * a[k - p][2] - a[k - 2 * p][2];
          a[k][3] = 2 * 9.81f / c * (*eta)[(j - 1) * nx + i - 1] - a[k - p][3];
        }
    for (int k = 0; k <= nz + 1; k++) {
      int z = k * p;
      for (int i = 1; i <= nx; i++) {
        a[z + i] = a[z + s + i];
        a[z + i][1] *= -1;
        a[z + (ny + 1) * s + i] = a[z + ny * s + i];
        a[z + (ny + 1) * s + i][1] *= -1;
      }
      for (int j = 0; j <= ny + 1; j++) {
        int m = z + s * j;
        a[m] = a[m + nx];
        a[m + nx + 1] = a[m + 1];
      }
    }
  }
  void stage(float dt, float c, float flow, float drive, float delta,
             bool second) {
    // Wendland C2: -W'(r)/r proportional to (1-r/(2h))^3.
    // h=0.85d => 6 axial, 12 diagonal neighbours. Invert the first
    // moment tensor (a scalar times I here) before taking a derivative.
    constexpr float h = .85f;
    auto wt = [](float x) {
      float t = 1 - x / (2 * h);
      return t * t * t;
    };
    const float w1 = wt(1), w2 = wt(std::sqrt(2.f)),
                fac = 1.f / (d * (2 * w1 + 8 * w2));
    const float A = w1 * fac, B = w2 * fac;
#pragma omp parallel for schedule(static)
    for (int row = 0; row < ny * nz; row++) {
      int start = (1 + row / ny) * p + (1 + row % ny) * s;
      for (int i = 1; i <= nx; i++) {
        int m = start + i;
        V q = a[m];
        V dx = A * (a[m + 1] - a[m - 1]), dy = A * (a[m + s] - a[m - s]),
          dz = A * (a[m + p] - a[m - p]);
        V lap = A * (a[m + 1] + a[m - 1] + a[m + s] + a[m - s] + a[m + p] +
                     a[m - p] - 6.f * q);
        auto diagonals = [&](int u, int v, V &du, V &dv) {
          V pp = a[m + u + v], mm = a[m - u - v], pm = a[m + u - v],
            mp = a[m - u + v];
          du += B * ((pp - mm) + (pm - mp));
          dv += B * ((pp - mm) - (pm - mp));
          lap += B * (pp + mm + pm + mp - 4.f * q);
        };
        diagonals(1, s, dx, dy);
        diagonals(1, p, dx, dz);
        diagonals(s, p, dy, dz);
        float div = dx[0] + dy[1] + dz[2];
        // Conservative momentum transport, artificial compressibility,
        // and a diffusion term from the same corrected SPH Laplacian.
        V acoustic = {dx[3], dy[3], dz[3], div - flow * source[m]};
        V flux = q[0] * dx + q[1] * dy + q[2] * dz + div * q;
        flux[3] = 0;
        V rhs = -c * acoustic - flux + 2.f * delta * c * lap - damp[i] * q;
        rhs[0] += drive + damp[i] * flow;
        V pred = q + dt * rhs;
        if (!second)
          base[m] = q;
        b[m] = second ? .5f * (base[m] + pred) : pred;
      }
    }
  }
};
// A coarse ghost is the volume average of 2x2x2 fine particles. The
// fine ghosts interpolate linearly in z and bilinearly along the join.
void exchange(Block &f, Block &c) {
  for (int j = 1; j <= c.ny; j++)
    for (int i = 1; i <= c.nx; i++) {
      int m = f.p + (2 * j - 1) * f.s + 2 * i - 1;
      V avg = {};
      for (int k : {m, m + f.p})
        avg += f.a[k] + f.a[k + 1] + f.a[k + f.s] + f.a[k + f.s + 1];
      c.a[(c.nz + 1) * c.p + j * c.s + i] = avg * .125f;
    }
  for (int j = 1; j <= f.ny; j++)
    for (int i = 1; i <= f.nx; i++) {
      int x = (i + 1) / 2, y = (j + 1) / 2;
      int xx = x + (i % 2 ? -1 : 1), yy = y + (j % 2 ? -1 : 1);
      if (xx == 0)
        xx = c.nx;
      if (xx > c.nx)
        xx = 1;
      int k = c.nz * c.p;
      auto row = [&](int r) {
        V q = (3.f * c.a[k + r * c.s + x] + c.a[k + r * c.s + xx]) * .25f;
        return q;
      };
      V other = row(std::clamp(yy, 1, c.ny));
      if (yy < 1 || yy > c.ny)
        other[1] *= -1;
      int m = j * f.s + i;
      f.a[m] = (f.a[m + f.p] + .5f * (3.f * row(y) + other)) / 3.f;
    }
}
} // namespace
extern "C" int advance(int nx, int ny, int nz, int lower, float d, float dt,
                       float U, float c, float delta, int steps, int ns,
                       const int *snap, const float *volume, const float *start,
                       float *record, int closed) {
  // Internal contiguous-array ABI for the CPU verification runner.
  // Negative status denotes invalid input (-2) or allocation failure (-1).
  if (!snap || !start || !volume || !record || nx < 2 || ny < 2 || nz < 2 ||
      lower < 0 || steps < 1 || ns < 1 || ns > steps ||
      !(d > 0 && dt > 0 && U >= 0) || !std::isfinite(d + dt + U) ||
      (lower && (nx % 2 || ny % 2 || nx < 4 || ny < 4)) ||
      (double(nx) + 2) * (double(ny) + 2) * (double(nz) + double(lower) + 4) >
          100000000 ||
      double(nx) * ny * ns > 2000000000 ||
      !(delta > 0 && delta <= .08f && c > 0 && dt * c / d <= .35f &&
        U <= .2f * c))
    return -2;
  for (int k = 0; k < ns; k++)
    if (snap[k] <= 0 || snap[k] > steps || (k && snap[k] <= snap[k - 1]))
      return -2;
  for (int j = 0; j < nx * ny; j++)
    if (!std::isfinite(start[j]))
      return -2;
  for (int j = 0; j < nx * ny * nz; j++)
    if (!(volume[j] >= 0 && volume[j] <= 1))
      return -2;
  try {
    Block f(nx, ny, nz, d, closed, volume),
        b(nx / 2, ny / 2, lower, 2 * d, closed, nullptr);
    int count = nx * ny, frame = 0;
    vector<float> eta(start, start + count), next(count), base(count);
    for (Block *a : {&f, &b})
      for (int z = 1; z <= a->nz; z++)
        for (int j = 1; j <= a->ny; j++)
          for (int i = 1; i <= a->nx; i++) {
            int m = (j - 1) * a->nx + i - 1, l = 2 * (j - 1) * nx + 2 * (i - 1);
            float height = a == &f ? start[m]
                                   : (start[l] + start[l + 1] + start[l + nx] +
                                      start[l + nx + 1]) *
                                         .25f;
            a->a[z * a->p + j * a->s + i][3] = 9.81f * height / c;
          }
    auto speed = [&](int t) {
      float x = std::min(1.f, t * dt / 4);
      return -U * x * x * (3 - 2 * x);
    };
    for (int t = 0; t < steps; t++) {
      float drive = (speed(t + 1) - speed(t)) / dt;
      for (int r = 0; r < 2; r++) {
        float flow = speed(t + r);
        if (lower) {
          exchange(f, b);
          b.boundaries(true, nullptr, c);
          b.stage(dt, c, flow, drive, delta, r);
        }
        f.boundaries(!lower, &eta, c);
        f.stage(dt, c, flow, drive, delta, r);
        for (int j = 0; j < ny; j++)
          for (int i = 0; i < nx; i++) {
            int m = j * nx + i, k = f.nz * f.p + (j + 1) * f.s + i + 1;
            float w = 1.5f * f.a[k][2] - .5f * f.a[k - f.p][2];
            float pred =
                eta[m] +
                dt * (w - flow * (eta[j * nx + (i + 1) % nx] - eta[m]) / d -
                      f.damp[i + 1] * eta[m]);
            if (!r)
              base[m] = eta[m];
            next[m] = r ? .5f * (base[m] + pred) : pred;
          }
        f.a.swap(f.b);
        if (lower)
          b.a.swap(b.b);
        eta.swap(next);
      }
      if (frame < ns && snap[frame] == t + 1)
        std::copy(eta.begin(), eta.end(), record + count * frame++);
      if (t % 32 == 0 || t + 1 == steps)
        for (float h : eta)
          if (!std::isfinite(h) || std::abs(h) > 6)
            return t + 1;
    }
    for (auto block : {&f, &b})
      for (const V &v : block->a)
        for (int component = 0; component < 4; component++)
          if (!std::isfinite(v[component]))
            return steps;
    return 0;
  } catch (...) {
    return -1;
  }
}
