// Exact sampling of long-range first-passage percolation on a segment with
// weights W = d^4 E, d the edge length and E standard exponential.
//
// An edge costing more than the unit chain between its endpoints is never on a
// geodesic, and an edge costing more than mu*d (mu <= 1) contributes nothing to
// the savings sum. So only edges with W <= max(chain, d) are needed. There are
// of order n of them and they are sampled directly.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <random>
#include <utility>
#include <vector>

struct Rng {
  std::mt19937_64 g;
  explicit Rng(uint64_t s) : g(s) {}
  double u() { return (double)(g() >> 11) * 0x1.0p-53; }  // in [0,1)
  double e() { return -std::log1p(-u()); }
};

struct Edge { int a, b; double w; };

struct World {
  int N;                      // vertices 0..N
  std::vector<double> S;      // S[i] = cost of the unit chain from 0 to i
  std::vector<Edge> longer;   // the usable edges of length >= 2
  World(int N_, Rng& r) : N(N_), S(N_ + 1, 0.0) {
    for (int i = 0; i < N; ++i) S[i + 1] = S[i] + r.e();
    // G[k] = largest chain cost over windows of length min(2^k, N)
    std::vector<double> G;
    for (int k = 0;; ++k) {
      int L = (int)std::min<long long>(1LL << k, N);
      double m = 0;
      for (int x = 0; x + L <= N; ++x) m = std::max(m, S[x + L] - S[x]);
      G.push_back(m);
      if (L == N) break;
    }
    int k = 0;
    for (int d = 2; d <= N; ++d) {
      while ((1LL << k) < d) ++k;
      double d4 = (double)d * d * d * d;
      double bound = std::max(G[k], (double)d);
      double p = -std::expm1(-bound / d4);
      double lq = std::log1p(-p);
      double pos = 0;
      for (;;) {
        pos += std::floor(std::log1p(-r.u()) / lq);
        if (pos > N - d) break;
        int x = (int)pos;
        double w = d4 * (-std::log1p(-r.u() * p));
        if (w <= std::max(S[x + d] - S[x], (double)d)) longer.push_back({x, x + d, w});
        pos += 1;
      }
    }
  }
};

// Shortest path from s to t using only vertices of [s, t].
struct Solver {
  std::vector<int> head, nxt, to, from_edge;
  std::vector<double> wt, dist;
  int lo = 0;
  double solve(const World& W, int s, int t, int skip = -1, const Edge* extra = nullptr,
               std::vector<int>* used = nullptr) {
    lo = s;
    int n = t - s;
    head.assign(n + 1, -1); nxt.clear(); to.clear(); wt.clear();
    auto add = [&](int a, int b, double w) {
      to.push_back(b); wt.push_back(w); nxt.push_back(head[a]); head[a] = (int)to.size() - 1;
      to.push_back(a); wt.push_back(w); nxt.push_back(head[b]); head[b] = (int)to.size() - 1;
    };
    for (int i = 0; i < n; ++i) add(i, i + 1, W.S[s + i + 1] - W.S[s + i]);
    for (int j = 0; j < (int)W.longer.size(); ++j) {
      const Edge& e = W.longer[j];
      if (j != skip && e.a >= s && e.b <= t) add(e.a - s, e.b - s, e.w);
    }
    if (extra) add(extra->a - s, extra->b - s, extra->w);
    dist.assign(n + 1, 1e300);
    from_edge.assign(n + 1, -1);
    typedef std::pair<double, int> P;
    std::priority_queue<P, std::vector<P>, std::greater<P>> q;
    dist[0] = 0; q.push({0, 0});
    while (!q.empty()) {
      P c = q.top(); q.pop();
      int v = c.second;
      if (c.first > dist[v]) continue;
      if (v == n) break;
      for (int h = head[v]; h >= 0; h = nxt[h]) {
        double nd = c.first + wt[h];
        if (nd < dist[to[h]]) { dist[to[h]] = nd; from_edge[to[h]] = h; q.push({nd, to[h]}); }
      }
    }
    if (used) {
      used->clear();
      for (int v = n; v != 0;) {
        int h = from_edge[v];
        int u = to[h ^ 1];
        used->push_back(u + s); used->push_back(v + s);
        v = u;
      }
    }
    return dist[n];
  }
};

static double saving(const World& W, int s, int t, int m, double mu) {
  double P = 0;
  for (const Edge& e : W.longer)
    if (e.a >= s && e.b <= t && e.b - e.a <= m) P += std::max(mu * (e.b - e.a) - e.w, 0.0);
  return P;
}

static void die(const char* m) { std::fprintf(stderr, "%s\n", m); std::exit(1); }

int main(int argc, char** argv) {
  if (argc < 5) die("usage: sim mode n reps seed [mu | d]");
  const char* mode = argv[1];
  int n = std::atoi(argv[2]), reps = std::atoi(argv[3]);
  Rng r(std::strtoull(argv[4], nullptr, 10));
  Solver sv;
  if (!std::strcmp(mode, "seg")) {            // D_n alone
    for (int i = 0; i < reps; ++i) {
      World W(n, r);
      std::printf("%.10g\n", sv.solve(W, 0, n));
    }
  } else if (!std::strcmp(mode, "main")) {    // segment [n,2n] inside [0,3n]
    double mu = std::atof(argv[5]);
    int m = (int)std::floor(std::sqrt((double)n));
    std::vector<double> count(n + 1, 0.0);
    std::vector<int> used;
    for (int i = 0; i < reps; ++i) {
      World W(3 * n, r);
      double D = sv.solve(W, n, 2 * n, -1, nullptr, &used);
      for (size_t j = 0; j < used.size(); j += 2) count[std::abs(used[j + 1] - used[j])] += 1;
      // passage time from n to 2n with the whole window [0,3n] allowed
      std::vector<double> ds, dt;
      World& V = W;
      typedef std::pair<double, int> P;
      std::vector<int> head(3 * n + 1, -1), nxt, to;
      std::vector<double> wt, dist(3 * n + 1, 1e300);
      auto add = [&](int a, int b, double w) {
        to.push_back(b); wt.push_back(w); nxt.push_back(head[a]); head[a] = (int)to.size() - 1;
        to.push_back(a); wt.push_back(w); nxt.push_back(head[b]); head[b] = (int)to.size() - 1;
      };
      for (int v = 0; v < 3 * n; ++v) add(v, v + 1, V.S[v + 1] - V.S[v]);
      for (const Edge& e : V.longer) add(e.a, e.b, e.w);
      std::priority_queue<P, std::vector<P>, std::greater<P>> q;
      dist[n] = 0; q.push({0, n});
      while (!q.empty()) {
        P c = q.top(); q.pop();
        if (c.first > dist[c.second]) continue;
        if (c.second == 2 * n) break;
        for (int h = head[c.second]; h >= 0; h = nxt[h]) {
          double nd = c.first + wt[h];
          if (nd < dist[to[h]]) { dist[to[h]] = nd; q.push({nd, to[h]}); }
        }
      }
      // saving sums by dyadic length block [2^k, 2^{k+1})
      std::vector<double> block(32, 0.0);
      for (const Edge& e : W.longer)
        if (e.a >= n && e.b <= 2 * n)
          block[31 - __builtin_clz((unsigned)(e.b - e.a))] += std::max(mu * (e.b - e.a) - e.w, 0.0);
      std::printf("R %.10g %.10g %.10g %.10g %.10g", D, dist[2 * n],
                  saving(W, n, 2 * n, n, mu), saving(W, n, 2 * n, m, mu), W.S[2 * n] - W.S[n]);
      for (int k = 1; (1 << k) <= n; ++k) std::printf(" %.10g", block[k]);
      std::printf("\n");
    }
    for (int d = 1; d <= n; ++d)
      if (count[d] > 0) std::printf("C %d %.10g\n", d, count[d] / reps);
  } else if (!std::strcmp(mode, "thresh")) {  // A_e, H_e, S_e for the middle edge
    int d = std::atoi(argv[5]), x = (n - d) / 2;
    for (int i = 0; i < reps; ++i) {
      World W(n, r);
      int at = -1;
      for (int j = 0; j < (int)W.longer.size(); ++j)
        if (W.longer[j].a == x && W.longer[j].b == x + d) at = j;
      Edge free_edge = {x, x + d, 0.0};
      double without = sv.solve(W, 0, n, at);
      double freed = sv.solve(W, 0, n, at, &free_edge);
      double H = sv.solve(W, x, x + d, at);
      std::printf("%.10g %.10g %.10g\n", without - freed, H, W.S[x + d] - W.S[x]);
    }
  } else if (!std::strcmp(mode, "path")) {    // one realisation, for the picture
    World W(n, r);
    std::vector<int> used;
    double D = sv.solve(W, 0, n, -1, nullptr, &used);
    std::printf("D %.10g %.10g\n", D, W.S[n]);
    for (const Edge& e : W.longer)
      if (e.w <= W.S[e.b] - W.S[e.a]) std::printf("E %d %d\n", e.a, e.b);
    for (size_t j = 0; j < used.size(); j += 2) std::printf("G %d %d\n", used[j], used[j + 1]);
  } else {
    die("unknown mode");
  }
  return 0;
}
