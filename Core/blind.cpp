#include <mutex>
#include "util.hpp"
#include <set>

namespace eng {
namespace {
// Gauß entlang der Zeit (sigma 45) abziehen und normieren
FStack flatFeatures(const Stack& s, const vector<int>& ids) {
    FStack f = features(s, ids); size_t n = f.n(); const int sg = 45, R = 4 * sg; vector<float> k(R + 1); double ks = 0;
    for (int i = 0; i <= R; ++i) { k[i] = float(std::exp(-0.5 * i * i / double(sg * sg))); ks += i ? 2 * k[i] : k[i]; } for (auto& x : k) x = float(x / ks);
    int T = f.T; auto rf = [T](int t) { int p = 2 * T; t = ((t % p) + p) % p; return t < T ? t : p - 1 - t; }; vector<float> g(T * n);
    cv::parallel_for_({0, T}, [&](const cv::Range& r) { for (int t = r.start; t < r.end; ++t) { float* o = &g[t * n]; std::fill(o, o + n, 0.f); for (int d = -R; d <= R; ++d) { const float* p = f.p(rf(t + d)); float w = k[std::abs(d)]; for (size_t i = 0; i < n; ++i) o[i] += w * p[i]; } } });
    for (int t = 0; t < T; ++t) { float* p = f.p(t); for (size_t i = 0; i < n; ++i) p[i] -= g[t * n + i]; float s2 = 1 / (std::sqrt(dot(p, p, n)) + 1e-6f); for (size_t i = 0; i < n; ++i) p[i] *= s2; }
    return f;
}
vector<int> iota(int n) { vector<int> v(n); std::iota(v.begin(), v.end(), 0); return v; }
vector<const float*> rowsOf(FStack& f) { vector<const float*> r; for (int i = 0; i < f.T; ++i) r.push_back(f.p(i)); return r; }

struct Curve { vector<int> lag, ovl; vector<float> c; };
Curve lagCurve(const vector<float>& G, int Ta, int Tb, int minOv) {  // G[t][u] = a_t·b_u ; lag = t-u
    vector<double> s(Ta + Tb - 1, 0); for (int t = 0; t < Ta; ++t) for (int u = 0; u < Tb; ++u) s[t - u + Tb - 1] += G[size_t(t) * Tb + u];
    Curve o; for (int l = -(Tb - 1); l < Ta; ++l) { int v = std::min(Ta, l + Tb) - std::max(0, l); if (v >= minOv) { o.lag.push_back(l); o.ovl.push_back(v); o.c.push_back(float(s[l + Tb - 1] / v)); } } return o;
}
vector<float> peaksZ(const Curve& q) {
    auto m = medianFilter(q.c, 31); int mx = *std::max_element(q.ovl.begin(), q.ovl.end()); vector<float> s(q.c.size()); for (size_t i = 0; i < s.size(); ++i) s[i] = (q.c[i] - m[i]) * std::sqrt(float(q.ovl[i]) / mx);
    auto t = s; float md = medianOf(t); t = s; for (auto& x : t) x = std::abs(x - md); auto t2 = t; double d = std::max({1.4826 * medianOf(t), 0.6 * quantile(t2, 0.9), 2e-4}) + 1e-9; for (auto& x : s) x = float(x / d); return s;
}

struct Loop { bool ok = false, exact = false; double q = -1, period = 0, r = 1, phase = 0, cycles = 0; int bins = 0;
    int label(int t) const { if (exact) return int(std::floor(t * r + phase + 1e-6)) % bins; return std::min(int(std::fmod(t + phase, period) / period * bins), bins - 1); } };
Loop findLoop(const Stack& s, double fps, const Ctx& c) {
    Loop L; if (s.T < 24) return L; int T = std::min(s.T, 4000); FStack f = flatFeatures(s, iota(T)); c.check();
    auto R = rowsOf(f); vector<float> G; gram(R, R, f.n(), G); Curve a = lagCurve(G, T, T, std::max(8, T / 8)), q; for (size_t i = 0; i < a.lag.size(); ++i) if (a.lag[i] >= 6) { q.lag.push_back(a.lag[i]); q.ovl.push_back(a.ovl[i]); q.c.push_back(a.c[i]); }
    if (q.lag.size() < 20) return L; auto z = peaksZ(q); int top = q.lag.back(); vector<float> zi(top + 4, 0), ci(top + 4, 0); for (size_t i = 0; i < z.size(); ++i) { zi[q.lag[i]] = z[i]; ci[q.lag[i]] = q.c[i]; }
    auto mx = [](const vector<float>& v, int a2, int b) { a2 = std::max(0, a2); b = std::min(int(v.size()), b); return a2 < b ? *std::max_element(v.begin() + a2, v.begin() + b) : 0.f; };
    struct Cd { double m; int p, n; }; vector<Cd> cd;
    for (size_t i = 0; i < z.size(); ++i) { if (q.c[i] <= 0.07f || z[i] <= 0.5f) continue; int p = q.lag[i]; if (ci[p] < mx(ci, p - 4, p + 5)) continue; int n = (top - 1) / p, good = 0; double sm = 0; float v0 = 0; if (n < 1) continue; for (int k = 1; k <= n; ++k) { int w = 1 + k / 2; float v = mx(ci, k * p - w, k * p + w + 1); if (k == 1) v0 = v; good += v > 0.5f * v0; sm += v; } if (double(good) / n < 0.75) continue; cd.push_back({sm / n, p, n}); }
    if (cd.empty()) return L; double lim = 0; for (auto& x : cd) lim = std::max(lim, x.m * 0.9); Cd b{0, 1 << 30, 0}; for (auto& x : cd) if (x.m >= lim && x.p < b.p) b = x;
    double per = b.p; for (int k = 1; k <= b.n; ++k) { int lo = std::clamp(int(std::lround(k * per)) - 3, 6, top), hi = std::clamp(int(std::lround(k * per)) + 3, 6, top); float sm = mx(ci, lo, hi + 1), mn = *std::min_element(ci.begin() + lo, ci.begin() + hi + 1); if (hi - lo < 4 || sm < 0.5f * ci[b.p]) break; double w = 0, wx = 0; for (int x = lo; x <= hi; ++x) { double e = std::pow(ci[x] - mn, 2); w += e; wx += e * x; } per += (wx / w / k - per) * k / (k + 1); }
    vector<double> rates{1.0}; for (double r : STD_FPS) if (r < fps * 0.995) rates.push_back(r / fps);
    for (double rr : rates) for (int nb : std::set<int>{int(std::floor(per * rr)), int(std::ceil(per * rr))}) {
        if (nb < 3) continue; vector<std::pair<double, bool>> Ps{{nb / rr, true}}; if (rr == 1.0 && std::abs(per - nb) > 1e-9) Ps.push_back({per, false});
        for (auto& [P, ex] : Ps) { if (std::abs(P / per - 1) > std::max(0.006, 0.6 / (per * std::sqrt(std::max(1, b.n))))) continue; int np = rr != 1.0 || P != std::floor(P) ? 4 : 1;
            for (int ip = 0; ip < np; ++ip) { Loop t; t.exact = ex; t.period = P; t.r = rr; t.phase = ip * 0.25; t.bins = nb; vector<vector<int>> gr(nb); for (int i = 0; i < T; ++i) gr[t.label(i)].push_back(i); double s2 = 0; long n = 0; for (auto& g : gr) for (int x : g) for (int y : g) if (std::abs(x - y) > P / 2) { s2 += G[size_t(x) * T + y]; ++n; } t.q = s2 / std::max(1L, n) * (1 - 0.004 * nb / per); if (t.q > L.q) { L = t; } } } }
    if (!L.bins) return L; L.cycles = s.T / L.period; L.ok = L.cycles >= 2.5; return L;
}
vector<int> findCommon(vector<FStack>& F, vector<char>& has) {
    int n = int(F.size()); struct E { double z; int i, j, lag; }; vector<E> es; vector<int> off(n, 0); has.assign(n, 0);
    for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j) { vector<float> G; gram(rowsOf(F[i]), rowsOf(F[j]), F[i].n(), G); Curve q = lagCurve(G, F[i].T, F[j].T, std::max(12, std::min(F[i].T, F[j].T) / 5)); if (q.c.empty()) continue; auto z = peaksZ(q); size_t k = std::max_element(z.begin(), z.end()) - z.begin(); es.push_back({q.c[k] > 0.06f ? z[k] : 0.0, i, j, q.lag[k]}); }
    std::sort(es.begin(), es.end(), [](auto& a, auto& b) { return a.z > b.z; }); if (es.empty() || es[0].z < 5) return off; has[es[0].i] = 1;
    for (int r = 0; r < n; ++r) for (auto& e : es) { if (e.z < 5) break; if (has[e.i] && !has[e.j]) { off[e.j] = off[e.i] + e.lag; has[e.j] = 1; } else if (has[e.j] && !has[e.i]) { off[e.i] = off[e.j] - e.lag; has[e.i] = 1; } }
    return off;
}

// Helligkeitsverlauf: Pegel (driftfrei) + Schritt (rauscharm), tridiagonal ausgeglichen
vector<vector<float>> brightness(const vector<vector<vector<float>>>& LP, const vector<vector<int>>& labs, const vector<int>& bins, double period) {
    std::map<int, int> pos; int N = int(bins.size()), D = int(LP[0][0].size()); for (int i = 0; i < N; ++i) pos[bins[i]] = i; struct Run { int b; vector<float> v; int t; }; vector<vector<Run>> runs;
    for (size_t i = 0; i < LP.size(); ++i) { vector<Run> rn; int T = std::min(LP[i].size(), labs[i].size()); for (int a = 0; a < T;) { int b = a; vector<float> v(D, 0); while (b < T && labs[i][b] == labs[i][a]) { for (int d = 0; d < D; ++d) v[d] += LP[i][b][d]; ++b; } for (auto& x : v) x /= (b - a); auto it = pos.find(labs[i][a]); rn.push_back({it == pos.end() ? -1 : it->second, v, (a + b - 1) / 2}); a = b; } runs.push_back(rn); }
    vector<vector<vector<float>>> trend(LP.size()); vector<vector<float>> base(LP.size(), vector<float>(D)), level(N, vector<float>(D, 0));
    for (size_t i = 0; i < LP.size(); ++i) for (int d = 0; d < D; ++d) { vector<float> q; for (auto& x : LP[i]) q.push_back(x[d]); base[i][d] = medianOf(q); }
    if (period > 0) { int w = std::max(3, int(std::lround(period))); for (size_t i = 0; i < LP.size(); ++i) { int T = int(LP[i].size()); trend[i].assign(T, vector<float>(D)); for (int d = 0; d < D; ++d) { vector<double> cs(T + 2 * w + 1, 0); for (int t = 0; t < T + 2 * w; ++t) cs[t + 1] = cs[t] + LP[i][std::clamp(t - w, 0, T - 1)][d]; for (int t = 0; t < T; ++t) { int a = t + w - w / 2; trend[i][t][d] = float((cs[a + w] - cs[a]) / w); } } } }
    vector<vector<vector<float>>> lev;
    for (int it = 0; it < (period > 0 ? 1 : 25); ++it) { lev.assign(N, {}); for (size_t i = 0; i < runs.size(); ++i) for (auto& r : runs[i]) if (r.b >= 0) { auto v = r.v; for (int d = 0; d < D; ++d) v[d] -= period > 0 ? trend[i][r.t][d] : base[i][d]; lev[r.b].push_back(v); }
        for (int b = 0; b < N; ++b) for (int d = 0; d < D; ++d) { vector<float> q; for (auto& v : lev[b]) q.push_back(v[d]); level[b][d] = medianOf(q); }
        if (period <= 0) for (size_t i = 0; i < runs.size(); ++i) for (int d = 0; d < D; ++d) { vector<float> q; for (auto& r : runs[i]) if (r.b >= 0) q.push_back(r.v[d] - level[r.b][d]); if (!q.empty()) base[i][d] = medianOf(q); } }
    vector<vector<vector<float>>> stp(N); for (auto& rn : runs) for (size_t j = 0; j + 1 < rn.size(); ++j) if (rn[j].b >= 0 && rn[j + 1].b == (rn[j].b + 1) % N) { auto v = rn[j + 1].v; for (int d = 0; d < D; ++d) v[d] -= rn[j].v[d]; stp[rn[j].b].push_back(v); }
    auto var = [](vector<float> q, float& med) { int n = int(q.size()); auto t = q; med = medianOf(t); for (auto& x : q) x = std::abs(x - med); double s = 1.4826 * medianOf(q); return s * s / n; }; vector<vector<float>> out(N, vector<float>(D));
    for (int d = 0; d < D; ++d) {
        double vl = 0; int nv = 0; for (auto& l : lev) if (l.size() > 2) { vector<float> q; for (auto& v : l) q.push_back(v[d]); float m; vl += var(q, m); ++nv; } vl = (nv ? vl / nv : 100) + 0.3; vector<double> w(N), dm(N, 0);
        for (int b = 0; b < N; ++b) { if (stp[b].empty()) { w[b] = 1e-6; continue; } vector<float> q; for (auto& v : stp[b]) q.push_back(v[d]); float m; double v = var(q, m); dm[b] = m; w[b] = 1 / (q.size() > 1 ? v + 0.05 : 25.0); } if (period <= 0) w[N - 1] = 0;
        // (1/vl + L) x = y, zyklisch: Gauß-Seidel mit Überrelaxation reicht (gut konditioniert), Start = Pegel
        vector<double> x(N), y(N); for (int b = 0; b < N; ++b) { x[b] = level[b][d]; int p = (b + N - 1) % N; y[b] = level[b][d] / vl + w[p] * dm[p] - w[b] * dm[b]; }
        for (int it = 0; it < 4000; ++it) { double ch = 0; for (int b = 0; b < N; ++b) { int p = (b + N - 1) % N, n = (b + 1) % N; double z = (y[b] + w[p] * x[p] + w[b] * x[n]) / (1 / vl + w[p] + w[b]), e = 1.7 * (z - x[b]); x[b] += e; ch = std::max(ch, std::abs(e)); } if (ch < 1e-3) break; }
        for (int b = 0; b < N; ++b) out[b][d] = float(x[b]);
    }
    return out;
}
Mat lpUp(const Mat& lo, Size s) { Mat t, o; cv::GaussianBlur(lo, t, Size(0, 0), 0.6, 0, cv::BORDER_REPLICATE); cv::resize(t, o, s, 0, 0, cv::INTER_CUBIC); return o; }

struct Recon { std::shared_ptr<StoreSource> src; vector<int> order; float a; };
Recon reconstruct(const vector<string>& vids, const vector<vector<int>>& labs, double period, const Ctx& c) {
    std::map<int, vector<std::pair<int, int>>> rep; int W = 0, H = 0;
    { std::map<int, vector<std::pair<int, int>>> gr; for (int i = 0; i < int(labs.size()); ++i) for (int t = 0; t < int(labs[i].size()); ++t) if (labs[i][t] >= 0) gr[labs[i][t]].push_back({i, t});
      for (auto& [b, m] : gr) { vector<std::pair<int, int>> r; for (auto& q : m) if (r.empty() || r.back().first != q.first || q.second - r.back().second > (period > 0 ? period / 2 : 0)) r.push_back(q); if (r.size() > 12) { vector<std::pair<int, int>> s; for (int j : linspaceIdx(0, r.size() - 1.0, 12)) s.push_back(r[j]); r = s; } if (r.size() >= 2) rep[b] = r; } }
    if (rep.size() < 3) throw NotFound("Zu wenig Wiederholungen, um das Overlay-Video zu rekonstruieren.");
    vector<std::set<int>> need(vids.size()); for (auto& [b, m] : rep) for (auto& q : m) need[q.first].insert(q.second);
    Store st, Cs; vector<vector<vector<float>>> LP(vids.size()); int total = 0, done = 0; for (auto& l : labs) total += int(l.size()); Size gs;
    for (size_t i = 0; i < vids.size(); ++i) { auto rd = openReader(vids[i]); Mat fr; int t = 0; while (rd->grab() && rd->retrieve(fr)) { W = fr.cols; H = fr.rows; gs = W >= H ? Size(4, std::max(1, int(std::lround(4.0 * H / W)))) : Size(std::max(1, int(std::lround(4.0 * W / H))), 4); Mat l = resizeTo(f32(resizeTo(fr, Size(gs.width * 16, gs.height * 16))), gs); LP[i].emplace_back((float*)l.datastart, (float*)l.dataend); if (need[i].count(t)) st.addJpg({int(i), t}, fr); ++t; if (++done % 20 == 0) { c.check(); c(0.3 * done / std::max(1, total), "Lies Frames … " + std::to_string(done) + "/" + std::to_string(total)); } } }
    Mat sx, sy, w3; bool loop = period > 0;
    if (loop) {                                      // über alle Phasen stehende Kanten
        c(0.31, "Trenne unbewegte Teile …"); vector<std::pair<int, int>> ks; for (auto& e : st.d) ks.push_back(e.first); auto ids = linspaceIdx(0, ks.size() - 1.0, 60); uniq(ids); vector<Mat> fr; for (int j : ids) fr.push_back(st.get(ks[j])); Mat ax, ay, m2;
        robustGrad([&](int t, int y) { return fr[t].ptr<uchar>(y); }, int(fr.size()), H, W, sx, sy, ax, ay); cv::transform(ax.mul(ax) + ay.mul(ay), m2, cv::Matx13f(1 / 3.f, 1 / 3.f, 1 / 3.f)); Mat mad; cv::sqrt(blur(m2, 6), mad); vector<float> v((float*)mad.datastart, (float*)mad.dataend); float n0 = std::max(1.2f, quantile(v, 0.02)); Mat w = cv::min(cv::max((mad - 1.5 * n0) / (1.5 * n0), 0), 1); cv::merge(vector<Mat>{w, w, w}, w3);
    }
    vector<int> bins; for (auto& e : rep) bins.push_back(e.first); int N = int(bins.size()); vector<Mat> lo;
    for (int n = 0; n < N; ++n) {
        c.check(); c(0.35 + 0.5 * n / N, "Rekonstruiere Overlay-Bild " + std::to_string(n + 1) + "/" + std::to_string(N)); auto& m = rep[bins[n]]; vector<Mat> fr; for (auto& q : m) fr.push_back(st.get(q)); int K = int(fr.size()), z = K <= 8; Mat gx = Mat::zeros(H, W, CV_32FC3), gy = Mat::zeros(H, W, CV_32FC3);
        cv::parallel_for_({0, H}, [&](const cv::Range& r) { vector<float> b; for (int y = r.start; y < r.end; ++y) for (int i = 0; i < W * 3; ++i) for (int d = 0; d < 2; ++d) { if (d ? y + 1 >= H : i >= (W - 1) * 3) continue; float s = loop ? (d ? sy : sx).ptr<float>(y)[i] : 0; b.clear(); for (int k = 0; k < K; ++k) { const uchar* p = fr[k].ptr<uchar>(y); b.push_back(float((d ? fr[k].ptr<uchar>(y + 1)[i] : p[i + 3]) - p[i]) - s); } if (z) b.push_back(0); (d ? gy : gx).ptr<float>(y)[i] = medianOf(b) + (loop ? w3.ptr<float>(y)[i] * s : 0); } });
        Mat C = poisson3(gx, gy); lo.push_back(resizeTo(C, gs)); Cs.addFloat(n, C);
    }
    auto lvl = brightness(LP, labs, bins, period); int D = gs.area() * 3; vector<double> ml(D, 0), mlo(D, 0); for (int n = 0; n < N; ++n) { auto s = cv::mean(lo[n]); for (int d = 0; d < D; ++d) { ml[d] += lvl[n][d] / N; mlo[d] += (((float*)lo[n].data)[d] - (s[0] + s[1] + s[2]) / 3) / N; } }
    // Achtung: Mittel je Bild über alle Kanäle – wie in der Python-Fassung je Kanal
    for (auto& x : mlo) x = 0; for (int n = 0; n < N; ++n) { auto s = cv::mean(lo[n]); for (int d = 0; d < D; ++d) mlo[d] += (((float*)lo[n].data)[d] - s[d % 3]) / N; }
    auto Cof = [&](int n) { Mat f(gs, CV_32FC3); for (int d = 0; d < D; ++d) ((float*)f.data)[d] = float(lvl[n][d] - ml[d] + mlo[d]) - ((float*)lo[n].data)[d]; return Mat(Cs.getFloat(n) + lpUp(f, Size(W, H))); };
    c(0.87, "Bestimme Deckkraft …"); vector<float> cv_[3], rv[3]; Size q4(W / 4, H / 4); auto push = [](const Mat& m, vector<float>* v) { for (int y = 0; y < m.rows; ++y) { auto p = m.ptr<cv::Vec3f>(y); for (int x = 0; x < m.cols; ++x) for (int j = 0; j < 3; ++j) v[j].push_back(p[x][j]); } };
    for (int n = 0; n < N; n += std::max(1, N / 40)) { Mat C = Cof(n); push(resizeTo(C, q4), cv_); auto& m = rep[bins[n]]; for (auto& k : {m[m.size() / 2], m[0]}) push(resizeTo(f32(st.get(k)) - C, q4), rv); }
    double cr = 0, rr = 0, cl[3], off[3], rl[3]; for (int j = 0; j < 3; ++j) { cl[j] = quantile(cv_[j], 0.002); cr = std::max(cr, quantile(cv_[j], 0.998) - cl[j]); rl[j] = quantile(rv[j], 0.002); rr = std::max(rr, quantile(rv[j], 0.998) - rl[j]); }
    double a1 = cr / 248, a2 = 1 - rr / 248; Recon R; R.a = float(std::clamp((a1 + a2) / 2, 0.03, 0.9)); for (int j = 0; j < 3; ++j) { double k0 = -cl[j], k1 = std::max(rl[j], k0); off[j] = k0 + 0.6 * (k1 - k0); }
    auto out = std::make_shared<Store>(); R.src = std::make_shared<StoreSource>(); R.src->st = out; bool big = double(W) * H * N > 2.5e8;
    for (int n = 0; n < N; ++n) { c.check(); if (n % 8 == 0) c(0.88 + 0.1 * n / N, "Speichere Overlay-Bilder …"); Mat o = Cof(n) + cv::Scalar(off[0], off[1], off[2]), u; o.convertTo(u, CV_8U, 1 / R.a); if (big) out->addJpg({n, 0}, u, 97); else out->addPng({n, 0}, u); R.src->keys.push_back(n); }
    R.order = bins; return R;
}
std::shared_ptr<Model> makeModel(int W, int H, const vector<int>& lab, const Recon& R) {
    auto m = std::make_shared<Model>(); m->W = m->OW = W; m->H = m->OH = H; m->alpha = R.a; m->source = R.src; m->index.assign(lab.size(), -1); m->gain.assign(lab.size(), 0);
    for (size_t t = 0; t < lab.size(); ++t) { if (lab[t] < 0) continue; auto it = std::lower_bound(R.order.begin(), R.order.end(), lab[t]); int b = -1, bd = 3; for (auto q : {it, it == R.order.begin() ? it : it - 1}) if (q != R.order.end() && std::abs(*q - lab[t]) < bd) { bd = std::abs(*q - lab[t]); b = int(q - R.order.begin()); } if (b >= 0) { m->index[t] = b; m->gain[t] = 1; } }
    return m;
}
void presence(const Stack& s, Model& m) {
    int K = m.source->count(); if (K < 1) return; FStack O(K, s.h, s.w); for (int i = 0; i < K; ++i) detail(gray(resizeTo(m.source->get(i), Size(s.w, s.h)))).copyTo(O.at(i)); size_t n = O.n(); FStack V = features(s, iota(s.T), false);
    vector<const float*> r; for (int t = 0; t < s.T; t += std::max(1, s.T / 150)) r.push_back(V.p(t)); auto med = temporalMedian(r.data(), int(r.size()), n); vector<float> mo(n, 0); for (int i = 0; i < K; ++i) for (size_t j = 0; j < n; ++j) mo[j] += O.p(i)[j] / K; for (int i = 0; i < K; ++i) for (size_t j = 0; j < n; ++j) O.p(i)[j] -= mo[j];
    vector<float> g(s.T, NAN), q; for (int t = 0; t < s.T && t < int(m.index.size()); ++t) if (m.index[t] >= 0) { float* v = V.p(t); for (size_t j = 0; j < n; ++j) v[j] -= med[j]; const float* o = O.p(m.index[t]); g[t] = dot(v, o, n) / std::max(dot(o, o, n), 1e-6f); q.push_back(g[t]); }
    if (q.size() < 10) return; auto q2 = q; float md = medianOf(q2); if (md <= 0) return; q2.clear(); for (float x : q) if (x > md / 2) q2.push_back(x); float lv = medianOf(q2); for (auto& x : g) if (std::isnan(x)) x = lv; auto f = medianFilter(g, 13);
    for (int i = 0; i < s.T;) { bool off = f[i] < 0.2f * lv; int j = i; while (j < s.T && (f[j] < 0.2f * lv) == off) ++j; if (off && j - i >= 12) for (int t = i; t < j; ++t) { m.gain[t] = 0; m.index[t] = -1; } i = j; }
}

// --------------------------------------------------------------------------
// Einzelclip: Ebenen über Bewegung (Näherung)
// --------------------------------------------------------------------------
using V3 = std::array<double, 3>;
Matx23d driftM(const V3& v, double dt, int W, int H) { double z = std::exp(v[2] * dt), cx = (W - 1) / 2., cy = (H - 1) / 2.; return {z, 0, v[0] * dt + cx * (1 - z), 0, z, v[1] * dt + cy * (1 - z)}; }
V3 findDrift(FStack& F, const vector<int>& idx, const vector<double>& dts, const V3* prev) {
    int h = F.h, w = F.w; double span = 1e-6; for (double d : dts) span = std::max(span, std::abs(d)); auto sel = linspaceIdx(0, idx.size() - 1.0, 9); uniq(sel); int b = std::max(3, w / 16); cv::Rect in(b, b, w - 2 * b, std::max(4, h - 2 * b)); if (in.height + in.y > h) in = cv::Rect(b, h / 8, w - 2 * b, h - h / 4);
    auto score = [&](const V3& v) { Mat a = Mat::zeros(h, w, CV_32F), t; for (int i : sel) { cv::warpAffine(F.at(idx[i]), t, driftM(v, dts[i], w, h), Size(w, h), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP); a += t; } Mat q = a(in); return q.dot(q) / in.area(); };
    double base = score({0, 0, 0}), bq = base * 1.06; V3 bv{0, 0, 0}; if (prev) { double q = score(*prev) * 1.03; if (q > bq) { bq = q; bv = *prev; } } V3 st{1.5 / span, 1.5 / span, 2.5 / (w / 2.) / span}; vector<V3> g; for (int x = -4; x <= 4; ++x) for (int y = -3; y <= 3; ++y) for (int z = -3; z <= 3; ++z) if (x || y || z) g.push_back({x * st[0], y * st[1], z * st[2]});
    vector<double> sc(g.size()); cv::parallel_for_({0, int(g.size())}, [&](const cv::Range& r) { for (int i = r.start; i < r.end; ++i) sc[i] = score(g[i]); }); size_t k = std::max_element(sc.begin(), sc.end()) - sc.begin(); if (sc[k] > bq) { bq = sc[k]; bv = g[k]; }
    if (bv[0] || bv[1] || bv[2]) for (double f : {.5, .25}) for (int it = 0; it < 2; ++it) for (int a = 0; a < 3; ++a) for (int s : {-1, 1}) { V3 v = bv; v[a] += s * f * st[a]; double q = score(v); if (q > bq) { bq = q; bv = v; } } return bv;
}
std::shared_ptr<Model> layered(const string& video, const Stack& s, double fps, int W, int H, const Ctx& c) {
    int T = s.T; vector<float> d; for (int t = 1; t < T; ++t) d.push_back(float(cv::norm(s.at(t), s.at(t - 1), cv::NORM_L1) / (s.h * s.w))); auto md = medianFilter(d, 2 * int(std::lround(fps / 2)) + 1); vector<int> cuts{0}; for (size_t i = 0; i < d.size(); ++i) if (d[i] > 4 * md[i] + 2) cuts.push_back(int(i) + 1); cuts.push_back(T);
    struct Key { int k, a, b; vector<int> w; V3 v{}; }; vector<Key> ks; int step = std::max(1, int(std::lround(.25 * fps))), h = int(std::lround(fps));
    for (size_t i = 0; i + 1 < cuts.size(); ++i) { int a = cuts[i], b = cuts[i + 1]; if (b - a < 6) continue; for (int k = a + step / 2; k < std::max(b, a + step / 2 + 1); k += step) { int lo = std::max(a, k - h), hi = std::min(b, k + h + 1); if (lo == a) hi = std::min(b, a + 2 * h + 1); if (hi == b) lo = std::max(a, b - 2 * h - 1); auto w = linspaceIdx(lo, hi - 1, 17); uniq(w); ks.push_back({k, a, b, w}); } } if (ks.empty()) throw NotFound("Der Clip ist zu kurz.");
    std::map<int, int> last; for (int n = 0; n < int(ks.size()); ++n) for (int t : ks[n].w) last[t] = n; FrameSource src(video, 1); std::map<int, Mat> G; Store Cs; FStack det = features(s, iota(T), false); double sc = double(W) / s.w; V3 prev{}; int seg = -1; vector<float> rg, kmin, kmax; int N = int(ks.size());
    for (int n = 0; n < N; ++n) { auto& q = ks[n]; c.check(); c(.9 * n / N, "Trenne Ebenen … " + std::to_string(n + 1) + "/" + std::to_string(N)); vector<int> idx; for (int t : q.w) { if (!G.count(t)) { Mat f = src.get(t); if (!f.empty()) G[t] = f; } if (G.count(t)) idx.push_back(t); } vector<double> dt; for (int t : idx) dt.push_back((t - q.k) / fps);
        V3 v = findDrift(det, idx, dt, seg == q.a ? &prev : nullptr); prev = v; seg = q.a; v[0] *= sc; v[1] *= sc; q.v = v; vector<Mat> fr; for (size_t i = 0; i < idx.size(); ++i) { Mat f = G[idx[i]]; if (v[0] || v[1] || v[2]) { Mat o; cv::warpAffine(f, o, driftM(v, dt[i], W, H), Size(W, H), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP, cv::BORDER_REPLICATE); f = o; } fr.push_back(f); }
        Mat mx, my, sx, sy, m2, mad; robustGrad([&](int t, int y) { return fr[t].ptr<uchar>(y); }, int(fr.size()), H, W, mx, my, sx, sy); cv::transform(sx.mul(sx) + sy.mul(sy), m2, cv::Matx13f(1 / 3.f, 1 / 3.f, 1 / 3.f)); cv::sqrt(blur(m2, std::max(4., W / 160.)), mad); vector<float> z((float*)mad.datastart, (float*)mad.dataend); float n0 = std::max(1.2f, quantile(z, .02)); Mat w = cv::min(cv::max((mad - 1.3 * n0) / (1.5 * n0), 0), 1), w3; cv::merge(vector<Mat>{w, w, w}, w3);
        shrinkGradients(mx, my, sx, sy, int(fr.size()), 2); Mat C = poisson3(mx.mul(w3), my.mul(w3)); C -= resizeTo(blur(resizeTo(C, Size(std::max(1, W / 8), std::max(1, H / 8))), W / 64.), Size(W, H), cv::INTER_LINEAR); Mat mn = fr[0].clone(); for (auto& f : fr) mn = cv::min(mn, f); Mat lo = f32(mn) - C; auto a = channelQuantiles(C, .01), b = channelQuantiles(lo, .01); kmin.push_back(-(a[0] + a[1] + a[2]) / 3); kmax.push_back((b[0] + b[1] + b[2]) / 3); Mat g; cv::transform(C, g, cv::Matx13f(1 / 3.f, 1 / 3.f, 1 / 3.f)); vector<float> e((float*)g.datastart, (float*)g.dataend), e2 = e; rg.push_back(quantile(e, .995) - quantile(e2, .005)); Cs.addFloat(n, C);
        for (auto it = G.begin(); it != G.end();) it = last[it->first] <= n ? G.erase(it) : std::next(it); }
    float al = std::clamp(medianOf(rg) / 250, .05f, .45f); double k0 = medianOf(kmin), k1 = std::max<double>(k0, medianOf(kmax)), off = (k0 + k1) / 2; auto st = std::make_shared<Store>(); auto so = std::make_shared<StoreSource>(); so->st = st; bool big = double(W) * H * N > 2.5e8; for (int n = 0; n < N; ++n) { Mat u; Cs.getFloat(n).convertTo(u, CV_8U, 1 / al, off / al); if (big) st->addJpg({n, 0}, u, 97); else st->addPng({n, 0}, u); so->keys.push_back(n); }
    auto m = std::make_shared<Model>(); m->W = m->OW = W; m->H = m->OH = H; m->alpha = al; m->source = so; m->kind = "ebenen"; m->index.assign(T, -1); m->gain.assign(T, 0); m->warps.assign(T, Matx23d(1, 0, 0, 0, 1, 0)); for (int t = 0; t < T; ++t) { int b = -1; for (int n = 0; n < N; ++n) if (ks[n].a <= t && t < ks[n].b && (b < 0 || std::abs(ks[n].k - t) < std::abs(ks[b].k - t))) b = n; if (b >= 0) { m->index[t] = b; m->gain[t] = 1; m->warps[t] = driftM(ks[b].v, (t - ks[b].k) / fps, W, H); } } return m;
}
float staticScore(const Stack& s) {
    auto ids = linspaceIdx(0, s.T - 1.0, 240); uniq(ids); FStack f = features(s, ids, false); size_t n = f.n(); vector<vector<float>> p; for (int q = 0; q < 4; ++q) { vector<const float*> r; for (int i = f.T * q / 4; i < f.T * (q + 1) / 4; ++i) r.push_back(f.p(i)); if (!r.empty()) p.push_back(temporalMedian(r.data(), int(r.size()), n)); }
    vector<float> c; for (size_t i = 0; i < p.size(); ++i) for (size_t j = 0; j < i; ++j) c.push_back(dot(p[i].data(), p[j].data(), n) / (std::sqrt(dot(p[i].data(), p[i].data(), n) * dot(p[j].data(), p[j].data(), n)) + 1e-6f)); return medianOf(c);
}
}  // namespace

void blind(const vector<string>& vids, Kind kind, const Ctx& c, Result& out, std::map<string, float>& notes) {
    int n = int(vids.size()); vector<VideoInfo> inf; double load = 0; for (auto& v : vids) { inf.push_back(probeVideo(v)); load += inf.back().frames; } int W = inf[0].w, H = inf[0].h; double k = std::clamp(128 * std::sqrt(9e7 / std::max(1.0, load * 128 * 72)), 64.0, 128.0) / std::max(W, H); Size sz(std::max(16, int(std::lround(W * k))), std::max(16, int(std::lround(H * k))));
    vector<Stack> S; for (int i = 0; i < n; ++i) S.push_back(readSmall(vids[i], sz, c.sub(.2 * i / n, .2 * (i + 1) / n), "Lies Video")); vector<int> rest;
    auto finish = [&](std::shared_ptr<Model> m, int i) { presence(S[i], *m); int x = 0; for (int q : m->index) x += q >= 0; m->coverage = double(x) / m->index.size(); measureBands(vids[i], *m); out.models[vids[i]] = m; };
    vector<Loop> L; for (int i = 0; i < n; ++i) { c(.2 + .05 * i / n, "Suche Wiederholungen im Overlay …"); L.push_back(findLoop(S[i], inf[i].fps, c)); }
    for (int i = 0; i < n; ++i) { if (!L[i].ok) { rest.push_back(i); continue; } vector<int> lab; for (int t = 0; t < S[i].T; ++t) lab.push_back(L[i].label(t)); auto R = reconstruct({vids[i]}, {lab}, L[i].period, c.sub(.25 + .7 * i / n, .25 + .7 * (i + 1) / n)); auto m = makeModel(W, H, lab, R); m->kind = "schleife"; m->loopS = L[i].period / inf[i].fps; m->loops = L[i].cycles; m->overlayFps = inf[i].fps * L[i].bins / L[i].period; finish(m, i); }
    if (rest.size() >= 2) {
        c(.27, "Vergleiche die Clips miteinander …"); double fb = 1e9; for (int i : rest) fb = std::min(fb, inf[i].fps); vector<FStack> F; vector<double> R; for (int i : rest) { double r = inf[i].fps / fb; R.push_back(r); vector<int> ids; for (int t = 0; t < std::min(4000, int(S[i].T / r)); ++t) ids.push_back(std::min(int(std::lround(t * r)), S[i].T - 1)); F.push_back(flatFeatures(S[i], ids)); } vector<char> has; auto off = findCommon(F, has); vector<FStack>().swap(F); vector<int> g; int mn = 1 << 30; for (size_t j = 0; j < rest.size(); ++j) if (has[j]) { g.push_back(int(j)); mn = std::min(mn, off[j]); }
        if (g.size() >= 2) { vector<string> vs; vector<vector<int>> labs; for (int j : g) { vs.push_back(vids[rest[j]]); vector<int> l; for (int t = 0; t < S[rest[j]].T; ++t) l.push_back(int(std::floor(t / R[j] + off[j] - mn + (R[j] > 1.001 ? .5 : 0) + 1e-6))); labs.push_back(l); } auto Q = reconstruct(vs, labs, 0, c.sub(.3, .95)); vector<int> r2; for (size_t x = 0; x < g.size(); ++x) { auto m = makeModel(W, H, labs[x], Q); m->source = Q.src->session(false); m->kind = "gemeinsam"; m->clips = int(g.size()); m->overlayFps = fb; finish(m, rest[g[x]]); } for (size_t j = 0; j < rest.size(); ++j) if (!has[j]) r2.push_back(rest[j]); rest = r2; }
    }
    int j = 0; for (int i : rest) { float st = staticScore(S[i]); notes[vids[i]] = st; auto cc = c.sub(.3 + .65 * j / rest.size(), .3 + .65 * (j + 1) / rest.size()); ++j; if (kind == Kind::Auto && st > .085f) continue; out.models[vids[i]] = layered(vids[i], S[i], inf[i].fps, W, H, cc); }
    c(1, "Fertig");
}
}  // namespace eng
