#include <mutex>
#include "util.hpp"
#include "pocketfft_hdronly.h"
#include <set>

namespace eng {
using cplx = std::complex<float>;

// --------------------------------------------------------------------------
// 1. Grobsuche: Kreuzkorrelation über Zeit und Lage zugleich
// --------------------------------------------------------------------------
namespace {
struct Corr3D {
    int sT, sH, sW; size_t n[3], nc; vector<cplx> FV; float beta = 0.6f; size_t th;
    pocketfft::shape_t shp; pocketfft::stride_t sr, sc;
    Corr3D(FStack& v, int oT, int oH, int oW) : sT(v.T), sH(v.h), sW(v.w), th(std::max(1, cv::getNumThreads())) {
        n[0] = cv::getOptimalDFTSize(sT + oT); n[1] = cv::getOptimalDFTSize(sH + oH); n[2] = cv::getOptimalDFTSize(sW + oW);
        nc = n[2] / 2 + 1; shp = {n[0], n[1], n[2]};
        sr = {ptrdiff_t(n[1] * n[2] * 4), ptrdiff_t(n[2] * 4), 4}; sc = {ptrdiff_t(n[1] * nc * 8), ptrdiff_t(nc * 8), 8};
        FV = fwd(v);
    }
    bool fits(int oT, int oH, int oW) const {
        return sT + oT <= int(n[0]) && sH + oH <= int(n[1]) && sW + oW <= int(n[2]) &&
               double(sT + oT) * (sH + oH) * (sW + oW) >= 0.4 * double(n[0]) * n[1] * n[2];
    }
    vector<cplx> fwd(FStack& f) {
        vector<float> r(n[0] * n[1] * n[2], 0.f);
        for (int t = 0; t < f.T; ++t) for (int y = 0; y < f.h; ++y) memcpy(&r[(t * n[1] + y) * n[2]], f.p(t) + size_t(y) * f.w, f.w * 4);
        vector<cplx> c(n[0] * n[1] * nc);
        pocketfft::r2c(shp, sr, sc, {0, 1, 2}, true, r.data(), c.data(), 1.f, th);
        double m = 0; for (auto& x : c) m += std::abs(x);
        float e = float(0.1 * m / c.size() + 1e-9);
        cv::parallel_for_({0, int(n[0])}, [&](const cv::Range& g) { size_t k = n[1] * nc; for (size_t i = g.start * k; i < g.end * k; ++i) c[i] /= std::pow(std::abs(c[i]) + e, beta); });
        return c;
    }
    // z, dt, dy, dx
    cv::Vec4d search(FStack& o, int minT) {
        auto F = fwd(o);
        for (size_t i = 0; i < F.size(); ++i) F[i] = FV[i] * std::conj(F[i]);
        vector<float> c(n[0] * n[1] * n[2]);
        pocketfft::c2r(shp, sc, sr, {0, 1, 2}, false, F.data(), c.data(), 1.f, th);
        vector<cplx>().swap(F);
        auto ovl = [](int N, int a, int b, vector<float>& w, vector<int>& d) {
            w.resize(N); d.resize(N);
            for (int i = 0; i < N; ++i) { d[i] = i >= a ? i - N : i; w[i] = float(std::max(0, std::min(a, d[i] + b) - std::max(0, d[i]))); }
        };
        vector<float> wt, wy, wx; vector<int> dt, dy, dx;
        ovl(int(n[0]), sT, o.T, wt, dt); ovl(int(n[1]), sH, o.h, wy, dy); ovl(int(n[2]), sW, o.w, wx, dx);
        double amin = std::max(0.03 * sH * sW, 0.35 * o.h * o.w);
        float best = -1e30f; size_t bi = 0; vector<float> smp;
        for (size_t t = 0; t < n[0]; ++t) {
            if (wt[t] < minT) continue;
            for (size_t y = 0; y < n[1]; ++y) for (size_t x = 0; x < n[2]; ++x) {
                double ar = double(wy[y]) * wx[x]; if (ar < amin) continue;
                size_t i = (t * n[1] + y) * n[2] + x; float v = c[i] / std::sqrt(float(wt[t] * ar));
                if (v > best) { best = v; bi = i; }
                if ((sT == 1 || t % 3 == 0) && y % 3 == 0 && x % 3 == 0) smp.push_back(std::abs(v));
            }
        }
        if (smp.empty()) return {0, 0, 0, 0};
        double sd = 1.4826 * medianOf(smp) + 1e-12;
        return {best / sd, double(dt[bi / (n[1] * n[2])]), double(dy[bi / n[2] % n[1]]), double(dx[bi % n[2]])};
    }
};

vector<int> resampleT(int nsrc, double fs, double fd, double sp) {
    int n = std::max(1, int(nsrc / fs / sp * fd)); vector<int> r(n);
    for (int i = 0; i < n; ++i) r[i] = std::min(int(i / fd * sp * fs), nsrc - 1);
    return r;
}
struct Coarse { double z = -1, speed = 1; string name; bool flip = false; Placement pl; Matx23d M; int n = 0; };

Coarse coarseSearch(const Stack& v, double fv, int VW, int VH, const Stack& o, double fo, int OW, int OH, const Ctx& c) {
    double k = double(v.w) / VW, dv = v.T / fv, dO = o.T / fo;
    double fa = std::clamp(14e6 / ((dv + dO) * (2 * v.w) * (2 * v.h)), 2.0, 5.0);
    fa = std::min({fa, fv, std::max(fo, 2.0)});
    FStack V = features(v, resampleT(v.T, fv, fa, 1));
    int minT = int(std::max(4.0, fa * std::clamp(0.25 * std::min(dv, dO), 1.0, 10.0)));
    auto fixed = placements(VW, VH, OW, OH); double base = std::min(double(VW) / OW, double(VH) / OH);
    vector<Placement> freeP;
    for (int i = 0; i < 50; ++i) { double s = base * 1.45 * std::pow(0.16 / 1.45, i / 49.0); freeP.push_back({"frei", s, s}); }
    const vector<double> speeds{0.5, 0.75, 0.8, 0.9, 24 / 25., 25 / 24., 1.1, 1.25, 1.5, 2.0, 4 / 3., 2 / 3.};
    struct P { Placement p; bool f; double s; }; vector<P> plan;
    for (bool f : {false, true}) for (auto& p : fixed) plan.push_back({p, f, 1});
    for (double s : speeds) for (auto& p : fixed) plan.push_back({p, false, s});
    size_t nEarly = plan.size();
    for (auto& p : freeP) plan.push_back({p, false, 1});
    for (auto& p : freeP) plan.push_back({p, true, 1});
    for (double s : speeds) for (auto& p : fixed) plan.push_back({p, true, s});
    std::unique_ptr<Corr3D> corr;
    auto test = [&](const Placement& p, bool flip, double sp) {
        Coarse r;
        Size sz(std::max(6, int(std::lround(OW * p.sx * k))), std::max(6, int(std::lround(OH * p.sy * k))));
        auto ids = resampleT(o.T, fo, fa, sp); if (ids.size() < 4) return r;
        Stack q; q.T = int(ids.size()); q.w = sz.width; q.h = sz.height; q.d.resize(size_t(q.T) * q.w * q.h);
        vector<int> all(q.T);
        for (int i = 0; i < q.T; ++i) { all[i] = i; Mat a = o.at(ids[i]); if (flip) { Mat b; cv::flip(a, b, 1); a = b; }
            resizeTo(a, sz, sz.width < o.w ? cv::INTER_AREA : cv::INTER_LINEAR).copyTo(q.at(i)); }
        FStack O = features(q, all);
        if (!corr || !corr->fits(O.T, O.h, O.w)) { corr.reset(); corr = std::make_unique<Corr3D>(V, O.T, O.h, O.w); }
        auto z = corr->search(O, minT);
        double ax = sz.width / k / OW, ay = sz.height / k / OH;
        r.z = z[0]; r.name = p.name; r.flip = flip; r.speed = sp; r.pl = p;
        r.M = Matx23d(ax, 0, z[3] / k + (ax - 1) / 2, 0, ay, z[2] / k + (ay - 1) / 2);
        return r;
    };
    Coarse best; const double zok = 16, zmin = 10;
    for (size_t n = 0; n < plan.size(); ++n) {
        c.check();
        if (n >= fixed.size() * 2 && best.z >= 2 * zok && best.name != "frei") break;      // eindeutig
        if (n >= nEarly && best.z >= zok && best.name == "frei" && int(n) - best.n > 5) break; // Nachbargrößen geprüft
        c(double(n) / plan.size(), "Suche Overlay in Zeit und Bild … Variante " + std::to_string(n + 1));
        Coarse r = test(plan[n].p, plan[n].f, plan[n].s);
        if (r.z > best.z) { best = r; best.n = int(n); }
    }
    if (best.z < (best.name == "frei" ? zmin + 2 : zmin)) throw NotFound("Das angegebene Overlay-Video wurde in diesem Video nicht gefunden.");
    if (best.name == "frei") { auto p = best.pl; for (double q : {0.97, 0.985, 1.015, 1.03}) { auto r = test({"frei", p.sx * q, p.sy * q}, best.flip, best.speed); if (r.z > best.z) best = r; } }
    Coarse ref = best; vector<double> sp2{1.0}; sp2.insert(sp2.end(), speeds.begin(), speeds.end());
    for (double s : sp2) {
        c.check(); if (s == ref.speed) continue;
        auto r = test(ref.pl, ref.flip, s);
        if (r.z > best.z * (std::abs(s / best.speed - 1) < 0.06 ? 1.15 : 1.05)) best = r;
    }
    return best;
}

vector<double> nominalSlopes(double fv, double fo, double sp) {
    vector<double> a, b; std::set<long long> r;
    for (double f : STD_FPS) { if (std::abs(f / fv - 1) < 0.003) a.push_back(f); if (std::abs(f / fo - 1) < 0.003) b.push_back(f); }
    if (a.empty()) a = {fv}; if (b.empty()) b = {fo};
    for (double x : a) for (double y : b) r.insert(std::llround(y / x * sp * 1e9));
    vector<double> o; for (auto q : r) o.push_back(q * 1e-9); return o;
}

// --------------------------------------------------------------------------
// 2. Zeitpfad
// --------------------------------------------------------------------------
struct Seg { int t0, t1; double slope, icpt; float score = 0; int tau(double t) const { return int(std::floor(slope * t + icpt + 1e-6)); } int len() const { return t1 - t0; } };

vector<int> viterbi(const vector<float>& Z, int T, int K, double r) {
    const float mu = 2.5f, cS = 12, cJ = 20;
    vector<int> sh; for (int s = int(std::floor(r)) - 1; s < int(std::floor(r)) + 3; ++s) if (s >= 0) sh.push_back(s);
    vector<float> cost; for (int s : sh) cost.push_back(float(2.5 * std::abs(s - r) + (std::abs(s - r) > 1.01 ? 2 : 0)));
    vector<uchar> bp(size_t(T) * K); vector<int> jf(T), nf(T, -1); vector<float> D(K), B(K);
    auto E = [&](int t, vector<float>& e) {
        const float* z = &Z[size_t(t) * K]; float mx = *std::max_element(z, z + K); e.resize(K);
        for (int k = 0; k < K; ++k) e[k] = std::clamp(std::min(z[k], 6.f) * mu - mu * mu / 2, -8.f, 12.f) - std::clamp(1.5f * (mx - z[k]), 0.f, 14.f);
    };
    vector<float> e; E(0, e); for (int k = 0; k < K; ++k) { D[k] = e[k] - 4; bp[k] = 251; }
    float dn = 0;
    for (int t = 1; t < T; ++t) {
        int jb = int(std::max_element(D.begin(), D.end()) - D.begin());
        bool j = D[jb] - cJ >= dn - cS; float b0 = std::max(D[jb] - cJ, dn - cS); uchar* bt = &bp[size_t(t) * K];
        std::fill(B.begin(), B.end(), b0); memset(bt, j ? 250 : 251, K);
        for (size_t n = 0; n < sh.size(); ++n) for (int k = sh[n]; k < K; ++k) { float c = D[k - sh[n]] - cost[n]; if (c > B[k]) { B[k] = c; bt[k] = uchar(n); } }
        jf[t] = jb; float d2 = dn; if (D[jb] - cS > dn) { nf[t] = jb; d2 = D[jb] - cS; }
        E(t, e); for (int k = 0; k < K; ++k) D[k] = B[k] + e[k];
        dn = d2;
    }
    vector<int> path(T, -1); int k = int(std::max_element(D.begin(), D.end()) - D.begin()); if (D[k] <= dn) k = -1;
    for (int t = T - 1; t >= 0; --t) {
        path[t] = k;
        if (k < 0) k = nf[t]; else { int b = bp[size_t(t) * K + k]; k = b == 250 ? jf[t] : b == 251 ? -1 : k - sh[b]; }
    }
    return path;
}

using PairFn = std::function<float(int, int)>;      // (Position in ts, tau) -> Übereinstimmung
Seg fitLine(int t0, int t1, const vector<int>& ts0, const vector<double>& tp, const vector<double>& kp, double slope,
            const vector<double>& nominal, const PairFn& pairAt) {
    vector<int> pos(ts0.size()); std::iota(pos.begin(), pos.end(), 0);
    if (pos.size() > 1500) pos = linspaceIdx(0, ts0.size() - 1.0, 1500);
    double tm = 0; for (int p : pos) tm += ts0[p]; tm /= pos.size();
    double L = std::max(1.0, (t1 - t0) / 2.0);
    vector<double> noms; for (double q : nominal) if (std::abs(q / slope - 1) < 0.004) noms.push_back(q); if (noms.empty()) noms = {slope};
    std::map<std::pair<long long, long long>, double> memo;
    auto total = [&](double sl, double c) {
        auto key = std::make_pair(std::llround(sl * 1e10), std::llround(c * 1e6)); auto it = memo.find(key); if (it != memo.end()) return it->second;
        double s = 0; std::mutex mx;
        cv::parallel_for_({0, int(pos.size())}, [&](const cv::Range& r) { double q = 0; for (int i = r.start; i < r.end; ++i) q += pairAt(pos[i], int(std::floor(sl * (ts0[pos[i]] - tm) + c + 1e-6))); std::lock_guard<std::mutex> g(mx); s += q; });
        return memo[key] = s;
    };
    auto phase = [&](double sl, double c0, double rng, double step) {
        vector<double> ds, v; for (double d = -rng; d <= rng + 1e-9; d += step) { ds.push_back(d); v.push_back(total(sl, c0 + d)); }
        double m = *std::max_element(v.begin(), v.end()), a = 1e9, b = -1e9, sum = 0; int n = 0;
        for (size_t i = 0; i < v.size(); ++i) if (v[i] >= m - 1e-4 * std::abs(m)) { a = std::min(a, ds[i]); b = std::max(b, ds[i]); sum += ds[i]; ++n; }
        double d = b - a < 1.01 ? sum / n : ds[std::max_element(v.begin(), v.end()) - v.begin()];
        return std::make_pair(m, c0 + d);
    };
    vector<float> q; for (size_t i = 0; i < tp.size(); ++i) q.push_back(float(kp[i] - slope * (tp[i] - tm)));
    double c0 = medianOf(q), fv = -1e18, fs = slope, fc = c0;
    double ps = slope, pc = c0;
    if (tp.size() > 10) {
        double mx = 0, my = 0, sxx = 0, sxy = 0; for (size_t i = 0; i < tp.size(); ++i) { mx += tp[i]; my += kp[i]; } mx /= tp.size(); my /= tp.size();
        for (size_t i = 0; i < tp.size(); ++i) { sxx += (tp[i] - mx) * (tp[i] - mx); sxy += (tp[i] - mx) * (kp[i] - my); }
        if (sxx > 0) { ps = sxy / sxx; pc = my + ps * (tm - mx); }
    }
    for (auto& a : {std::make_pair(slope, c0), std::make_pair(ps, pc)}) { auto r = phase(a.first, a.second, 3, 0.25); if (r.first > fv) { fv = r.first; fs = a.first; fc = r.second; } }
    for (double step : {2.0, 0.7, 0.25}) for (int d : {-2, -1, 1, 2}) { double sl = fs + d * step / L; auto r = phase(sl, fc, 0.25, 0.25); if (r.first > fv) { fv = r.first; fs = sl; fc = r.second; } }
    double bv = -1e18, bs = slope, bc = fc; bool have = false;
    for (double n : noms) { auto r = phase(n, fc, 1.25, 0.125); if (!have || r.first > bv * 1.0005) { have = true; bv = r.first; bs = n; bc = r.second; } }
    if (fv > bv * 1.02) { bv = fv; bs = fs; bc = fc; }
    return {t0, t1, bs, bc - bs * tm, float(bv / pos.size())};
}

struct PathFinder {
    FStack fv, fo; vector<float> no; int maskW = 0; vector<double> nominal;
    PathFinder(const Stack& v, int VW, int VH, const Stack& o, int OW, int OH, const Matx23d& M, bool flip) {
        double k = double(v.w) / VW, ko = double(o.w) / OW, koy = double(o.h) / OH; auto ctr = [](double q) { return (q - 1) / 2; };
        Matx23d B; for (int r = 0; r < 2; ++r) { B(r, 0) = M(r, 0) * k / ko; B(r, 1) = M(r, 1) * k / koy; B(r, 2) = k * (M(r, 2) + M(r, 0) * ctr(1 / ko) + M(r, 1) * ctr(1 / koy)) + ctr(k); }
        Mat m; cv::warpAffine(Mat::ones(o.h, o.w, CV_32F), m, B, Size(v.w, v.h)); m = m > 0.6;
        cv::erode(m, m, Mat::ones(3, 3, CV_8U), {-1, -1}, 1, cv::BORDER_CONSTANT, cv::Scalar(255));
        vector<int> px; std::set<int> cols; for (int y = 0; y < m.rows; ++y) for (int x = 0; x < m.cols; ++x) if (m.at<uchar>(y, x)) { px.push_back(y * m.cols + x); cols.insert(x); }
        if (px.size() < 30) throw NotFound("Das Overlay liegt außerhalb des Bildes.");
        maskW = int(cols.size());
        auto feats = [&](const Stack& s, bool warp) {
            FStack f(s.T, 1, int(px.size()));
            cv::parallel_for_({0, s.T}, [&](const cv::Range& r) { for (int i = r.start; i < r.end; ++i) {
                Mat x = s.at(i);
                if (warp) { Mat y; if (flip) { cv::flip(x, y, 1); x = y; } Mat w; cv::warpAffine(x, w, B, Size(v.w, v.h), cv::INTER_LINEAR, cv::BORDER_REPLICATE); x = w; }
                Mat d = detail(x); const float* p = d.ptr<float>(); float* q = f.p(i); for (size_t j = 0; j < px.size(); ++j) q[j] = p[px[j]]; } });
            return f;
        };
        fv = feats(v, false); fo = feats(o, true); size_t n = px.size();
        vector<const float*> rows; for (int t = 0; t < fv.T; t += std::max(1, fv.T / 200)) rows.push_back(fv.p(t));
        auto med = temporalMedian(rows.data(), int(rows.size()), n);
        for (int t = 0; t < fv.T; ++t) for (size_t j = 0; j < n; ++j) fv.p(t)[j] -= med[j];
        vector<double> mo(n, 0); int c = 0; for (int t = 0; t < fo.T; t += std::max(1, fo.T / 200), ++c) for (size_t j = 0; j < n; ++j) mo[j] += fo.p(t)[j];
        double nm = 0, nn = 0; for (auto& x : mo) { x /= c; nm += x * x; } for (int t = 0; t < fo.T; ++t) nn += std::sqrt(dot(fo.p(t), fo.p(t), n));
        if (std::sqrt(nm) / (nn / fo.T + 1e-9) < 0.8) for (int t = 0; t < fo.T; ++t) for (size_t j = 0; j < n; ++j) fo.p(t)[j] -= float(mo[j]);
        for (int t = 0; t < fo.T; ++t) no.push_back(std::sqrt(dot(fo.p(t), fo.p(t), n)) + 1e-6f);
    }
    float pair(int t, int tau, bool* ok = nullptr) const {
        bool o = tau >= 0 && tau < fo.T && t >= 0 && t < fv.T; if (ok) *ok = o;
        return o ? dot(fv.p(t), fo.p(tau), fo.w) / no[tau] : 0.f;
    }
    vector<float> matrix(const vector<int>& tv, const vector<int>& to) {
        size_t n = fo.w; auto c = no; float md = 0.3f * medianOf(c);
        vector<const float*> A, B; for (int t : tv) A.push_back(fv.p(t)); for (int t : to) B.push_back(fo.p(t));
        vector<float> S; gram(A, B, n, S); size_t K = to.size();
        // Zufallsniveau: dieselben Overlay-Bilder örtlich verschoben
        int st = std::max<int>(1, int(K) / 200); FStack R(0, 1, int(n)); vector<const float*> rp; vector<vector<float>> rr;
        for (size_t j = 0; j < K; j += st) for (size_t sh : {n / 2 + maskW / 2, n / 3 + maskW / 3}) {
            vector<float> q(n); const float* p = B[j]; float s = 1 / std::max(no[to[j]], md); sh %= n;
            for (size_t i = 0; i < n; ++i) q[(i + sh) % n] = p[i] * s; rr.push_back(std::move(q)); }
        for (auto& q : rr) rp.push_back(q.data());
        vector<float> N; gram(A, rp, n, N); vector<float> sd;
        for (size_t t = 0; t < tv.size(); ++t) { double s = 0; for (size_t j = 0; j < rp.size(); ++j) { double x = N[t * rp.size() + j]; s += x * x; } sd.push_back(float(std::sqrt(s / rp.size()))); }
        auto s2 = sd; float fl = 0.5f * medianOf(s2) + 1e-6f;
        for (size_t t = 0; t < tv.size(); ++t) for (size_t j = 0; j < K; ++j) S[t * K + j] /= std::max(no[to[j]], md) * std::max(sd[t], fl);
        return S;
    }
    Seg fit(int t0, int t1, const vector<double>& tp, const vector<double>& kp, double slope) {
        vector<int> ts; for (int t = t0; t < t1; ++t) ts.push_back(t);
        return fitLine(t0, t1, ts, tp, kp, slope, nominal, [&](int i, int tau) { return pair(ts[i], tau); });
    }
    static vector<Seg> merge(vector<Seg> s) {
        std::sort(s.begin(), s.end(), [](auto& a, auto& b) { return a.t0 < b.t0; }); vector<Seg> o;
        for (auto q : s) {
            if (!o.empty()) {
                auto& p = o.back(); double tj = (p.t1 + q.t0) / 2.0;
                if (std::abs((p.slope * tj + p.icpt) - (q.slope * tj + q.icpt)) < 1.6) { Seg b = p.len() >= q.len() ? p : q; b.t0 = p.t0; b.t1 = std::max(p.t1, q.t1); p = b; continue; }
                q.t0 = std::max(q.t0, p.t1); if (q.t1 <= q.t0) continue;
            }
            o.push_back(q);
        }
        return o;
    }
    bool trim(Seg& s) {
        int T = fv.T; vector<float> z(T), n(T); vector<char> ok(T);
        cv::parallel_for_({0, T}, [&](const cv::Range& r) { for (int t = r.start; t < r.end; ++t) { int tau = s.tau(t); bool o; z[t] = pair(t, tau, &o); ok[t] = o; n[t] = no[std::clamp(tau, 0, fo.T - 1)]; } });
        vector<float> core; double a = 0, b = 0, m = 0, m2 = 0; int c = 0;
        for (int t = s.t0; t < s.t1; ++t) if (ok[t]) { core.push_back(float(t)); a += z[t] * n[t]; b += n[t] * n[t]; bool o; float q = pair(((t - T / 3) % T + T) % T, s.tau(t), &o); if (o) { m += q; m2 += q * q; ++c; } }
        if (core.size() < 3 || a <= 0 || !c) return false;
        float g = float(a / b); double sd = std::sqrt(std::max(0.0, m2 / c - m / c * m / c)) + 1e-6; int mid = int(medianOf(core));
        auto llr = [&](int t) { if (!ok[t]) return -50.0; double mu = g * n[t]; return std::clamp((z[t] * mu - mu * mu / 2) / (sd * sd), -6.0, 6.0) + 0.05; };
        double cs = 0, bst = -1e18; int e = mid; for (int t = mid; t < T; ++t) { cs += llr(t); if (cs > bst) { bst = cs; e = t; } } s.t1 = e + 1;
        cs = 0; bst = -1e18; e = mid; for (int t = mid; t >= 0; --t) { cs += llr(t); if (cs > bst) { bst = cs; e = t; } } s.t0 = e; s.score = g; return true;
    }
    vector<Seg> find(double slope, const Ctx& c, vector<int>& idx) {
        int T = fv.T, K = fo.T, st = std::max(1, int(std::ceil(std::sqrt(double(T) * K / 2e7))));
        vector<int> tv, to; for (int t = 0; t < T; t += st) tv.push_back(t); for (int t = 0; t < K; t += st) to.push_back(t);
        c(0.1, "Suche Anfang, Ende, Schnitte und Schleifen …");
        auto path = viterbi(matrix(tv, to), int(tv.size()), int(to.size()), slope); c.check();
        int n = int(path.size()), last = int(to.size()) - 1;
        for (int i = 0; i < n;) {                    // "Hängenbleiben" ist kein Abspielen
            int j = i; while (j < n && path[j] == path[i]) ++j;
            if (j - i > std::ceil(1 / slope) + 3 && path[i] >= 0) { int v = path[i], a = i, b = j; if (v > 0 && v < last) { ++a; --b; } else if (v == 0) --b; else ++a; for (int q = a; q < b; ++q) path[q] = -1; }
            i = j;
        }
        vector<Seg> segs;
        for (int i = 0; i < n;) {
            if (path[i] < 0) { ++i; continue; }
            int j = i + 1; while (j < n && path[j] >= 0 && path[j] - path[j - 1] >= 0 && path[j] - path[j - 1] <= std::ceil(slope) + 2) ++j;
            if ((j - i) * st >= 5) { vector<double> tp, kp; for (int q = i; q < j; ++q) { tp.push_back(tv[q]); kp.push_back(to[path[q]]); } segs.push_back(fit(tv[i], std::min(T, tv[j - 1] + st), tp, kp, slope)); }
            i = j;
        }
        c(0.6, "Verfeinere Zeitzuordnung …");
        vector<Seg> s2; for (auto s : merge(segs)) if (trim(s) && s.len() >= 3) s2.push_back(s);
        if (!s2.empty()) {
            double a = 0, b = 0, m = 0; for (auto& s : s2) { a += double(s.score) * s.len(); b += s.len(); if (s.len() > 25) m = std::max(m, double(s.score)); } m = std::max(m, a / b);
            vector<Seg> s3; for (auto& s : s2) if (s.score > 0.5 * m && std::abs(s.slope / slope - 1) < 0.12) s3.push_back(s); s2 = s3;
        }
        s2 = merge(s2);
        for (auto& s : s2) { vector<double> tp, kp; for (int t = s.t0; t < s.t1; ++t) { tp.push_back(t); kp.push_back(s.slope * t + s.icpt); } Seg f = fit(s.t0, s.t1, tp, kp, slope); f.score = s.score; s = f; }
        idx.assign(T, -1); auto o = s2; std::sort(o.begin(), o.end(), [](auto& a, auto& b) { return a.len() < b.len(); });
        for (auto& s : o) for (int t = s.t0; t < s.t1; ++t) { int k = s.tau(t); if (k >= 0 && k < K) idx[t] = k; }
        return s2;
    }
};

// --------------------------------------------------------------------------
// 3. Subpixel-Lage
// --------------------------------------------------------------------------
struct Sh { double x, y, dx, dy, q; };
vector<Sh> blockShifts(const vector<Mat>& V, const vector<Mat>& O, int bs, const Mat& mask) {
    int H = V[0].rows, W = V[0].cols; vector<float> win(bs * bs);
    for (int y = 0; y < bs; ++y) for (int x = 0; x < bs; ++x) win[y * bs + x] = float((0.5 - 0.5 * std::cos(2 * M_PI * y / (bs - 1))) * (0.5 - 0.5 * std::cos(2 * M_PI * x / (bs - 1))));
    auto ys = linspaceIdx(0, H - bs, std::max(2, int(std::ceil(1.5 * H / bs)))), xs = linspaceIdx(0, W - bs, std::max(2, int(std::ceil(1.5 * W / bs)))); uniq(ys); uniq(xs);
    vector<cv::Point> pos; for (int y : ys) for (int x : xs) if (cv::mean(mask(cv::Rect(x, y, bs, bs)))[0] > 0.6) pos.push_back({x, y});
    vector<Sh> out(pos.size());
    cv::parallel_for_({0, int(pos.size())}, [&](const cv::Range& rg) {
        pocketfft::shape_t shp{size_t(bs), size_t(bs)}; size_t nc = bs / 2 + 1; pocketfft::stride_t sr{ptrdiff_t(bs * 4), 4}, sc{ptrdiff_t(nc * 8), 8};
        vector<float> b(bs * bs), r(bs * bs); vector<cplx> a(bs * nc), fv(bs * nc), fo(bs * nc);
        for (int i = rg.start; i < rg.end; ++i) {
            std::fill(a.begin(), a.end(), cplx(0));
            for (size_t k = 0; k < V.size(); ++k) {
                for (int s = 0; s < 2; ++s) { const Mat& m = s ? O[k] : V[k]; for (int y = 0; y < bs; ++y) { const float* p = m.ptr<float>(pos[i].y + y) + pos[i].x; for (int x = 0; x < bs; ++x) b[y * bs + x] = p[x] * win[y * bs + x]; }
                    pocketfft::r2c(shp, sr, sc, {0, 1}, true, b.data(), (s ? fo : fv).data(), 1.f, 1); }
                double m = 0; for (auto& c : fv) m += std::abs(c); float e = float(0.2 * m / fv.size() + 1e-6);
                for (size_t j = 0; j < fv.size(); ++j) a[j] += fv[j] * std::conj(fo[j]) / (std::abs(fv[j]) + e);
            }
            pocketfft::c2r(shp, sc, sr, {0, 1}, false, a.data(), r.data(), 1.f, 1);
            auto t = r; float md = medianOf(t); t = r; for (auto& x : t) x = std::abs(x - md); double sd = 1.4826 * medianOf(t) + 1e-12;
            int m = int(std::max_element(r.begin(), r.end()) - r.begin()), y = m / bs, x = m % bs; auto R = [&](int yy, int xx) { return double(r[((yy + bs) % bs) * bs + (xx + bs) % bs]); };
            auto sub = [](double p, double c, double n) { double q = p - 2 * c + n; return std::abs(q) > 1e-12 ? std::clamp(0.5 * (p - n) / q, -0.5, 0.5) : 0.0; };
            double dy = y + sub(R(y - 1, x), R(y, x), R(y + 1, x)), dx = x + sub(R(y, x - 1), R(y, x), R(y, x + 1));
            if (dy > bs / 2.0) dy -= bs; if (dx > bs / 2.0) dx -= bs;
            out[i] = {pos[i].x + bs / 2.0 - 0.5, pos[i].y + bs / 2.0 - 0.5, dx, dy, r[m] / sd};
        }
    });
    return out;
}
bool fitAffine(const vector<Sh>& P, Matx33d& D, double& good) {
    good = 0; size_t n = P.size(); vector<double> w0(n), w(n), res(n); int c = 0; double cx = 0, cy = 0; vector<float> a, b;
    for (size_t i = 0; i < n; ++i) { w0[i] = std::clamp(P[i].q - 7, 0.0, 30.0); cx += P[i].x / n; cy += P[i].y / n; if (w0[i] > 0) { ++c; a.push_back(float(P[i].dx)); b.push_back(float(P[i].dy)); } }
    if (c < 4) return false;
    double mx = medianOf(a), my = medianOf(b); vector<float> d; for (size_t i = 0; i < n; ++i) if (w0[i] > 0) d.push_back(float(std::hypot(P[i].dx - mx, P[i].dy - my)));
    double lim = std::max(4.0, 2.5 * medianOf(d)); for (size_t i = 0; i < n; ++i) w[i] = std::hypot(P[i].dx - mx, P[i].dy - my) < lim ? w0[i] : 0;
    cv::Matx<double, 3, 2> B;
    for (int it = 0; it < 12; ++it) {
        Matx33d A = Matx33d::zeros(); cv::Matx<double, 3, 2> Y = cv::Matx<double, 3, 2>::zeros(); double sw = 0;
        for (size_t i = 0; i < n; ++i) { cv::Vec3d x(P[i].x - cx, P[i].y - cy, 1); sw += w[i]; for (int r = 0; r < 3; ++r) { for (int q = 0; q < 3; ++q) A(r, q) += w[i] * x[r] * x[q]; Y(r, 0) += w[i] * x[r] * P[i].dx; Y(r, 1) += w[i] * x[r] * P[i].dy; } }
        A(0, 0) += 2 * sw + 1e-9; A(1, 1) += 2 * sw + 1e-9; A(2, 2) += 1e-6; B = A.inv() * Y;
        for (size_t i = 0; i < n; ++i) { double ex = P[i].dx - (B(0, 0) * (P[i].x - cx) + B(1, 0) * (P[i].y - cy) + B(2, 0)), ey = P[i].dy - (B(0, 1) * (P[i].x - cx) + B(1, 1) * (P[i].y - cy) + B(2, 1)); res[i] = std::hypot(ex, ey); w[i] = w0[i] / (1 + res[i] * res[i] / 0.16); }
    }
    double g = 0, s = 0; for (size_t i = 0; i < n; ++i) { s += w0[i]; if (res[i] < 1) g += w0[i]; } good = g / s;
    D = Matx33d(1 + B(0, 0), B(1, 0), B(2, 0) - B(0, 0) * cx - B(1, 0) * cy, B(0, 1), 1 + B(1, 1), B(2, 1) - B(0, 1) * cx - B(1, 1) * cy, 0, 0, 1); return true;
}
Matx33d scaleM(int w, int h, int VW, int VH) { double a = double(w) / VW, b = double(h) / VH; return {a, 0, (a - 1) / 2, 0, b, (b - 1) / 2, 0, 0, 1}; }

struct Refiner {
    int VW, VH, OW, OH, w, h; double s; Matx33d S; bool flip; vector<Mat> V; std::map<int, vector<Mat>> O;
    Refiner(int vw, int vh, int ow, int oh, bool f) : VW(vw), VH(vh), OW(ow), OH(oh), flip(f) { s = std::min(1.0, 960.0 / std::max(VW, VH)); w = int(std::lround(VW * s)); h = int(std::lround(VH * s)); S = scaleM(w, h, VW, VH); }
    Matx23d A2(const Matx23d& A) const { return to2(S * to3(A)); }
    Mat vis(const Mat& fr) const { return detail(gray(resizeTo(fr, Size(w, h))), 0.8, 3, 8); }
    vector<Mat> warped(const Matx23d& a, int d, int sub) {
        vector<Mat> r; for (size_t i = 0; i < V.size(); i += sub) r.push_back(Mat());
        cv::parallel_for_({0, int(r.size())}, [&](const cv::Range& g) { for (int i = g.start; i < g.end; ++i) r[i] = detail(warpOverlay(O[d][i * sub], a, Size(w, h), flip), 0.8, 3, 8); });
        return r;
    }
    vector<Sh> blocks(const Matx23d& A, int d, int bs, int sub) {
        auto a = A2(A); double sz = std::min(OW * std::hypot(a(0, 0), a(1, 0)), OH * std::hypot(a(0, 1), a(1, 1)));
        int b = std::min({bs, 2 * int(sz / 5), 2 * (std::min(h, w) / 3)}); b = std::max(24, b - b % 2);
        vector<Mat> v; for (size_t i = 0; i < V.size(); i += sub) v.push_back(V[i]);
        return blockShifts(v, warped(a, d, sub), b, overlayMask(OW, OH, a, Size(w, h)));
    }
    double match(const Matx23d& A, int d) {
        auto a = A2(A); Mat mk = overlayMask(OW, OH, a, Size(w, h)) > 0.9, m; mk.convertTo(m, CV_32F, 1 / 255.0); auto o = warped(a, d, 2); double n = 0, e = 1e-6;
        for (size_t i = 0; i < o.size(); ++i) { Mat q = o[i].mul(m); n += V[2 * i].dot(q); e += q.dot(q); } return n / std::sqrt(e);
    }
    // -> Güte; M und dt werden angepasst
    double run(Matx23d& M, int& dt, const vector<int>& dets, const Ctx& c, string& how) {
        double quality = 0; Matx33d Si = S.inv(), D; double good;
        const int bsz[3] = {128, 64, 64};
        for (int it = 0; it < 3; ++it) {
            c.check(); c(0.5 + 0.12 * it, "Richte Overlay auf Bruchteile eines Pixels aus …");
            if (it == 0) {
                double bq = -1e18; int bd = 0; Matx23d bA = M; auto ds = dets; std::stable_sort(ds.begin(), ds.end(), [](int a, int b) { return std::abs(a) < std::abs(b); });
                for (int d : ds) { c.check(); Matx23d A = M; for (int b2 : {128, 64}) { if (!fitAffine(blocks(A, d, b2, V.size() > 6 ? 2 : 1), D, good)) break; A = to2(Si * D * S * to3(A)); } double q = match(A, d); if (bq < -1e17 || q > bq * 1.004) { bq = q; bd = d; bA = A; } }
                dt = bd; M = bA;
            }
            auto P = blocks(M, dt, bsz[it], 1); if (!fitAffine(P, D, good)) break;
            int k = 0; for (auto& p : P) k += p.q > 8; quality = good * k / P.size(); M = to2(Si * D * S * to3(M));
        }
        how = "frei";
        for (auto& p : placements(VW, VH, OW, OH)) { Matx23d A(p.sx, 0, (VW - OW * p.sx) / 2 + (p.sx - 1) / 2, 0, p.sy, (VH - OH * p.sy) / 2 + (p.sy - 1) / 2); if (cornerDiff(A, M, OW, OH) < 0.6 / s) { M = A; how = p.name; break; } }
        return quality;
    }
};

double refineVideo(FrameSource& sv, FrameSource& so, const vector<int>& idx, int VW, int VH, int OW, int OH, Matx23d& M, bool flip, int& dt, const Ctx& c) {
    Refiner R(VW, VH, OW, OH, flip); vector<int> on, dets; for (size_t t = 0; t < idx.size(); ++t) if (idx[t] >= 0) on.push_back(int(t)); for (int d = -4; d <= 4; ++d) dets.push_back(d);
    auto ids = linspaceIdx(0, on.size() - 1.0, 36); uniq(ids); int n = 0; double lim = std::min(1.0, 960.0 / std::max(OW, OH));
    (void)lim;
    for (int i : ids) {
        c.check(); c(0.5 * n++ / ids.size(), "Lies Vergleichsframes …"); int t = on[i]; Mat fr = sv.get(t); vector<Mat> os; for (int d : dets) { Mat o = so.get(idx[t] + d); if (o.empty()) break; os.push_back(gray(o)); }
        if (fr.empty() || os.size() != dets.size()) continue;
        R.V.push_back(R.vis(fr)); for (size_t k = 0; k < dets.size(); ++k) R.O[dets[k]].push_back(os[k]);
    }
    if (R.V.size() < 4) throw NotFound("Zu wenige gemeinsame Frames für die Feinausrichtung.");
    vector<const float*> rows; for (auto& v : R.V) rows.push_back(v.ptr<float>()); auto med = temporalMedian(rows.data(), int(rows.size()), R.V[0].total()); Mat m(R.h, R.w, CV_32F, med.data()); for (auto& v : R.V) v = v - m;
    string how; return R.run(M, dt, dets, c, how);
}

// --------------------------------------------------------------------------
// 4. Deckkraft, Mischmodus, Farben
// --------------------------------------------------------------------------
void dpairs(const Mat& X, const Mat& Y, const Mat& m, vector<float>& x, vector<float>& y) {
    for (int r = 0; r < X.rows; ++r) for (int c = 0; c < X.cols; ++c) {
        if (!m.at<uchar>(r, c)) continue;
        if (r + 1 < X.rows && m.at<uchar>(r + 1, c)) { x.push_back(X.at<float>(r + 1, c) - X.at<float>(r, c)); y.push_back(Y.at<float>(r + 1, c) - Y.at<float>(r, c)); }
        if (c + 1 < X.cols && m.at<uchar>(r, c + 1)) { x.push_back(X.at<float>(r, c + 1) - X.at<float>(r, c)); y.push_back(Y.at<float>(r, c + 1) - Y.at<float>(r, c)); }
    }
}
Mat mean3(const Mat& a) { Mat o; cv::transform(a, o, cv::Matx13f(1 / 3.f, 1 / 3.f, 1 / 3.f)); return o; }

struct Photo { float a = 0; bool screen = false; cv::Matx33f color = cv::Matx33f::eye(); float an = 0; };
double modePenalty(const vector<Mat>& V, const vector<Mat>& O, const Mat& m, double a, bool screen) {
    int H = m.rows, W = m.cols, N = int(V.size()); size_t viol = 0, cnt = 0; vector<double> sE(H * W, 0), sO(H * W, 0); vector<Mat> E;
    for (int i = 0; i < N; ++i) {
        Mat F = screen ? Mat(255 - (255 - V[i]) / cv::max(1 - O[i] * (a / 255), 0.03)) : Mat((V[i] - O[i] * a) / std::max(1 - a, 0.03)); Mat e = Mat::zeros(H, W, CV_32F);
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) if (m.at<uchar>(y, x)) { float f = F.at<float>(y, x); ++cnt; viol += f > 267 || f < -12;
            if (y && x) { float q = std::log(std::abs(F.at<float>(y, x) - F.at<float>(y - 1, x)) + std::abs(F.at<float>(y, x) - F.at<float>(y, x - 1)) + 2); e.at<float>(y, x) = q; sE[y * W + x] += q / N; sO[y * W + x] += O[i].at<float>(y, x) / N; } }
        E.push_back(e);
    }
    double ee = 1e-12, oo = 1e-12, eo = 0; for (int i = 0; i < N; ++i) for (int y = 1; y < H; ++y) for (int x = 1; x < W; ++x) if (m.at<uchar>(y, x)) { double p = E[i].at<float>(y, x) - sE[y * W + x], q = O[i].at<float>(y, x) - sO[y * W + x]; ee += p * p; oo += q * q; eo += p * q; }
    return 10.0 * viol / std::max<size_t>(cnt, 1) + std::abs(eo / std::sqrt(ee * oo));
}
cv::Matx33f colorMatrix(const vector<Mat>& V, const vector<Mat>& O, const Mat& m, double a) {
    vector<float> x[3], y[3]; for (size_t i = 0; i < V.size(); ++i) { vector<Mat> v, o; cv::split(V[i], v); cv::split(O[i], o); for (int c = 0; c < 3; ++c) dpairs(o[c], v[c], m, x[c], y[c]); }
    size_t n = x[0].size(); if (n < 100) return cv::Matx33f::eye(); double xx = 0; for (int c = 0; c < 3; ++c) for (float q : x[c]) xx += q * q; double lam = 0.02 * xx / 3;
    Matx33d G = Matx33d::eye() * a; vector<float> r(n), t;
    for (int it = 0; it < 15; ++it) {
        for (size_t i = 0; i < n; ++i) { double s = 0; for (int c = 0; c < 3; ++c) { double e = y[c][i] - (G(c, 0) * x[0][i] + G(c, 1) * x[1][i] + G(c, 2) * x[2][i]); s += e * e; } r[i] = float(std::sqrt(s)); }
        t = r; double s = medianOf(t) + 0.3; Matx33d A = Matx33d::eye() * lam, B = Matx33d::eye() * (lam * a);
        for (size_t i = 0; i < n; ++i) { double w = 1 / (1 + (r[i] / s) * (r[i] / s)); for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) { A(p, q) += w * x[p][i] * x[q][i]; B(p, q) += w * x[p][i] * y[q][i]; } }
        G = (A.inv() * B).t();
    }
    Matx33d rel = G * (1 / a);
    auto yuv = [](double r_, double b_) { double g = 1 - r_ - b_, u = 2 * (1 - b_), v = 2 * (1 - r_); return Matx33d(b_, g, r_, (1 - b_) / u, -g / u, -r_ / u, -b_ / v, -g / v, (1 - r_) / v); };
    Matx33d A6 = yuv(.299, .114), A7 = yuv(.2126, .0722), H[3] = {Matx33d::eye(), A7.inv() * A6, A6.inv() * A7}; double er[3];
    for (int h = 0; h < 3; ++h) { double de = 0, dd = 0; for (int i = 0; i < 9; ++i) { double d = 1 / 3. - H[h].val[i], e = rel.val[i] - H[h].val[i]; de += d * e; dd += d * d; } double q = std::clamp(de / dd, 0.0, 0.3), s = 0; for (int i = 0; i < 9; ++i) { double e = rel.val[i] - H[h].val[i] - q * (1 / 3. - H[h].val[i]); s += e * e; } er[h] = std::sqrt(s); }
    int b = int(std::min_element(er, er + 3) - er); return b && er[b] < 0.6 * er[0] && er[0] > 0.12 ? cv::Matx33f(H[b]) : cv::Matx33f::eye();
}
Photo photometry(const vector<Mat>& V3, const vector<Mat>& O3, const Mat& m) {
    vector<Mat> V, O; vector<float> x, y; for (size_t i = 0; i < V3.size(); ++i) { V.push_back(mean3(V3[i])); O.push_back(mean3(O3[i])); dpairs(O[i], V[i], m, x, y); }
    Photo p; double an = std::clamp(robustSlope(x, y), 0.01, 0.97), lo = 0.02, hi = 0.98, as = 0.5; p.an = float(an);
    vector<Mat> Y; for (auto& v : V) { Mat t; cv::log(cv::max(256 - v, 1) / 256, t); Y.push_back(t); }
    for (int it = 0; it < 12; ++it) { as = (lo + hi) / 2; x.clear(); y.clear(); for (size_t i = 0; i < O.size(); ++i) { Mat t; cv::log(1 - O[i] * (as / 256), t); dpairs(t, Y[i], m, x, y); } if (robustSlope(x, y, 1e-3, 1) > 1) lo = as; else hi = as; }
    p.screen = modePenalty(V, O, m, as, true) < modePenalty(V, O, m, an, false) - 0.06; p.a = float(p.screen ? as : an);
    if (!p.screen) { p.color = colorMatrix(V3, O3, m, an); if (cv::norm(p.color - cv::Matx33f::eye(), cv::NORM_INF) > 1e-4) { double s = 0; for (float q : p.color.val) s += q / 3; p.a = float(std::clamp(an * s, 0.01, 0.97)); p.color = p.color * float(an / p.a); } }
    return p;
}

void fitRamp(const vector<int>& t, const vector<double>& g, double a, int edge, bool rise, int& e0, int& L0) {
    double b = 1e18, hb = 1e18; int be = edge, bl = 0, he = edge;
    for (int sh = -30; sh <= 30; ++sh) for (int L : {0, 3, 5, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60}) {
        int e = edge + sh; double s = 0.02 * std::abs(sh);
        for (size_t i = 0; i < t.size(); ++i) { double r = rise ? (t[i] - e + 1.0) / (L + 1) : double(e - t[i]) / (L + 1); s += std::min(std::abs(g[i] / a - std::clamp(r, 0.0, 1.0)), 1.0); }
        if (!L && s < hb) { hb = s; he = e; } if (s < b) { b = s; be = e; bl = L; }
    }
    if (b < 0.8 * hb - 0.5) { e0 = be; L0 = bl; } else { e0 = he; L0 = 0; }
}
}  // namespace

std::shared_ptr<Model> alignVideo(const string& video, const string& ref, const Ctx& c) {
    auto iv = probeVideo(video), io = probeVideo(ref); int VW = iv.w, VH = iv.h, OW = io.w, OH = io.h; double fv = iv.fps, fo = io.fps;
    auto dim = [](double m, int w, int h) { double k = m / std::max(w, h); return Size(std::max(16, int(std::lround(w * k))), std::max(16, int(std::lround(h * k)))); };
    double load = double(std::max(1, iv.frames) + std::max(1, io.frames)) * 128 * 72; double q = std::min(1.0, std::sqrt(9e7 / load));     // lange Videos: gröber rechnen
    Stack v = readSmall(video, dim(std::max(64.0, 128 * q), VW, VH), c.sub(0, .1), "Lies Video"), o = readSmall(ref, dim(std::max(80.0, 160 * q), OW, OH), c.sub(.1, .2), "Lies Overlay-Video");
    Coarse cs = coarseSearch(v, fv, VW, VH, o, fo, OW, OH, c.sub(.2, .5)); double slope = cs.speed * fo / fv; Matx23d M = cs.M; auto nom = nominalSlopes(fv, fo, cs.speed);
    FrameSource sv(video), so(ref, 14); vector<int> idx; vector<Seg> segs; double quality = 0; int T = v.T, K = o.T;
    for (int rnd = 0; rnd < 2; ++rnd) {
        { PathFinder pf(v, VW, VH, o, OW, OH, M, cs.flip); pf.nominal = nom; segs = pf.find(slope, c.sub(.5 + .15 * rnd, .55 + .15 * rnd), idx); }
        if (segs.empty()) throw NotFound("Das Overlay-Video passt zeitlich nirgends sicher zum Video.");
        Matx23d M0 = M; int dt = 0; quality = refineVideo(sv, so, idx, VW, VH, OW, OH, M, cs.flip, dt, c.sub(.55 + .15 * rnd, .65 + .15 * rnd)); if (!dt && cornerDiff(M, M0, OW, OH) < 1) break;
    }
    if (quality < 0.12) throw NotFound("Das angegebene Overlay-Video wurde nicht sicher wiedererkannt.");
    const int ext = 35, NO = -1000000; vector<int> lines(T, NO);
    for (auto& s : segs) for (int t = std::max(0, s.t0 - ext); t < std::min(T, s.t1 + ext); ++t) if (idx[t] < 0 || (t >= s.t0 && t < s.t1)) lines[t] = s.tau(t);
    auto valid = [&](int t) { return lines[t] >= 2 && lines[t] < K - 2; }; vector<int> on; for (int t = 0; t < T; ++t) if (idx[t] >= 0 && valid(t)) on.push_back(t);
    if (on.size() < 6) throw NotFound("Das Overlay ist nur wenige Frames lang zu sehen."); std::set<int> tss; for (int i : linspaceIdx(0, on.size() - 1.0, std::min<int>(int(on.size()), 220))) tss.insert(on[i]);
    struct Ed { int s, e; bool rise; }; vector<Ed> edges;
    for (int i = 0; i < int(segs.size()) && i < 12; ++i) for (bool rise : {true, false}) { int e = rise ? segs[i].t0 : segs[i].t1 - 1; if (e > 0 && e < T - 1) { for (int t = std::max(0, e - ext); t < std::min(T, e + ext); ++t) if (valid(t)) tss.insert(t); edges.push_back({i, e, rise}); } }
    vector<int> ts(tss.begin(), tss.end()); int n = int(ts.size());
    // einmal durch beide Videos messen
    double s = std::min(1.0, 640.0 / std::max(VW, VH)); int w = int(std::lround(VW * s)), h = int(std::lround(VH * s)); Matx23d A = to2(scaleM(w, h, VW, VH) * to3(M)); Mat om = overlayMask(OW, OH, A, Size(w, h)), mk; Mat(om > 0.99).convertTo(mk, CV_32F, 1 / 255.0);
    int lw = VW >= VH ? 80 : std::max(24, 80 * VW / VH), lh = std::max(24, int(std::lround(double(lw) * VH / VW))); vector<std::array<float, 5>> tab(n); vector<Mat> SV(n); vector<std::array<Mat, 5>> SO(n);
    for (int i = 0; i < n; ++i) {
        if (i % 8 == 0) { c.check(); c(.8 + .17 * i / n, "Messe Zeit und Deckkraft … " + std::to_string(i) + "/" + std::to_string(n)); }
        tab[i].fill(NAN); Mat fr = sv.get(ts[i]); if (fr.empty()) continue; SV[i] = resizeTo(f32(resizeTo(fr, Size(w, h))), Size(lw, lh)); Mat dv = detail(gray(resizeTo(fr, Size(w, h))), 0.8, 3, 8).mul(mk);
        Mat ov[5]; for (int d = 0; d < 5; ++d) ov[d] = so.get(lines[ts[i]] + d - 2);
        cv::parallel_for_({0, 5}, [&](const cv::Range& r) { for (int d = r.start; d < r.end; ++d) { if (ov[d].empty()) continue; Mat q = warpOverlay(ov[d], A, Size(w, h), cs.flip), e = detail(gray(q), 0.8, 3, 8).mul(mk); tab[i][d] = float(e.dot(dv) / (cv::norm(e) + 1e-6)); SO[i][d] = resizeTo(f32(q), Size(lw, lh)); } });
    }
    Mat lm = resizeTo(om, Size(lw, lh)) > 0.995, lmE; cv::erode(lm, lmE, Mat::ones(3, 3, CV_8U), {-1, -1}, 1, cv::BORDER_CONSTANT, cv::Scalar(255));
    auto fin = [&](int i) { for (float x : tab[i]) if (!std::isfinite(x)) return false; return true; };
    vector<Seg> ns;
    for (auto& g : segs) {
        vector<int> sel, tt; vector<double> tp, kp; for (int i = 0; i < n; ++i) if (ts[i] >= g.t0 && ts[i] < g.t1 && fin(i)) { sel.push_back(i); tt.push_back(ts[i]); tp.push_back(ts[i]); kp.push_back(g.slope * ts[i] + g.icpt); }
        if (sel.size() < 6) { ns.push_back(g); continue; }
        Seg f = fitLine(g.t0, g.t1, tt, tp, kp, slope, nom, [&](int p, int tau) { int i = sel[p], d = tau - lines[ts[i]] + 2; return d >= 0 && d < 5 ? tab[i][d] : -1.f; }); f.score = g.score; ns.push_back(f);
    }
    vector<int> pick(n, -1); for (auto& g : ns) for (int i = 0; i < n; ++i) if (pick[i] < 0 && ts[i] >= g.t0 - ext && ts[i] < g.t1 + ext) { int d = g.tau(ts[i]) - lines[ts[i]] + 2; if (d >= 0 && d < 5 && !SO[i][d].empty()) pick[i] = d; }
    vector<Mat> V3, O3; for (int i = 0; i < n; ++i) if (pick[i] >= 0 && idx[ts[i]] >= 0 && fin(i)) { V3.push_back(SV[i]); O3.push_back(SO[i][pick[i]]); }
    if (V3.size() < 4) throw NotFound("Zu wenige gemeinsame Frames."); Photo ph = photometry(V3, O3, lmE);
    vector<double> per(T, NAN); vector<float> pa; for (int i = 0; i < n; ++i) if (pick[i] >= 0) { vector<float> x, y; dpairs(mean3(SO[i][pick[i]]), mean3(SV[i]), lm, x, y); double ax = 0; for (float q : x) ax += std::abs(q); if (x.size() > 50 && ax / x.size() > 0.3) { per[ts[i]] = robustSlope(x, y, 0.3, ph.an / 2); if (idx[ts[i]] >= 0) pa.push_back(float(per[ts[i]])); } }
    double aref = pa.empty() ? ph.an : medianOf(pa); if (aref <= 0) aref = ph.an;
    auto m = std::make_shared<Model>(); m->index.assign(T, -1); m->gain.assign(T, 0);
    for (int k = 0; k < int(ns.size()); ++k) {
        auto& g = ns[k]; int e0 = g.t0, L0 = 0, e1 = g.t1 - 1, L1 = 0;
        for (auto& e : edges) if (e.s == k) { vector<int> r; vector<double> gg; int out = 0; for (int t = std::max(0, e.e - ext); t < std::min(T, e.e + ext); ++t) { bool other = false; for (int j = 0; j < int(segs.size()); ++j) other |= j != k && t >= segs[j].t0 && t < segs[j].t1; if (other || std::isnan(per[t])) continue; r.push_back(t); gg.push_back(per[t]); out += t < g.t0 || t >= g.t1; } if (r.size() > 20 && out > 4) { if (e.rise) fitRamp(r, gg, aref, e.e, true, e0, L0); else fitRamp(r, gg, aref, e.e, false, e1, L1); } }
        for (int t = std::max(0, e0); t < std::min(T, e1 + 1); ++t) { int tau = g.tau(t); if (tau < 0 || tau >= K || m->index[t] >= 0) continue; m->index[t] = tau; m->gain[t] = float(std::min(std::clamp((t - e0 + 1.0) / (L0 + 1), 0.0, 1.0), std::clamp((e1 - t + 1.0) / (L1 + 1), 0.0, 1.0))); }
        m->sections.push_back({g.t0 / fv, g.t1 / fv, std::max(0, g.tau(g.t0)) / fo});
    }
    // winzige Lücken (Schleifen-Naht, Schnitt) schließen
    on.clear(); for (int t = 0; t < T; ++t) if (m->index[t] >= 0) on.push_back(t);
    for (size_t j = 0; j + 1 < on.size(); ++j) { int p = on[j], r = on[j + 1]; if (r - p < 2 || r - p > 5 || m->gain[p] <= .9f || m->gain[r] <= .9f) continue;
        for (int t = p + 1; t < r; ++t) { int fw = int(std::lround(m->index[p] + (t - p) * slope)), bw = int(std::lround(m->index[r] - (r - t) * slope)); Mat fr = sv.get(t); double bst = -1e18; int bi = std::clamp(fw, 0, K - 1); std::set<int> cand; for (int x : {fw, bw, fw - 1, bw + 1}) cand.insert(std::clamp(x, 0, K - 1));
            if (!fr.empty()) { Mat dv = detail(gray(resizeTo(fr, Size(w, h)))); for (int x : cand) { Mat o2 = so.get(x); if (o2.empty()) continue; Mat e = detail(gray(warpOverlay(o2, A, Size(w, h), cs.flip))); double z = dv.dot(e) / (cv::norm(e) + 1e-6); if (z > bst) { bst = z; bi = x; } } } m->index[t] = bi; m->gain[t] = 1; } }
    m->W = VW; m->H = VH; m->OW = OW; m->OH = OH; m->alpha = ph.a; m->screen = ph.screen; m->color = ph.color; m->M = M; m->flip = cs.flip; m->adaptive = true; m->kind = "ref-video"; m->source = std::make_shared<FrameSource>(ref, 4);
    vector<float> sl; for (auto& g : ns) sl.push_back(float(g.slope)); m->tempo = medianOf(sl) * fv / fo; c(.98, "Messe Detailverlust durch Kompression …"); measureBands(video, *m); m->source = m->source->session(false); c(1, "Fertig"); return m;
}

// Standbild als Referenz: dieselbe Kette, nur ohne Zeitachse
std::shared_ptr<Model> alignImage(const string& video, const Mat& img, const Ctx& c) {
    auto iv = probeVideo(video); int VW = iv.w, VH = iv.h, OW = img.cols, OH = img.rows; Mat bgr = img, am; if (img.channels() == 4) { vector<Mat> ch; cv::split(img, ch); ch[3].convertTo(am, CV_32F, 1 / 255.0); ch.pop_back(); cv::merge(ch, bgr); double lo; cv::minMaxLoc(am, &lo); if (lo > 0.99) am.release(); } else if (img.channels() == 1) cv::cvtColor(img, bgr, cv::COLOR_GRAY2BGR);
    Mat og = gray(bgr); if (!am.empty()) { Mat f = f32(og); f = f.mul(am) + 128 * (1 - am); f.convertTo(og, CV_8U); }
    double kk = 192.0 / std::max(VW, VH); Size sz(std::max(16, int(std::lround(VW * kk))), std::max(16, int(std::lround(VH * kk)))); Stack v = readSmall(video, sz, c.sub(0, .25), "Lies Video"); int T = v.T; double k = double(sz.width) / VW;
    auto ids = linspaceIdx(0, T - 1.0, std::min(T, 240)); FStack f = features(v, ids, false); vector<const float*> rows; for (int i = 0; i < f.T; ++i) rows.push_back(f.p(i)); auto med = temporalMedian(rows.data(), f.T, f.n()); FStack V(1, f.h, f.w); V.d.assign(med.begin(), med.end());
    Coarse best; vector<Placement> pl = placements(VW, VH, OW, OH); double base = std::min(double(VW) / OW, double(VH) / OH); size_t nf = pl.size(); for (int i = 0; i < 64; ++i) { double s = base * 1.45 * std::pow(0.1 / 1.45, i / 63.0); pl.push_back({"frei", s, s}); }
    std::unique_ptr<Corr3D> corr; const double zok = 14;
    auto test = [&](const Placement& p, bool flip) { Coarse r; Size s2(std::max(6, int(std::lround(OW * p.sx * k))), std::max(6, int(std::lround(OH * p.sy * k)))); Mat a = og; if (flip) cv::flip(og, a, 1); Mat d = detail(resizeTo(a, s2, s2.width < OW ? cv::INTER_AREA : cv::INTER_LINEAR)); FStack O(1, s2.height, s2.width); d.copyTo(O.at(0)); if (!corr || !corr->fits(1, O.h, O.w)) { corr.reset(); corr = std::make_unique<Corr3D>(V, 1, O.h, O.w); } auto z = corr->search(O, 1); double ax = s2.width / k / OW, ay = s2.height / k / OH; r.z = z[0]; r.name = p.name; r.flip = flip; r.pl = p; r.M = Matx23d(ax, 0, z[3] / k + (ax - 1) / 2, 0, ay, z[2] / k + (ay - 1) / 2); return r; };
    for (bool flip : {false, true}) for (size_t i = 0; i < pl.size(); ++i) { c.check(); if (flip && !i && best.z >= zok) break; if (i == nf && best.z >= zok) break; c(.25 + .25 * (i + flip * pl.size()) / (2.0 * pl.size()), "Suche das Bild im Video …"); auto r = test(pl[i], flip); if (r.z > best.z) best = r; }
    if (best.z < 8) throw NotFound("Das angegebene Bild wurde in diesem Video nicht gefunden.");
    // Feinausrichtung an zeitlichen Medianen mehrerer Abschnitte
    Refiner R(VW, VH, OW, OH, best.flip); FrameSource sv(video); const int G = 6, PG = 9; auto pick = linspaceIdx(0, T - 1.0, G * PG); vector<vector<Mat>> grp(G); vector<Mat> SV; vector<int> tt; int lw = VW >= VH ? 80 : std::max(24, 80 * VW / VH), lh = std::max(24, int(std::lround(double(lw) * VH / VW)));
    for (size_t i = 0; i < pick.size(); ++i) { c.check(); c(.5 + .3 * i / pick.size(), "Lies Vergleichsframes …"); Mat fr = sv.get(pick[i]); if (fr.empty()) continue; grp[i % G].push_back(R.vis(fr)); SV.push_back(resizeTo(f32(fr), Size(lw, lh))); tt.push_back(pick[i]); }
    for (auto& g : grp) if (g.size() > 2) { vector<const float*> r; for (auto& x : g) r.push_back(x.ptr<float>()); auto m = temporalMedian(r.data(), int(r.size()), g[0].total()); R.V.push_back(Mat(R.h, R.w, CV_32F, m.data()).clone()); R.O[0].push_back(og); }
    if (R.V.size() < 3) throw NotFound("Der Clip ist zu kurz."); int dt = 0; string how; Matx23d M = best.M; double q = R.run(M, dt, {0}, c.sub(.8, .95), how); if (q < 0.10) throw NotFound("Das angegebene Bild wurde nicht sicher wiedererkannt.");
    auto m = std::make_shared<Model>(); m->W = VW; m->H = VH; m->OW = OW; m->OH = OH; m->M = M; m->flip = best.flip; m->refMask = am; if (best.flip && !am.empty()) cv::flip(am, m->refMask, 1);
    m->index.assign(T, 0); m->gain.assign(T, 1);
    // Abschnitte ohne Overlay (davor/danach) finden
    { Mat o = detail(gray(resizeTo(warpOverlay(bgr, M, Size(VW, VH), best.flip), sz))), mm; Mat(resizeTo(m->mask(), sz) > 0.9).convertTo(mm, CV_32F, 1 / 255.0); o = o.mul(mm); vector<float> g(T); cv::parallel_for_({0, T}, [&](const cv::Range& r) { for (int t = r.start; t < r.end; ++t) g[t] = float(detail(v.at(t)).dot(o)); }); auto t = g; double lv = quantile(t, 0.7); auto s = medianFilter(g, 13); for (int i = 0; i < T;) { int j = i; bool off = s[i] < 0.2 * lv; while (j < T && (s[j] < 0.2 * lv) == off) ++j; if (off && lv > 0 && j - i >= 12) for (int x = i; x < j; ++x) { m->index[x] = -1; m->gain[x] = 0; } i = j; } }
    Mat ow = resizeTo(f32(warpOverlay(bgr, M, Size(VW, VH), best.flip)), Size(lw, lh)), lm = resizeTo(m->mask(), Size(lw, lh)) > 0.99; { vector<Mat> q; for (size_t i = 0; i < SV.size(); ++i) if (m->index[tt[i]] >= 0) q.push_back(SV[i]); if (q.size() < 6) throw NotFound("Das Bild ist nur ganz kurz zu sehen."); SV = q; } vector<Mat> O3(SV.size(), ow); Photo ph = photometry(SV, O3, lm);
    m->alpha = ph.a; m->screen = ph.screen; m->color = ph.color; m->adaptive = true; m->kind = "ref-bild"; m->source = std::make_shared<StillSource>(bgr); if (ph.a < .03f) throw NotFound("Das angegebene Bild wurde in diesem Video nicht gefunden.");
    measureBands(video, *m); c(1, "Fertig"); return m;
}
}  // namespace eng
