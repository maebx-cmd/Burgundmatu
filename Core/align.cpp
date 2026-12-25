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
        double amin = std::max(0.03 * sH * sW, std::min(0.35 * o.h * o.w, 0.6 * sH * sW));   // stark gezoomt: kleiner Ausschnitt füllt das Bild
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
    // Für stark vergrößerte Overlays (Ausschnitt der Vorlage) reicht ein halb so feines Raster
    Stack vh; vh.T = v.T; vh.w = std::max(16, v.w / 2); vh.h = std::max(16, v.h / 2); vh.d.resize(size_t(vh.T) * vh.w * vh.h);
    for (int i = 0; i < v.T; ++i) resizeTo(v.at(i), Size(vh.w, vh.h)).copyTo(vh.at(i));
    FStack Vh = features(vh, resampleT(v.T, fv, fa, 1));
    int minT = int(std::max(4.0, fa * std::clamp(0.25 * std::min(dv, dO), 1.0, 10.0)));
    auto fixed = placements(VW, VH, OW, OH); double base = std::min(double(VW) / OW, double(VH) / OH);
    vector<Placement> freeP;
    for (int i = 0; i < 50; ++i) { double s = base * 1.45 * std::pow(0.16 / 1.45, i / 49.0); freeP.push_back({"frei", s, s}); }
    vector<Placement> zoomP; for (int i = 0; i < 26; ++i) { double s = base * 1.5 * std::pow(4.2 / 1.5, i / 25.0); zoomP.push_back({"frei", s, s}); }
    const vector<double> speeds{0.5, 0.75, 0.8, 0.9, 24 / 25., 25 / 24., 1.1, 1.25, 1.5, 2.0, 4 / 3., 2 / 3.};
    struct P { Placement p; bool f; double s; }; vector<P> plan;
    for (bool f : {false, true}) for (auto& p : fixed) plan.push_back({p, f, 1});
    for (double s : speeds) for (auto& p : fixed) plan.push_back({p, false, s});
    size_t nEarly = plan.size();
    for (auto& p : freeP) plan.push_back({p, false, 1});
    for (auto& p : zoomP) plan.push_back({p, false, 1});
    for (auto& p : freeP) plan.push_back({p, true, 1});
    for (auto& p : zoomP) plan.push_back({p, true, 1});
    for (double s : speeds) for (auto& p : fixed) plan.push_back({p, true, s});
    std::unique_ptr<Corr3D> corrs[2];
    auto test = [&](const Placement& p, bool flip, double sp) {
        Coarse r; bool half = p.name == "frei" && p.sx > base * 1.46; auto& corr = corrs[half]; FStack& V_ = half ? Vh : V; const double kf = v.w / double(VW), k = half ? double(vh.w) / VW : kf, ky = half ? double(vh.h) / VH : kf;
        Size sz(std::max(6, int(std::lround(OW * p.sx * k))), std::max(6, int(std::lround(OH * p.sy * ky))));
        auto ids = resampleT(o.T, fo, fa, sp); if (ids.size() < 4) return r;
        Stack q; q.T = int(ids.size()); q.w = sz.width; q.h = sz.height; q.d.resize(size_t(q.T) * q.w * q.h);
        vector<int> all(q.T);
        for (int i = 0; i < q.T; ++i) { all[i] = i; Mat a = o.at(ids[i]); if (flip) { Mat b; cv::flip(a, b, 1); a = b; }
            resizeTo(a, sz, sz.width < o.w ? cv::INTER_AREA : cv::INTER_LINEAR).copyTo(q.at(i)); }
        FStack O = features(q, all);
        if (!corr || !corr->fits(O.T, O.h, O.w)) { corrs[0].reset(); corrs[1].reset(); corr = std::make_unique<Corr3D>(V_, O.T, O.h, O.w); }
        auto z = corr->search(O, minT);
        double ax = sz.width / k / OW, ay = sz.height / ky / OH;
        r.z = z[0]; r.name = p.name; r.flip = flip; r.speed = sp; r.pl = p;
        r.M = Matx23d(ax, 0, z[3] / k + (ax - 1) / 2, 0, ay, z[2] / ky + (ay - 1) / 2);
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
    double run(Matx23d& M, int& dt, const vector<int>& dets, const Ctx& c, string& how, bool snap = true) {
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
        how = "frei"; if (!snap) return quality;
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

// Farbfilter des Overlays aus Bereichen lernen, in denen NUR das Overlay zu sehen ist (V = T(O)).
// Trimmt auf das am besten passende Viertel aller Pixel; der Rest darf beliebig anders sein.
bool toneFromPlain(const vector<Mat>& V, const vector<Mat>& O, Tone& T) {
    vector<cv::Vec3f> v, o; cv::RNG rng(7); for (size_t i = 0; i < V.size(); ++i) for (int k = 0; k < 1500; ++k) { int y = rng.uniform(0, V[i].rows), x = rng.uniform(0, V[i].cols); v.push_back(V[i].at<cv::Vec3f>(y, x)); o.push_back(O[i].at<cv::Vec3f>(y, x)); }
    size_t n = v.size(); double bestR = 1e9; for (double c0 : {1.0, 1.25, .8}) {
        Tone t = Tone::zeros(); for (int c = 0; c < 3; ++c) { t(c, 0) = float(c0); t(c, 4) = float(128 * (1 - c0)); } double med = 1e9;
        for (int it = 0; it < 14; ++it) {
            vector<float> r(n); auto feat = [&](size_t i, int c) { float q = o[i][c], l = .114f * o[i][0] + .587f * o[i][1] + .299f * o[i][2]; return cv::Vec<double, 5>(q, q * q / 255, q * q * q / 65025, l, 1); };
            for (size_t i = 0; i < n; ++i) { double e = 0; for (int c = 0; c < 3; ++c) { auto f = feat(i, c); double p = 0; for (int k = 0; k < 5; ++k) p += t(c, k) * f[k]; p = std::clamp(p, 0.0, 255.0) - v[i][c]; e += p * p; } r[i] = float(std::sqrt(e / 3)); }
            auto q = r; float th = quantile(q, .22); q = r; med = quantile(q, .11);
            for (int c = 0; c < 3; ++c) { cv::Matx<double, 5, 5> A = cv::Matx<double, 5, 5>::zeros(); cv::Vec<double, 5> b(0, 0, 0, 0, 0); double w = 0; for (size_t i = 0; i < n; ++i) if (r[i] <= th) { auto f = feat(i, c); if (v[i][c] < 3 || v[i][c] > 252) continue; ++w; for (int x = 0; x < 5; ++x) { b[x] += f[x] * v[i][c]; for (int y = 0; y < 5; ++y) A(x, y) += f[x] * f[y]; } } if (w < 50) continue; double pr[5] = {1, 0, 0, 0, 0}, la[5] = {.8, 2, 2, .8, .0005}; for (int x = 0; x < 5; ++x) { A(x, x) += la[x] * w; b[x] += la[x] * w * pr[x]; } auto s = A.solve(b, cv::DECOMP_CHOLESKY); for (int x = 0; x < 5; ++x) t(c, x) = float(s[x]); }
        }
        if (med < bestR) { bestR = med; T = t; }
    }
    // Steigung deutlich unter 1 heißt: kein reines Overlay, sondern gemischt mit dunklem Inhalt. Und ohne spürbaren Filter lieber keinen.
    double dev = 0, sl = 0; for (size_t i = 0; i < n; i += 7) for (int c = 0; c < 3; ++c) { float l = .114f * o[i][0] + .587f * o[i][1] + .299f * o[i][2], q = o[i][c], p = T(c, 0) * q + T(c, 1) * q * q / 255 + T(c, 2) * q * q * q / 65025 + T(c, 3) * l + T(c, 4); dev += std::abs(std::clamp(p, 0.f, 255.f) - q); }
    dev /= 3.0 * ((n + 6) / 7); for (int c = 0; c < 3; ++c) { auto g = [&](double q) { return T(c, 0) * q + T(c, 1) * q * q / 255 + T(c, 2) * q * q * q / 65025 + T(c, 3) * q; }; sl += (g(190) - g(60)) / 130 / 3; }
    return bestR < 3.5 && sl > .8 && dev > 6;
}
// Farbfilter aus den Kanten schätzen, wenn das Overlay überall gemischt ist (Grundhelligkeit nicht messbar -> Schwarz bleibt Schwarz)
bool toneFromEdges(const vector<Mat>& V3, const vector<Mat>& O3, const Mat& m, double a, Tone& T) {
    vector<float> F[7], Y[3]; Tone t = Tone::zeros(); vector<vector<Mat>> vs, os; for (size_t i = 0; i < V3.size(); ++i) { vector<Mat> v, o; cv::split(V3[i], v); cv::split(O3[i], o); Mat l = o[0] * .114 + o[1] * .587 + o[2] * .299; o.push_back(l); vs.push_back(v); os.push_back(o); }
    double c0 = 0, c1 = 0;
    for (int c = 0; c < 3; ++c) {
        vector<float> f[4], y; for (size_t i = 0; i < vs.size(); ++i) { Mat q = os[i][c], q2 = q.mul(q) / 255, q3 = q2.mul(q) / 255; const Mat ph[4] = {q, q2, q3, os[i][3]}; for (int k = 0; k < 4; ++k) { vector<float> d; dpairs(ph[k], vs[i][c], m, f[k], d); if (!k) y.insert(y.end(), d.begin(), d.end()); } }
        size_t n = y.size(); if (n < 500) return false; double xx = 0; for (float q : f[0]) xx += q * q; cv::Vec4d w(a, 0, 0, 0), w0 = w; vector<float> r(n), s; double sc = 1;
        auto cost = [&](const cv::Vec4d& u) { double e = 0; for (size_t i = 0; i < n; ++i) { double q = y[i]; for (int k = 0; k < 4; ++k) q -= u[k] * f[k][i]; e += std::log1p(q * q / (sc * sc)); } return e; };
        for (int it = 0; it < 15; ++it) { for (size_t i = 0; i < n; ++i) { double q = y[i]; for (int k = 0; k < 4; ++k) q -= w[k] * f[k][i]; r[i] = std::abs(float(q)); } s = r; if (it < 6) sc = medianOf(s) + .3; cv::Matx44d A = cv::Matx44d::zeros(); cv::Vec4d b(0, 0, 0, 0); for (size_t i = 0; i < n; ++i) { double q = 1 / (1 + r[i] * r[i] / (sc * sc)); for (int x = 0; x < 4; ++x) { b[x] += q * f[x][i] * y[i]; for (int z = 0; z < 4; ++z) A(x, z) += q * f[x][i] * f[z][i]; } } double la[4] = {.0001, .0006, .0006, .0001}; for (int x = 0; x < 4; ++x) A(x, x) += la[x] * xx; b[0] += la[0] * xx * a; w = A.solve(b, cv::DECOMP_CHOLESKY); }
        c0 += cost(w0); c1 += cost(w); for (int k = 0; k < 4; ++k) t(c, k) = float(w[k] / a);
    }
    if (c1 > .995 * c0) return false;
    for (int c = 0; c < 3; ++c) for (int q = 32; q <= 255; q += 32) { double n = q / 255.0, v = t(c, 0) * q + t(c, 1) * q * n + t(c, 2) * q * n * n + t(c, 3) * q; if (v < .25 * q || v > 2.2 * q) return false; }   // unplausibel
    double dev = 0; size_t nd = 0; for (size_t i = 0; i < O3.size(); i += 5) { Mat d = mean3(cv::abs(applyTone(O3[i], t) - O3[i])); dev += cv::mean(d, m)[0]; ++nd; } if (dev / std::max<size_t>(nd, 1) < 6) return false;   // kaum ein Unterschied: weglassen
    T = t; return true;
}

// Liegt der Inhalt nur in einem Fenster über dem Overlay-Video? Außerhalb gilt dann V = O, dort gibt es
// nichts zu retten – und diese Fläche würde die Deckkraft Richtung 100 % verfälschen.
// D: wie stark sich Video und Overlay je Pixel unterscheiden (oberes Quartil über die Zeit)
cv::Rect findWindow(const Mat& D, const Mat& valid) {
    double k = std::min(1.0, 72.0 / std::max(D.rows, D.cols)); Size gs(std::max(8, int(std::lround(D.cols * k))), std::max(8, int(std::lround(D.rows * k))));
    Mat g = resizeTo(D, gs), va = resizeTo(valid, gs); vector<float> all; for (int y = 0; y < g.rows; ++y) for (int x = 0; x < g.cols; ++x) if (va.at<float>(y, x) > .9f) all.push_back(g.at<float>(y, x));
    if (all.size() < 50) return {}; auto t = all; float q95 = quantile(t, .9); t = all; float q05 = quantile(t, .08); if (q05 > 7 || q95 < 10) return {};
    float th = std::max(5.f, std::min(q05 * 2.2f, .5f * q95)); int H = g.rows, W = g.cols; Mat s(H + 1, W + 1, CV_32S, cv::Scalar(0)); int tot = 0;
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { int v = va.at<float>(y, x) <= .9f ? 0 : g.at<float>(y, x) > th ? 2 : -1; tot += v; s.at<int>(y + 1, x + 1) = v + s.at<int>(y, x + 1) + s.at<int>(y + 1, x) - s.at<int>(y, x); }
    int best = -(1 << 30); cv::Rect r; for (int y0 = 0; y0 < H; ++y0) for (int y1 = y0 + 4; y1 <= H; ++y1) for (int x0 = 0; x0 < W; ++x0) for (int x1 = x0 + 4; x1 <= W; ++x1) { int v = s.at<int>(y1, x1) - s.at<int>(y0, x1) - s.at<int>(y1, x0) + s.at<int>(y0, x0); if (v > best) { best = v; r = cv::Rect(x0, y0, x1 - x0, y1 - y0); } }
    int in = 0, inHi = 0, out = 0, outHi = 0; for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { if (va.at<float>(y, x) <= .9f) continue; bool hi = g.at<float>(y, x) > th; if (r.contains(cv::Point(x, y))) { ++in; inHi += hi; } else { ++out; outHi += hi; } }
    if (out < .05 * (in + out) || outHi > .12 * out || inHi < .6 * in) return {};
    // Kanten pixelgenau: stärkster Sprung im Profil quer zur Kante
    double fx = double(D.cols) / W, fy = double(D.rows) / H; int X0 = int(r.x * fx), X1 = int((r.x + r.width) * fx), Y0 = int(r.y * fy), Y1 = int((r.y + r.height) * fy);
    Mat L; cv::log(D + 2, L); auto edge = [&](int e, int n, int a, int b, bool vert, bool rise, double f) { if ((rise && e <= int(f)) ) e = std::max(e, 0); int R = int(3 * f) + 2; vector<double> p(n); for (int i = std::max(0, e - R - 2); i < std::min(n, e + R + 2); ++i) p[i] = cv::mean(vert ? L(cv::Range(a, b), cv::Range(i, i + 1)) : L(cv::Range(i, i + 1), cv::Range(a, b)))[0];
        double bst = .25; int bi = rise ? (e <= f ? 0 : e) : (e >= n - f ? n : e); for (int i = std::max(2, e - R); i <= std::min(n - 2, e + R); ++i) { double d = (p[i] + p[i + 1 < n ? i + 1 : i] - p[i - 1] - p[i - 2]) / 2 * (rise ? 1 : -1); if (d > bst) { bst = d; bi = i; } } return bi; };
    int mx = int(.15 * (X1 - X0)), my = int(.15 * (Y1 - Y0)); int l = edge(X0, D.cols, Y0 + my, Y1 - my, true, true, fx), rr = edge(X1, D.cols, Y0 + my, Y1 - my, true, false, fx), u = edge(Y0, D.rows, X0 + mx, X1 - mx, false, true, fy), d = edge(Y1, D.rows, X0 + mx, X1 - mx, false, false, fy);
    if (rr - l < 16 || d - u < 16 || double(rr - l) * (d - u) > .95 * D.total()) return {}; return {l, u, rr - l, d - u};
}
cv::Rect windowFrom(FrameSource& sv, const vector<int>& ts, const std::function<Mat(int)>& ov, const Mat& cover, int VW, int VH, const Ctx& c, Tone* tone = nullptr, bool* hasTone = nullptr) {
    double s = std::min(1.0, 720.0 / std::max(VW, VH)); Size sz(int(std::lround(VW * s)), int(std::lround(VH * s))); vector<Mat> d, av, bo;
    for (int t : ts) { c.check(); Mat fr = sv.get(t), o = ov(t); if (fr.empty() || o.empty()) continue; Mat a = blur(f32(resizeTo(fr, sz)), 1.2), b = blur(f32(resizeTo(o, sz)), 1.2); d.push_back(mean3(cv::abs(a - b))); if (tone) { Size q(sz.width / 3, sz.height / 3); av.push_back(resizeTo(a, q)); bo.push_back(resizeTo(b, q)); } }
    if (d.size() < 8) return {}; Mat D(sz, CV_32F); cv::parallel_for_({0, sz.height}, [&](const cv::Range& r) { vector<float> v; for (int y = r.start; y < r.end; ++y) for (int x = 0; x < sz.width; ++x) { v.clear(); for (auto& m : d) v.push_back(m.at<float>(y, x)); D.at<float>(y, x) = quantile(v, .75); } });
    cv::Rect r = findWindow(D, resizeTo(cover, sz)); if (tone) {
        // zweiter Versuch mit gelerntem Farbfilter (Overlay wurde heller/kräftiger/kontrastreicher gemacht)
        Tone t; if (toneFromPlain(av, bo, t)) { Mat D2(av[0].size(), CV_32F); vector<Mat> e; for (size_t i = 0; i < av.size(); ++i) e.push_back(mean3(cv::abs(av[i] - cv::min(cv::max(applyTone(bo[i], t), 0), 255)))); vector<float> v; for (int y = 0; y < D2.rows; ++y) for (int x = 0; x < D2.cols; ++x) { v.clear(); for (auto& m : e) v.push_back(m.at<float>(y, x)); D2.at<float>(y, x) = quantile(v, .75); }
            Mat U = resizeTo(D2, sz, cv::INTER_LINEAR); cv::Rect r2 = findWindow(U, resizeTo(cover, sz)); auto outside = [&](const Mat& X, const cv::Rect& q) { Mat k = Mat::ones(sz, CV_8U); k(q).setTo(0); return cv::mean(X, k)[0]; };
            if (!r2.empty() && (r.empty() || outside(U, r2) < .75 * outside(D, r))) {                         // Kanten im unbearbeiteten Raster nachziehen
                r = r2; *tone = t; *hasTone = true; } } }
    if (r.empty()) return r; int in = s < 1 ? 1 : 0; auto e = [&](int v, int n, int N, bool lo) { return v <= 0 ? 0 : v >= n ? N : int(std::lround(v / s)) + (lo ? 1 + in : -1 - in); };
    int x0 = e(r.x, sz.width, VW, true), x1 = e(r.x + r.width, sz.width, VW, false), y0 = e(r.y, sz.height, VH, true), y1 = e(r.y + r.height, sz.height, VH, false); return {x0, y0, x1 - x0, y1 - y0};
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
// Langsam zoomendes oder wanderndes Overlay: Lage und Zeitversatz in kurzen Fenstern verfolgen.
// Vom sichersten Fenster aus nach beiden Seiten, jeweils mit Vorhersage aus den letzten beiden Schritten.
struct Track { bool on = false; double q = 0; vector<double> t; vector<Matx23d> M; vector<double> tau; };
Track trackDrift(FrameSource& sv, FrameSource& so, const vector<int>& idx, const vector<Seg>& segs, double fv, double slope0, int VW, int VH, int OW, int OH, const Matx23d& M0, bool flip, const Ctx& c) {
    Track R; int T = int(idx.size()); double px = std::max(VW, VH) / 960.0;
    auto segOf = [&](int t) { for (auto& s : segs) if (t >= s.t0 && t < s.t1) return int(&s - &segs[0]); return -1; };
    bool probing = true; double mNew = 0, mOld = 0;
    // -> Güte; M und Versatz (in Overlaybildern) relativ zu tau0 werden angepasst
    auto win = [&](double tc, const std::function<double(int)>& tau0, Matx23d& M, int& dt, int rng, int np, double half) {
        Refiner Q(VW, VH, OW, OH, flip); vector<int> dets; for (int d = -rng; d <= rng; ++d) dets.push_back(d); int sg = segOf(int(tc)); Ctx mute = c; mute.prog = [](double, const string&) {};
        auto ids = linspaceIdx(std::max(0.0, tc - half * fv), std::min(T - 1.0, tc + half * fv), np); uniq(ids);
        for (int t : ids) { if (sg >= 0 && segOf(t) >= 0 && segOf(t) != sg) continue; Mat fr = sv.get(t); if (fr.empty()) continue; vector<Mat> os; int k0 = int(std::floor(tau0(t) + 1e-6)); for (int d : dets) { Mat o = so.get(k0 + d); if (o.empty()) break; os.push_back(gray(o)); } if (os.size() != dets.size()) continue; Q.V.push_back(Q.vis(fr)); for (size_t k = 0; k < dets.size(); ++k) Q.O[dets[k]].push_back(os[k]); }
        if (Q.V.size() < 4) return 0.0; string how; Matx23d A = M; double q = Q.run(A, dt, dets, mute, how, false); if (q > .08) { M = A; if (probing) { mNew += Q.match(A, dt); mOld += Q.match(M0, dt); } } return q;
    };
    vector<int> on; for (int t = 0; t < T; ++t) if (idx[t] >= 0) on.push_back(t); if (on.size() < 2.5 * fv) return R;
    // Schnelltest an fünf Stellen
    double bq = -1; double bt = 0; Matx23d bM; double bo = 0; double spread = 0; vector<Matx23d> probe; c(0, "Prüfe, ob sich das Overlay bewegt …");
    for (double f : {.06, .28, .5, .72, .94}) { c.check(); int t = on[size_t(f * (on.size() - 1))]; Matx23d M = M0; int dt = 0; double off = idx[t] - slope0 * t; double q = win(t, [&](int x) { return off + slope0 * x; }, M, dt, 1, 8, .35); if (q < .15) for (double z : {.94, 1.06, .88, 1.13}) { Matx23d M2 = to2(Matx33d(z, 0, (1 - z) * VW / 2, 0, z, (1 - z) * VH / 2, 0, 0, 1) * to3(M0)); int d2 = 0; double q2 = win(t, [&](int x) { return off + slope0 * x; }, M2, d2, 3, 8, .35); if (q2 > q) { q = q2; M = M2; dt = d2; } if (q > .3) break; } if (q > .15) { probe.push_back(M); spread = std::max(spread, cornerDiff(M, M0, OW, OH)); } if (q > bq) { bq = q; bt = t; bM = M; bo = off + dt; } }
    probing = false; if (bq < .15 || (probe.size() >= 4 && (spread < 1.2 * px || mNew < 1.05 * mOld))) return R;     // nur Messrauschen
    double step = std::max(.4, on.size() / fv / 90) * fv; struct P { double t; Matx23d M; double tau; }; vector<P> all;
    auto walk = [&](int dir) {
        vector<P> h{{bt, bM, bo + slope0 * bt}}; int miss = 0;
        for (double t = bt + dir * step; t >= .3 * fv && t <= T - 1 - .3 * fv; t += dir * step) {
            c.check(); c(std::abs(t - bt) / std::max(1.0, double(on.back() - on.front())), "Verfolge die Bewegung des Overlays …");
            auto& a = h.back(); Matx23d M = a.M; double tau = a.tau + slope0 * (t - a.t), sl = slope0; if (h.size() > 1) { auto& b = h[h.size() - 2]; double k = (t - a.t) / (a.t - b.t); M = a.M + (a.M - b.M) * std::clamp(k, 0.0, 2.0); }
            if (h.size() > 4) { auto& b = h[h.size() - 5]; double s2 = (a.tau - b.tau) / (a.t - b.t); if (s2 > .3 * slope0 && s2 < 3 * slope0) { sl = s2; tau = a.tau + sl * (t - a.t); } }
            if (segOf(int(t)) >= 0 && segOf(int(a.t)) >= 0 && segOf(int(t)) != segOf(int(a.t))) tau = idx[int(t)];
            int dt = 0; Matx23d M2 = M; double q = win(t, [&](int x) { return tau + sl * (x - t); }, M2, dt, 3, 8, .3); if (q < .1 || cornerDiff(M2, M, OW, OH) > 25 * px) { if (++miss > 4) break; continue; } miss = 0; h.push_back({t, M2, std::floor(tau + 1e-6) + dt});
        } h.erase(h.begin()); all.insert(all.end(), h.begin(), h.end());
    };
    all.push_back({bt, bM, bo + slope0 * bt}); walk(1); walk(-1); std::sort(all.begin(), all.end(), [](const P& a, const P& b) { return a.t < b.t; }); if (all.size() < 5) return R;
    // Ausreißer glätten (Median über 3), danach leicht mitteln
    for (size_t i = 0; i < all.size(); ++i) { size_t a = i ? i - 1 : 0, b = std::min(all.size() - 1, i + 1); Matx23d M = all[i].M; if (i && i + 1 < all.size()) for (int k = 0; k < 6; ++k) { double v[3] = {all[a].M.val[k], all[i].M.val[k], all[b].M.val[k]}; std::sort(v, v + 3); M.val[k] = v[1]; } R.t.push_back(all[i].t); R.M.push_back(M); R.tau.push_back(all[i].tau); }
    auto S = R.M; for (size_t i = 1; i + 1 < S.size(); ++i) R.M[i] = S[i - 1] * .25 + S[i] * .5 + S[i + 1] * .25;
    double sp = 0; for (auto& a : R.M) for (auto& b : R.M) sp = std::max(sp, cornerDiff(a, b, OW, OH)); R.on = sp > 1.2 * px; R.q = all.size() * step > .5 * on.size() ? bq : 0; return R;
}
Matx23d trackAt(const Track& R, double t) {
    size_t n = R.t.size(); size_t i = std::lower_bound(R.t.begin(), R.t.end(), t) - R.t.begin(); i = std::clamp<size_t>(i, 1, n - 1); if (n > 4 && (t < R.t.front() || t > R.t.back())) { size_t a = t < R.t.front() ? 0 : n - 4, b = a + 3; double k = (t - R.t[a]) / (R.t[b] - R.t[a]); return R.M[a] * (1 - k) + R.M[b] * k; }
    double k = (t - R.t[i - 1]) / (R.t[i] - R.t[i - 1]); return R.M[i - 1] * (1 - k) + R.M[i] * k;
}
// Feinschliff der bewegten Lage: direkte Bildanpassung (Gauß-Newton, robust) in kurzen Fenstern, danach glatte Bahn durch alle Fenster
void polishTrack(Track& R, FrameSource& sv, FrameSource& so, const vector<int>& idx, double fv, int VW, int VH, int OW, int OH, bool flip, int iters, const Ctx& c) {
    const int T = int(idx.size()); double s = std::min(1.0, 960.0 / std::max(VW, VH)); int w = int(std::lround(VW * s)), h = int(std::lround(VH * s)); Matx33d S = scaleM(w, h, VW, VH), Si = S.inv();
    vector<double> node; for (double t = 0; t < T; t += std::max(.4, T / fv / 160) * fv) if (idx[int(t)] >= 0) node.push_back(t); if (node.size() < 6) return;
    Track N; N.on = R.on; N.q = R.q; int nn = int(node.size()); vector<double> wt(nn, 0); vector<Matx23d> raw(nn);
    for (int k = 0; k < nn; ++k) {
        c.check(); c(double(k) / nn, "Schleife die Bewegung fein …"); Matx23d base = trackAt(R, node[k]); raw[k] = base; vector<Mat> dv, ov; vector<Matx23d> A;
        for (int j = -2; j <= 2; ++j) { int t = int(std::lround(node[k] + j * .04 * fv + (std::abs(j) > 0 ? j : 0))); if (t < 0 || t >= T || idx[t] < 0) continue; Mat fr = sv.get(t), o = so.get(idx[t]); if (fr.empty() || o.empty()) continue; dv.push_back(detail(gray(resizeTo(fr, Size(w, h))), .8, 3, 8)); ov.push_back(o); A.push_back(to2(S * to3(trackAt(R, t)))); }
        if (dv.size() < 3) continue; int n = int(dv.size()); Matx33d D = Matx33d::eye(); bool good = false; double cc = 0;
        for (int it = 0; it < iters; ++it) {
            vector<cv::Matx44d> H(n, cv::Matx44d::zeros()); vector<cv::Vec4d> B(n, cv::Vec4d(0, 0, 0, 0)); vector<double> co(n, 0);
            cv::parallel_for_({0, n}, [&](const cv::Range& g) { for (int i = g.start; i < g.end; ++i) {
                Matx23d Ai = to2(D * to3(A[i])); Mat e = detail(gray(warpOverlay(ov[i], Ai, Size(w, h), flip)), .8, 3, 8), mk = overlayMask(OW, OH, Ai, Size(w, h)) > .99, gx, gy; cv::erode(mk, mk, Mat::ones(5, 5, CV_8U)); cv::Sobel(e, gx, CV_32F, 1, 0, 3, .125); cv::Sobel(e, gy, CV_32F, 0, 1, 3, .125);
                double ve = 0, ee = 1e-6, vv = 1e-6; for (int y = 0; y < h; ++y) { auto *v = dv[i].ptr<float>(y), *q = e.ptr<float>(y); auto* m = mk.ptr<uchar>(y); for (int x = 0; x < w; ++x) if (m[x]) { ve += v[x] * q[x]; ee += q[x] * q[x]; vv += v[x] * v[x]; } }
                double gn = ve / ee; co[i] = ve / std::sqrt(ee * vv); if (gn <= 0) continue;
                for (int p = 0; p < 2; ++p) { double rr = 0, r2 = 0, a = 0, b = 0; size_t cn = 0; for (int y = 0; y < h; ++y) { auto *v = dv[i].ptr<float>(y), *q = e.ptr<float>(y); auto* m = mk.ptr<uchar>(y); for (int x = 0; x < w; ++x) if (m[x]) { double d = v[x] - gn * q[x]; rr += std::abs(d); ++cn; } } r2 = 1.5 * rr / std::max<size_t>(cn, 1) + 1e-3;
                    for (int y = 0; y < h; ++y) { auto *v = dv[i].ptr<float>(y), *q = e.ptr<float>(y), *X = gx.ptr<float>(y), *Y = gy.ptr<float>(y); auto* m = mk.ptr<uchar>(y); double cy = y - h * .5; for (int x = 0; x < w; ++x) if (m[x]) { double d = v[x] - gn * q[x], u = 1 / (1 + d * d / (r2 * r2)); u *= u; a += u * v[x] * q[x]; b += u * q[x] * q[x]; if (p) { double cx = x - w * .5, gX = -X[x] * gn, gY = -Y[x] * gn, J[4] = {gX, gY, (gX * cx + gY * cy) / h, (gY * cx - gX * cy) / h}; for (int k1 = 0; k1 < 4; ++k1) { B[i][k1] += u * J[k1] * d; for (int k2 = k1; k2 < 4; ++k2) H[i](k1, k2) += u * J[k1] * J[k2]; } } } }
                    if (!p && b > 0) gn = std::max(1e-3, a / b); }
            } });
            cv::Matx44d HH = cv::Matx44d::zeros(); cv::Vec4d BB(0, 0, 0, 0); for (int i = 0; i < n; ++i) { HH += H[i]; BB += B[i]; } for (int a = 0; a < 4; ++a) for (int b = 0; b < a; ++b) HH(a, b) = HH(b, a); if (HH(0, 0) < 1 || HH(1, 1) < 1) break; for (int a = 0; a < 4; ++a) HH(a, a) *= 1.0005;
            double m = 0; for (double x : co) m += x / n; if (!it) cc = m; cv::Vec4d d = HH.inv() * BB; double L = std::max({std::abs(d[0]), std::abs(d[1]), std::abs(d[2]) * .5, std::abs(d[3]) * .5}); if (!std::isfinite(L)) break; if (L > 2) d *= 2 / L; double z = d[2] / h, q = d[3] / h, cx = w * .5, cy = h * .5;
            D = Matx33d(1 + z, -q, d[0] - z * cx + q * cy, q, 1 + z, d[1] - q * cx - z * cy, 0, 0, 1) * D; good = m >= cc - .005; if (L < .03) break;
        }
        Matx23d Mn = to2(Si * D * S * to3(base)); if (good && cc > .03 && cornerDiff(Mn, base, OW, OH) < 14 / s) { raw[k] = Mn; wt[k] = cc; }
    }
    // glatte Bahn: örtliche Parabel über die Nachbarn, Ausreißer verlieren Gewicht
    vector<double> rw(nn, 1); vector<Matx23d> sm(nn);
    for (int it = 0; it < 4; ++it) {
        vector<float> er; for (int k = 0; k < nn; ++k) {
            Matx33d H = Matx33d::zeros(); Matx23d best; vector<cv::Vec3d> b(6, cv::Vec3d(0, 0, 0)); for (int j = std::max(0, k - 5); j <= std::min(nn - 1, k + 5); ++j) { double x = (node[j] - node[k]) / fv, z = std::abs(x) / (5.5 * std::max(.4, T / fv / 160)); if (z >= 1) continue; double u = std::pow(1 - z * z * z, 3) * (wt[j] + 1e-4) * rw[j]; cv::Vec3d p(1, x, x * x); H += Matx33d(p[0] * p[0], p[0] * p[1], p[0] * p[2], p[1] * p[0], p[1] * p[1], p[1] * p[2], p[2] * p[0], p[2] * p[1], p[2] * p[2]) * u; for (int q = 0; q < 6; ++q) b[q] += p * (u * raw[j].val[q]); }
            for (int q = 0; q < 3; ++q) H(q, q) += 1e-9; Matx33d I = H.inv(); for (int q = 0; q < 6; ++q) sm[k].val[q] = (I * b[q])[0]; er.push_back(float(cornerDiff(sm[k], raw[k], OW, OH))); }
        double md = std::max(.15, double(medianOf(er))); for (int k = 0; k < nn; ++k) { double e = er[k] / (4 * md); rw[k] = e >= 1 ? 1e-3 : (1 - e * e) * (1 - e * e); }
    }
    R.t = node; R.M = sm;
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
    // Bewegt sich das Overlay im Clip?
    Track tr = trackDrift(sv, so, idx, segs, fv, segs[0].slope, VW, VH, OW, OH, M, cs.flip, c.sub(.75, .8)); 
    auto segs0 = segs; auto idx0 = idx; auto nom0 = nom; double slope0 = slope;
    if (tr.on) {                                     // Zeitgerade aus den verfolgten Fenstern neu bestimmen (Zoom täuscht falsches Tempo vor)
        vector<double> cand = nominalSlopes(fv, fo, 1); for (double x : nom) cand.push_back(x); for (double x : {.5, .75, .8, .9, 1.1, 1.25, 1.5, 2.0}) for (double y : nominalSlopes(fv, fo, x)) cand.push_back(y);
        // Abschnitte auf den verfolgten Bereich ausdehnen
        for (size_t i = 0; i < tr.t.size(); ++i) { int t = int(tr.t[i]), b = -1, bd = 1 << 30; for (int g = 0; g < int(segs.size()); ++g) { int d = t < segs[g].t0 ? segs[g].t0 - t : t >= segs[g].t1 ? t - segs[g].t1 + 1 : 0; if (d < bd) { bd = d; b = g; } } if (bd > 0) { int lo = b ? segs[b - 1].t1 : 0, hi = b + 1 < int(segs.size()) ? segs[b + 1].t0 : T; segs[b].t0 = std::max(lo, std::min(segs[b].t0, t - int(.4 * fv))); segs[b].t1 = std::min(hi, std::max(segs[b].t1, t + int(.4 * fv))); } }
        // Zeitgerade: Kandidaten aus den Fenstern, entschieden wird am Bild selbst (ruhige Szenen täuschen einzelne Fenster)
        double sc = std::min(1.0, 400.0 / std::max(VW, VH)); int w = int(VW * sc), h = int(VH * sc);
        for (auto& g : segs) {
            vector<double> t, k; for (size_t i = 0; i < tr.t.size(); ++i) if (tr.t[i] >= g.t0 && tr.t[i] < g.t1) { t.push_back(tr.t[i]); k.push_back(tr.tau[i] + .5); } if (t.size() < 3) continue;
            struct L { double s, b, v; }; vector<L> ln{{g.slope, g.icpt, 0}}; for (double sl : cand) { vector<float> r0; for (size_t i = 0; i < t.size(); ++i) r0.push_back(float(k[i] - sl * t[i])); for (double q2 : {.1, .25, .4, .5, .6, .75, .9}) { auto r1 = r0; double b = quantile(r1, q2); bool dup = false; for (auto& l : ln) dup |= std::abs(l.s - sl) < 1e-4 && std::abs(l.b - b) < 1.0; if (!dup) ln.push_back({sl, b, 0}); } }
            for (int ti : linspaceIdx(g.t0, g.t1 - 1, 40)) { c.check(); Mat fr = sv.get(ti); if (fr.empty()) continue; Mat dv = detail(gray(resizeTo(fr, Size(w, h)))); Matx23d A = to2(scaleM(w, h, VW, VH) * to3(trackAt(tr, ti))); std::map<int, double> val; for (auto& l : ln) { int x = int(std::floor(l.s * ti + l.b + 1e-6)); if (x >= 0 && x < K) val[x] = 0; } for (auto& [x, y] : val) { Mat o2 = so.get(x); if (o2.empty()) continue; Mat e = detail(gray(warpOverlay(o2, A, Size(w, h), cs.flip))); y = dv.dot(e) / (cv::norm(e) + 1e-6); } for (auto& l : ln) { int x = int(std::floor(l.s * ti + l.b + 1e-6)); auto it = val.find(x); if (it != val.end()) l.v += it->second; } }
            double bv = -1e18; for (auto& l : ln) { double v = l.v * (std::abs(l.s / cand[0] - 1) < .02 ? 1.03 : 1.0); if (v > bv) { bv = v; g.slope = l.s; g.icpt = l.b; } }
        }
        slope = segs[0].slope; nom = nominalSlopes(fv, fo, slope * fv / fo); for (auto& g : segs) for (int t = g.t0; t < g.t1; ++t) { int k = g.tau(t); idx[t] = k >= 0 && k < K ? k : -1; }
        // bis zum Clip-Rand fortsetzen, falls dort nur die Lage nicht mehr gepasst hat
        if (segs.size() == 1) { auto& g = segs[0]; if (g.t0 < 1.5 * fv) g.t0 = 0; if (g.t1 > T - 1.5 * fv) g.t1 = T; for (int t = g.t0; t < g.t1; ++t) { int k = g.tau(t); idx[t] = k >= 0 && k < K ? k : -1; } }
    }
    if (tr.on) {                                     // Gegenprobe: Passt die bewegte Lage wirklich besser als eine feste? (sonst war es nur Messrauschen)
        double sc = std::min(1.0, 720.0 / std::max(VW, VH)), a = 0, b = 0; int w = int(VW * sc), h = int(VH * sc); Matx33d S = scaleM(w, h, VW, VH); Mat mk = overlayMask(OW, OH, to2(S * to3(M)), Size(w, h)) > .9, mf; mk.convertTo(mf, CV_32F, 1 / 255.0);
        for (int t : linspaceIdx(0, T - 1.0, 60)) { if (idx0[t] < 0 && idx[t] < 0) continue; c.check(); Mat fr = sv.get(t); if (fr.empty()) continue; Mat dv = detail(gray(resizeTo(fr, Size(w, h))), .8, 3, 8).mul(mf); auto sco = [&](int k, const Matx23d& A) { Mat o2 = k < 0 ? Mat() : so.get(k); if (o2.empty()) return 0.0; Mat e = detail(gray(warpOverlay(o2, to2(S * to3(A)), Size(w, h), cs.flip)), .8, 3, 8).mul(mf); return dv.dot(e) / (cv::norm(e) + 1e-6); }; a += sco(idx0[t], M); b += sco(idx[t], trackAt(tr, t)); }
        if (b < 1.06 * a) { tr.on = false; segs = segs0; idx = idx0; nom = nom0; slope = slope0; }
    }
    if (tr.on) for (int k = 0; k < 2; ++k) polishTrack(tr, sv, so, idx, fv, VW, VH, OW, OH, cs.flip, k ? 4 : 8, c.sub(.79 + .005 * k, .795 + .005 * k));
    if (tr.on) quality = std::max(quality, tr.q); if (quality < 0.12) throw NotFound("Das angegebene Overlay-Video wurde nicht sicher wiedererkannt.");
    auto Mt = [&](int t) { return tr.on ? trackAt(tr, t) : M; };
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
        Matx23d Ai = tr.on ? to2(scaleM(w, h, VW, VH) * to3(Mt(ts[i]))) : A; tab[i].fill(NAN); Mat fr = sv.get(ts[i]); if (fr.empty()) continue; SV[i] = resizeTo(f32(resizeTo(fr, Size(w, h))), Size(lw, lh)); Mat dv = detail(gray(resizeTo(fr, Size(w, h))), 0.8, 3, 8).mul(mk);
        Mat ov[5]; for (int d = 0; d < 5; ++d) ov[d] = so.get(lines[ts[i]] + d - 2);
        cv::parallel_for_({0, 5}, [&](const cv::Range& r) { for (int d = r.start; d < r.end; ++d) { if (ov[d].empty()) continue; Mat q = warpOverlay(ov[d], Ai, Size(w, h), cs.flip), e = detail(gray(q), 0.8, 3, 8).mul(mk); tab[i][d] = float(e.dot(dv) / (cv::norm(e) + 1e-6)); SO[i][d] = resizeTo(f32(q), Size(lw, lh)); } });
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
    Tone tone; bool hasTone = false; Mat lm0, lmE0; cv::Rect region; {
        vector<int> tw; for (int i : linspaceIdx(0, n - 1.0, 40)) if (pick[i] >= 0 && idx[ts[i]] >= 0) tw.push_back(ts[i]); uniq(tw); std::map<int, int> tau; for (int i = 0; i < n; ++i) if (pick[i] >= 0) tau[ts[i]] = lines[ts[i]] + pick[i] - 2;
        region = windowFrom(sv, tw, [&](int t) { Mat o = so.get(tau[t]); return o.empty() ? o : warpOverlay(o, Mt(t), Size(VW, VH), cs.flip); }, overlayMask(OW, OH, M, Size(VW, VH)), VW, VH, c, &tone, &hasTone);
        lm0 = lm.clone(); lmE0 = lmE.clone(); if (!region.empty()) { Mat r = Mat::zeros(VH, VW, CV_8U); r(region).setTo(255); Mat f; r.convertTo(f, CV_32F, 1 / 255.0); Mat q = resizeTo(f, Size(lw, lh)) > .995; lm &= q; lmE &= q; }
    }
    vector<Mat> V3, O3; for (int i = 0; i < n; ++i) if (pick[i] >= 0 && idx[ts[i]] >= 0 && fin(i)) { V3.push_back(SV[i]); O3.push_back(SO[i][pick[i]]); }
    if (V3.size() < 4) throw NotFound("Zu wenige gemeinsame Frames."); auto toned = [&](const Mat& x) { return Mat(cv::min(cv::max(applyTone(x, tone), 0), 255)); }; Photo ph;
    if (!region.empty()) {                           // Gegenprobe: Im Fenster muss wirklich gemischt sein, sonst war es nur dunkler Inhalt
        vector<Mat> O4 = O3; if (hasTone) for (auto& x : O4) x = toned(x); ph = cv::countNonZero(lmE) > 40 ? photometry(V3, O4, lmE) : Photo();
        if (ph.a > .9f || ph.a < .02f) { region = cv::Rect(); hasTone = false; lm = lm0; lmE = lmE0; } else if (hasTone) for (auto& a : SO) for (auto& o2 : a) if (!o2.empty()) o2 = toned(o2);
    }
    if (region.empty()) { hasTone = false; ph = photometry(V3, O3, lmE); }
    if (hasTone) ph.color = cv::Matx33f::eye();
    else if (!ph.screen && ph.color == cv::Matx33f::eye() && toneFromEdges(V3, O3, lmE, ph.a, tone)) { hasTone = true; for (auto& a : SO) for (auto& o2 : a) if (!o2.empty()) o2 = cv::min(cv::max(applyTone(o2, tone), 0), 255); }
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
    // Harte Schnitte in der Vorlage: Dort zählt jedes einzelne Bild, sonst bleibt das Overlay einen Frame lang stehen
    {
        vector<uchar> cut(K, 0); for (int k = 1; k < K; ++k) { double d = 0; size_t n3 = size_t(o.h) * o.w; const uchar *a = o.d.data() + (k - 1) * n3, *b = a + n3; for (size_t i = 0; i < n3; ++i) d += std::abs(double(a[i]) - double(b[i])); if (d / n3 > 10) cut[k] = 1; }
        for (int t = 0; t < T; ++t) {
            int k = m->index[t]; if (k < 0 || m->gain[t] < .5f) continue; bool near = false; for (int d = -1; d <= 2; ++d) near |= k + d > 0 && k + d < K && cut[k + d]; if (!near) continue; c.check(); Mat fr = sv.get(t); if (fr.empty()) continue;
            Matx23d At = to2(scaleM(w, h, VW, VH) * to3(Mt(t))); Mat dv = detail(gray(resizeTo(fr, Size(w, h))), .8, 3, 8).mul(mk); double e0 = 0, be = 1e18, mx = 0; int bk = k;
            for (int d : {0, -1, 1, -2, 2}) { int x = k + d; if (x < 0 || x >= K) continue; bool cross = !d; for (int q = std::min(k, x) + 1; q <= std::max(k, x); ++q) cross |= cut[q] != 0; if (!cross) continue; Mat o2 = so.get(x); if (o2.empty()) continue; Mat e = detail(gray(warpOverlay(o2, At, Size(w, h), cs.flip)), .8, 3, 8).mul(mk); double ee = double(ph.a) * ph.a * e.dot(e), z = ee - 2 * ph.a * dv.dot(e); mx = std::max(mx, ee); if (!d) e0 = z; if (z < be) { be = z; bk = x; } }
            if (be < e0 - .35 * mx) m->index[t] = bk;
        }
    }
    m->W = VW; m->H = VH; m->OW = OW; m->OH = OH; m->alpha = ph.a; m->screen = ph.screen; m->color = ph.color; m->M = M; m->region = region; m->tone = tone; m->hasTone = hasTone; if (tr.on) { m->moving = true; for (int t = 0; t < T; ++t) m->warps.push_back(Mt(t)); } m->flip = cs.flip; m->adaptive = true; m->timeMix = true; m->kind = "ref-video"; m->source = std::make_shared<FrameSource>(ref, 4);
    vector<float> sl; for (auto& g : ns) sl.push_back(float(g.slope)); m->tempo = medianOf(sl) * fv / fo; c(.97, "Messe Detailverlust durch Kompression …"); probeMix(video, *m); measureBands(video, *m); m->source = m->source->session(false); c(1, "Fertig"); return m;
}

// Standbild als Referenz: dieselbe Kette, nur ohne Zeitachse
std::shared_ptr<Model> alignImage(const string& video, const Mat& img, const Ctx& c) {
    auto iv = probeVideo(video); int VW = iv.w, VH = iv.h, OW = img.cols, OH = img.rows; Mat bgr = img, am; if (img.channels() == 4) { vector<Mat> ch; cv::split(img, ch); ch[3].convertTo(am, CV_32F, 1 / 255.0); ch.pop_back(); cv::merge(ch, bgr); double lo; cv::minMaxLoc(am, &lo); if (lo > 0.99) am.release(); } else if (img.channels() == 1) cv::cvtColor(img, bgr, cv::COLOR_GRAY2BGR);
    Mat og = gray(bgr); if (!am.empty()) { Mat f = f32(og); f = f.mul(am) + 128 * (1 - am); f.convertTo(og, CV_8U); }
    double kk = 192.0 / std::max(VW, VH); Size sz(std::max(16, int(std::lround(VW * kk))), std::max(16, int(std::lround(VH * kk)))); Stack v = readSmall(video, sz, c.sub(0, .25), "Lies Video"); int T = v.T; double k = double(sz.width) / VW;
    auto ids = linspaceIdx(0, T - 1.0, std::min(T, 240)); FStack f = features(v, ids, false); vector<const float*> rows; for (int i = 0; i < f.T; ++i) rows.push_back(f.p(i)); auto med = temporalMedian(rows.data(), f.T, f.n()); FStack V(1, f.h, f.w); V.d.assign(med.begin(), med.end());
    Coarse best; vector<Placement> pl = placements(VW, VH, OW, OH); double base = std::min(double(VW) / OW, double(VH) / OH); size_t nf = pl.size(); for (int i = 0; i < 96; ++i) { double s = base * 4.2 * std::pow(0.1 / 4.2, i / 95.0); pl.push_back({"frei", s, s}); }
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
    { vector<int> tw; for (int t : pick) if (m->index[t] >= 0) tw.push_back(t); uniq(tw); Mat full = warpOverlay(bgr, M, Size(VW, VH), best.flip), cov = m->mask().clone(); FrameSource s3(video); cv::Rect rg = windowFrom(s3, tw, [&](int) { return full; }, cov, VW, VH, c); if (!rg.empty()) { auto m2 = std::make_shared<Model>(); m2->W = VW; m2->H = VH; m2->OW = OW; m2->OH = OH; m2->M = M; m2->flip = m->flip; m2->refMask = m->refMask; m2->region = rg; m2->index = m->index; m2->gain = m->gain; m = m2; } }
    Mat ow = resizeTo(f32(warpOverlay(bgr, M, Size(VW, VH), best.flip)), Size(lw, lh)), lm = resizeTo(m->mask(), Size(lw, lh)) > 0.99; { vector<Mat> q; for (size_t i = 0; i < SV.size(); ++i) if (m->index[tt[i]] >= 0) q.push_back(SV[i]); if (q.size() < 6) throw NotFound("Das Bild ist nur ganz kurz zu sehen."); SV = q; } vector<Mat> O3(SV.size(), ow); Photo ph = photometry(SV, O3, lm);
    m->alpha = ph.a; m->screen = ph.screen; m->color = ph.color; m->adaptive = true; m->kind = "ref-bild"; m->source = std::make_shared<StillSource>(bgr); if (ph.a < .03f) throw NotFound("Das angegebene Bild wurde in diesem Video nicht gefunden.");
    measureBands(video, *m); c(1, "Fertig"); return m;
}
}  // namespace eng
