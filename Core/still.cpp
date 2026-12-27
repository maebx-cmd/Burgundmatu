#include <mutex>
#include "util.hpp"
#include <numeric>
#include "pocketfft_hdronly.h"

namespace eng {
namespace {
// Frames ohne Overlay (Schwarzbilder, davor/danach) aussortieren
vector<int> selectFrames(const RawFrames& F) {
    int T = F.T; vector<int> all(T); std::iota(all.begin(), all.end(), 0); const int mk = 10; if (T < 2 * mk) return all;
    double s = std::min(1.0, 320.0 / std::max(F.H, F.W)); Size sz(std::max(8, int(F.W * s)), std::max(8, int(F.H * s))); size_t n = size_t(sz.width - 1) * (sz.height - 1); FStack g(T, 2, int(n)); vector<char> flat(T);
    cv::parallel_for_({0, T}, [&](const cv::Range& r) { for (int t = r.start; t < r.end; ++t) { Mat y = f32(gray(resizeTo(F.at(t), sz))); cv::Scalar m, sd; cv::meanStdDev(y, m, sd); flat[t] = sd[0] < 3; float *a = g.p(t), *b = a + n; for (int i = 0; i + 1 < sz.height; ++i) for (int j = 0; j + 1 < sz.width; ++j) { float v = y.at<float>(i, j); *a++ = y.at<float>(i, j + 1) - v; *b++ = y.at<float>(i + 1, j) - v; } } });
    vector<char> keep(T); int c = 0; for (int t = 0; t < T; ++t) c += keep[t] = !flat[t]; if (c < mk) std::fill(keep.begin(), keep.end(), 1);
    for (int it = 0; it < 2; ++it) {
        double bs = -1; float bt = 0; vector<float> bsc; bool have = false;
        for (int md = 0; md < 2; ++md) {
            vector<const float*> r; for (int t = 0; t < T; ++t) if (keep[t]) r.push_back(g.p(t)); vector<float> tp; if (!md) tp = temporalMedian(r.data(), int(r.size()), 2 * n); else { tp.assign(2 * n, 0); for (auto p : r) for (size_t i = 0; i < 2 * n; ++i) tp[i] += p[i] / r.size(); }
            vector<float> mag(n); for (size_t i = 0; i < n; ++i) mag[i] = tp[i] * tp[i] + tp[n + i] * tp[n + i]; auto q = mag; float th = quantile(q, .95); double den = 1e-6; for (size_t i = 0; i < n; ++i) if (mag[i] >= th) den += mag[i]; else tp[i] = tp[n + i] = 0;
            vector<float> sc(T); for (int t = 0; t < T; ++t) sc[t] = flat[t] ? 0 : float(dot(g.p(t), tp.data(), 2 * n) / den); auto o = sc; std::sort(o.begin(), o.end()); vector<double> a(T + 1, 0), b(T + 1, 0); for (int i = 0; i < T; ++i) { a[i + 1] = a[i] + o[i]; b[i + 1] = b[i] + double(o[i]) * o[i]; }
            for (int i = mk / 2; i <= T - mk; ++i) { double l = a[i] / i, h = (a[T] - a[i]) / (T - i); if (h <= 0 || l > .25 * h) continue; double vl = b[i] / i - l * l, vh = (b[T] - b[i]) / (T - i) - h * h, sep = (h - l) / (std::sqrt(std::max(0.0, .5 * (vl + vh))) + .05); if (sep > bs) { bs = sep; bt = .5f * (o[i - 1] + o[i]); bsc = sc; have = true; } }
        }
        if (!have || bs < 4) break; vector<char> nw(T); int m = 0; for (int t = 0; t < T; ++t) m += nw[t] = bsc[t] > bt && !flat[t]; if (m < std::max(mk, int(.15 * T))) break; keep = nw;
    }
    vector<int> r; for (int t = 0; t < T; ++t) if (keep[t]) r.push_back(t); return r;
}
Mat sum3(const Mat& m, float f = 1) { Mat o; cv::transform(m, o, cv::Matx13f(f, f, f)); return o; }
double teff(int T) { return std::max(4.0, std::min(double(T), 4 * std::sqrt(double(T)))); }
Mat clip(const Mat& m, double a, double b) { return cv::min(cv::max(m, a), b); }
Mat m3(const Mat& a) { Mat o; cv::merge(vector<Mat>{a, a, a}, o); return o; }
Mat maxc(const Mat& m) { vector<Mat> c; cv::split(m, c); return cv::max(cv::max(c[0], c[1]), c[2]); }
double alphaCap(const Mat& C) { auto a = channelQuantiles(C, .995), b = channelQuantiles(C, .005); return std::clamp(std::max({a[0] - b[0], a[1] - b[1], a[2] - b[2]}) / 250.0, .02, .95); }
double alphaFloor(const Mat& C) { auto a = channelQuantiles(C, .995); return std::clamp(std::max({a[0], a[1], a[2]}) / 255.0, 0.0, .95); }

Mat l0smooth(const Mat& img, double lam, const Ctx& c) {   // Xu et al. 2011
    int h = img.rows, w = img.cols; using C = std::complex<float>; size_t nc = w / 2 + 1, th = std::max(1, cv::getNumThreads()); pocketfft::shape_t sh{size_t(h), size_t(w)}; pocketfft::stride_t sr{ptrdiff_t(w * 4), 4}, sc{ptrdiff_t(nc * 8), 8}; float nf = 1.f / (float(w) * h);
    vector<Mat> S; cv::split(img, S); for (auto& s : S) s = s.clone(); vector<vector<C>> N(3, vector<C>(h * nc)); vector<float> otf(h * nc); for (int y = 0; y < h; ++y) for (size_t x = 0; x < nc; ++x) otf[y * nc + x] = float(4 - 2 * std::cos(2 * M_PI * x / w) - 2 * std::cos(2 * M_PI * y / h)); for (int k = 0; k < 3; ++k) pocketfft::r2c(sh, sr, sc, {0, 1}, true, S[k].ptr<float>(), N[k].data(), 1.f, th);
    vector<Mat> dx(3), dy(3); vector<C> B(h * nc);
    for (double be = 2 * lam; be < 1e5; be *= 2) {
        c.check(); Mat e = Mat::zeros(h, w, CV_32F); for (int k = 0; k < 3; ++k) { dx[k].create(h, w, CV_32F); dy[k].create(h, w, CV_32F); for (int y = 0; y < h; ++y) { const float *p = S[k].ptr<float>(y), *q = S[k].ptr<float>((y + 1) % h); float *a = dx[k].ptr<float>(y), *b = dy[k].ptr<float>(y), *m = e.ptr<float>(y); for (int x = 0; x < w; ++x) { a[x] = p[x + 1 < w ? x + 1 : 0] - p[x]; b[x] = q[x] - p[x]; m[x] += a[x] * a[x] + b[x] * b[x]; } } }
        Mat z = e < lam / be; for (int k = 0; k < 3; ++k) { dx[k].setTo(0, z); dy[k].setTo(0, z); Mat d(h, w, CV_32F); for (int y = 0; y < h; ++y) { const float *a = dx[k].ptr<float>(y), *b = dy[k].ptr<float>(y), *u = dy[k].ptr<float>((y + h - 1) % h); float* o = d.ptr<float>(y); for (int x = 0; x < w; ++x) o[x] = a[x ? x - 1 : w - 1] - a[x] + u[x] - b[x]; } pocketfft::r2c(sh, sr, sc, {0, 1}, true, d.ptr<float>(), B.data(), 1.f, th); float bf = float(be); for (size_t i = 0; i < B.size(); ++i) B[i] = (N[k][i] + bf * B[i]) / (1 + bf * otf[i]); pocketfft::c2r(sh, sc, sr, {0, 1}, false, B.data(), S[k].ptr<float>(), nf, th); }
    }
    Mat o; cv::merge(S, o); return o;
}
Mat blockQ(const Mat& m, int b, double q) { Mat o(m.rows / b, m.cols / b, CV_32F); for (int y = 0; y < o.rows; ++y) for (int x = 0; x < o.cols; ++x) { vector<float> v; for (int i = 0; i < b; ++i) { auto p = m.ptr<float>(y * b + i) + x * b; v.insert(v.end(), p, p + b); } o.at<float>(y, x) = quantile(v, q); } return o; }
Mat envelope(const Mat& up3, const Mat& lo3, double sig, bool uu, bool ul) {
    int b = std::max(8, int(std::lround(std::min(up3.rows, up3.cols) / 40.0))); vector<Mat> U, L, o; cv::split(up3, U); cv::split(lo3, L);
    for (int c = 0; c < 3; ++c) { Mat u = blur(blockQ(U[c], b, .1), 1), d = cv::min(blur(blockQ(L[c], b, .9), 1), u); double r = std::max(2.0, sig / b / 2); auto var = [&](const Mat& a) { Mat e = a - blur(a, r); return Mat(blur(e.mul(e), r) + 1); }; Mat vu = var(u), vd = var(d), w; vector<float> t((float*)vu.datastart, (float*)vu.dataend); double gu = medianOf(t); t.assign((float*)vd.datastart, (float*)vd.dataend); double gd = medianOf(t); if (uu && !ul) w = Mat::ones(u.size(), CV_32F); else if (ul && !uu) w = Mat::zeros(u.size(), CV_32F); else { Mat a = 1 / vu + 1 / gu, e = 1 / vd + 1 / gd; w = a / (a + e); } Mat f = blur(w.mul(u) + (1 - w).mul(d), std::max(1.0, sig / b / 4)); o.push_back(resizeTo(f, up3.size(), cv::INTER_CUBIC)); }
    Mat r; cv::merge(o, r); return r;
}
// ---- Inhalt nur in einem Fenster über dem Foto -------------------------------------------------------------
// Quer zur Fensterkante gilt innen = k*außen + c: k = Deckkraft (Foto außen voll) bzw. 1 (außen schwarz hinterlegt),
// c = (1-Deckkraft)*Inhalt. Damit sind Deckkraft und Grundhelligkeit messbar, ohne die Vorlage zu kennen.
const int KN = 16; inline double kOf(int i) { return i == KN - 1 ? 1.0 : .25 + .05 * i; }
struct Edge { bool ok = false; int pos = 0; double null = 0, w = 1; bool free = true; double sh = 0, rho = 0, io = 0, oo = 0, en = 0; vector<double> cost, frac; double gain(int q) const { return (null - cost[q]) * w; } };
struct Win { cv::Rect r; double k = 1; Edge e[4]; bool any = false; };   // links, rechts, oben, unten
// Kosten je k an der senkrechten Linie x; dir=+1: innen liegt rechts. frac: Anteil der Kantenstücke, die dazu passen
void lineCost(const Mat& M, int x, int dir, int y0, int y1, Edge& E) {
    // Läuft die Zeichnung des Fotos über die Linie weiter? Zusammenhang quer zur Linie gegen den gleich weit entfernten auf derselben Seite
    { int h = y1 - y0; vector<float> P[4]; const int of[4] = {2, 9, -2, -9}; bool okp = true; for (int j = 0; j < 4 && okp; ++j) { int a = dir > 0 ? (of[j] > 0 ? x + of[j] : x + of[j] - 3) : (of[j] > 0 ? x - of[j] - 3 : x - of[j]); if (a < 0 || a + 3 > M.cols) { okp = false; break; } P[j].resize(size_t(h) * 3); for (int c = 0; c < 3; ++c) { vector<float> l(h); for (int y = 0; y < h; ++y) { const float* p = M.ptr<float>(y0 + y) + 3 * a + c; l[y] = (p[0] + p[3] + p[6]) / 3; } int w = std::max(8, h / 30); vector<double> cs(h + 1, 0); for (int y = 0; y < h; ++y) cs[y + 1] = cs[y] + l[y]; for (int y = 0; y < h; ++y) { int u = std::max(0, y - w), v = std::min(h, y + w + 1); P[j][size_t(c) * h + y] = std::clamp(float(l[y] - (cs[v] - cs[u]) / (v - u)), -25.f, 25.f); } } }
      E.rho = 0; E.en = 0; if (okp) { size_t n = P[0].size(); auto D = [&](int a, int b) { return double(dot(P[a].data(), P[b].data(), n)); }; double ii = D(0, 0) + 1e-6, oo = D(2, 2) + 1e-6, s = .5 * (D(0, 1) / std::sqrt(ii * (D(1, 1) + 1e-6)) + D(2, 3) / std::sqrt(oo * (D(3, 3) + 1e-6))); E.io = D(0, 2); E.oo = D(2, 3); E.en = std::sqrt(oo / n); E.rho = s > .15 ? E.io / std::sqrt(ii * oo) / s : 0; } }
    int n = y1 - y0, nb = std::clamp(n / 200, 2, 5); E.pos = x; E.cost.assign(KN, 0); E.frac.assign(KN, 0); E.null = 0; int N = 0, B = 0; auto at = [&](int y, int d, int c) { const float* p = M.ptr<float>(y); double v = 0; for (int i = 2; i < 5; ++i) v += p[3 * (x + (d > 0 ? i : -i - 1)) + c]; return float(v / 3); };
    // Schärfe: Fensterkante springt direkt an der Linie, auf ganzer Länge; Bildkanten tun das nur stückweise
    { int ns = std::clamp(n / 20, 5, 20), hit = 0; auto J = [&](int y, int a, int b) { const float *p = M.ptr<float>(y) + 3 * a, *q = M.ptr<float>(y) + 3 * b; return (std::abs(p[0] - q[0]) + std::abs(p[1] - q[1]) + std::abs(p[2] - q[2])) / 3; }; vector<float> u, v; if (x >= 6 && x + 5 < M.cols) for (int b = 0; b < ns; ++b) { u.clear(); v.clear(); for (int y = y0 + n * b / ns; y < y0 + n * (b + 1) / ns; ++y) { u.push_back(J(y, x + 1, x - 2)); v.push_back(.5f * (J(y, x - 3, x - 6) + J(y, x + 5, x + 2))); } hit += medianOf(u) > 1.5f * medianOf(v) + 1; } E.sh = double(hit) / ns; }
    vector<float> in, out, e; double cm[3];
    for (int b = 0; b < nb; ++b) { int a = y0 + n * b / nb, z = y0 + n * (b + 1) / nb, m = z - a; if (m < 6) continue; in.assign(m * 3, 0); out = in; for (int y = a; y < z; ++y) for (int c = 0; c < 3; ++c) { in[c * m + y - a] = at(y, dir, c); out[c * m + y - a] = at(y, -dir, c); }
        double nl = 0; for (int i = 0; i < 3 * m; ++i) nl += std::min(std::abs(in[i] - out[i]), 25.f); E.null += nl; N += 3 * m; ++B;
        for (int q = 0; q < KN; ++q) { double k = kOf(q), s = 0; for (int c = 0; c < 3; ++c) { e.assign(m, 0); for (int i = 0; i < m; ++i) e[i] = float(in[c * m + i] - k * out[c * m + i]); auto t = e; double md = medianOf(t), top = std::max(0.0, (1 - k) * 255) + (q == KN - 1 ? 200 : 0); cm[c] = std::clamp(md, -1.0, top); for (float v : e) s += std::min(std::abs(v - cm[c]), 25.0); } s += m * 3 * .06 * (std::max({cm[0], cm[1], cm[2]}) - std::min({cm[0], cm[1], cm[2]})); E.cost[q] += s; E.frac[q] += s < .7 * nl || nl < 1.0 * 3 * m; } }
    for (auto& c : E.cost) c /= std::max(1, N); for (auto& c : E.frac) c /= std::max(1, B); E.null /= std::max(1, N);
}
vector<Edge> edgeList(const Mat& M, int dir, int from, int to, int y0, int y1) {   // from..to: mögliche Lagen (Kante liegt vor Spalte pos)
    int mg = std::max(8, M.cols / 28); from = std::max(from, mg); to = std::min(to, M.cols - mg); vector<Edge> r; if (to <= from) return r; r.resize(to - from);
    cv::parallel_for_({from, to}, [&](const cv::Range& g) { for (int x = g.start; x < g.end; ++x) lineCost(M, x, dir, y0, y1, r[x - from]); }); return r;
}
int sharpest(const Mat& M, int p, int y0, int y1) { double sh = -1; int o = p; for (int x = std::max(1, p - 4); x <= std::min(M.cols - 1, p + 4); ++x) { double s = 0; for (int y = y0; y < y1; ++y) for (int c = 0; c < 3; ++c) s += std::min(std::abs(M.at<cv::Vec3f>(y, x)[c] - M.at<cv::Vec3f>(y, x - 1)[c]), 12.f); if (s > sh) { sh = s; o = x; } } return o; }
// bestes Kantenpaar je k; gegenüberliegende Kanten im gleichen Randabstand zählen mehr und dürfen schwächer sein
double bestPair(const vector<Edge>& A, const vector<Edge>& B, int size, int q, bool clear, Edge& a, Edge& b) {
    auto sc = [&](const Edge& e) { return e.gain(q) * e.sh; };
    double bs = 0; a = b = Edge(); for (int s = 0; s < 2; ++s) for (auto& e : s ? B : A) if (e.w >= 1 && e.free && e.null > 1.5 && e.sh >= .8 && e.cost[q] < .6 * e.null && e.rho > .5 && .5 * sc(e) > bs) { bs = .5 * sc(e); a = b = Edge(); (s ? b : a) = e; (s ? b : a).ok = true; }
    for (auto& e : A) if (e.w > 0 && e.sh >= .45 && e.null > .8 && e.cost[q] < .85 * e.null) for (auto& f : B) if (std::abs(e.pos - (size - f.pos)) <= 3 && f.w > 0 && f.sh >= .45 && f.null > .8 && f.cost[q] < .85 * f.null && e.sh + f.sh >= (e.w + f.w < 1.2 && !clear ? 1.35 : 1.15)) { double s = 1.3 * (sc(e) + sc(f)); if (s > bs) { bs = s; a = e; b = f; a.ok = b.ok = true; } }
    return bs;
}
Win findWin(const RawFrames& F, const vector<int>& sel, const Mat& med) {
    int H = F.H, W = F.W, T = int(sel.size()); Win w; w.r = {0, 0, W, H}; Size z(std::max(8, W / 4), std::max(8, H / 4)); vector<Mat> S(T); cv::parallel_for_({0, T}, [&](const cv::Range& r) { for (int t = r.start; t < r.end; ++t) S[t] = f32(resizeTo(F.at(sel[t]), z)); });
    Mat A(z, CV_32F); cv::parallel_for_({0, z.height}, [&](const cv::Range& r) { vector<float> v(T); for (int y = r.start; y < r.end; ++y) for (int x = 0; x < z.width; ++x) { float m = 0; for (int c = 0; c < 3; ++c) { for (int t = 0; t < T; ++t) v[t] = S[t].at<cv::Vec3f>(y, x)[c]; float h = quantile(v, .97); m = std::max(m, h - quantile(v, .03)); } A.at<float>(y, x) = m; } });
    A = blur(A, 1); vector<float> v((float*)A.datastart, (float*)A.dataend); float top = quantile(v, .95), th = std::max(2.5f, .2f * top); bool clear = top > 14; Mat on = A > th; auto range = [&](bool cols, int& a, int& b) { int n = cols ? z.width : z.height; a = n; b = 0; for (int i = 0; i < n; ++i) { Mat l = cols ? on.col(i) : on.row(i); if (cv::countNonZero(l) >= std::max(3.0, .04 * l.total())) { a = std::min(a, i); b = i + 1; } } }; int x0, x1, y0, y1; range(true, x0, x1); range(false, y0, y1); if (x1 - x0 < z.width / 8 || y1 - y0 < z.height / 8) return w;
    double fx = double(W) / z.width, fy = double(H) / z.height; int X0 = int(x0 * fx), X1 = int(x1 * fx), Y0 = int(y0 * fy), Y1 = int(y1 * fy), px = int(3 * fx) + 4, py = int(3 * fy) + 4; Mat tr = med.t();
    auto L = edgeList(med, 1, 0, W * 45 / 100, Y0, Y1), R = edgeList(med, -1, W * 55 / 100, W, Y0, Y1), O = edgeList(tr, 1, 0, H * 45 / 100, X0, X1), U = edgeList(tr, -1, H * 55 / 100, H, X0, X1);
    // Außerhalb darf sich nichts bewegen; bewegt sich der Inhalt bis an die Linie heran, zählt sie mehr
    auto rate = [&](vector<Edge>& l, bool cols, bool low, double f, int lim) { vector<double> m, h; int n = cols ? z.width : z.height; for (int i = 0; i < n; ++i) { Mat q = cols ? A.col(i) : A.row(i); m.push_back(cv::mean(q)[0]); h.push_back(double(cv::countNonZero(cols ? on.col(i) : on.row(i))) / q.total()); } for (auto& e : l) { int p = std::clamp(int(std::lround(e.pos / f)), 1, n - 1), g = std::max(2, n / 60); double o = 0, in = 0, near = 0, far = 0; int co = 0, ci = 0; for (int i = 0; i < n; ++i) { bool out = low ? i < p - 1 : i > p; if (out) { o += m[i]; ++co; } else { in += m[i]; ++ci; } if (low ? i < p - 2 : i > p + 1) far = std::max(far, h[i]); if (low ? (i >= p && i < p + g) : (i < p && i >= p - g)) near = std::max(near, h[i]); } o /= std::max(1, co); in /= std::max(1, ci); e.w = !clear ? .5 : far > .04 || o > .65 * in ? 0 : near > .03 ? 1 : .5; e.free = low ? e.pos <= lim : e.pos >= lim; } };
    rate(L, true, true, fx, X0 + px); rate(R, true, false, fx, X1 - px); rate(O, false, true, fy, Y0 + py); rate(U, false, false, fy, Y1 - py);
    vector<double> sc(KN, 0); double bs = 0; int bq = -1; for (int q = 1; q < KN; ++q) { Edge e[4]; sc[q] = bestPair(L, R, W, q, clear, e[0], e[1]) + bestPair(O, U, H, q, clear, e[2], e[3]); if (sc[q] > bs) { bs = sc[q]; bq = q; for (int i = 0; i < 4; ++i) w.e[i] = e[i]; } }
    if (bq < 0 || bs < 1.2) { for (auto& e : w.e) e.ok = false; return w; } w.any = true; w.k = kOf(bq);
    // Feine Zeichnung und Inhaltskanten drücken k nur nach unten: der größte Wert der guten Kanten gilt
    double kb = 0; for (auto& e : w.e) if (e.ok) { auto& c = e.cost; int q = 1; for (int i = 2; i < KN; ++i) if (c[i] < c[q]) q = i; double k = kOf(q); if (q > 1 && q < KN - 1) { double a = c[q - 1], b = c[q], d = c[q + 1], u = a - 2 * b + d; if (u > 1e-6) k += .05 * std::clamp(.5 * (a - d) / u, -.5, .5); } if (c[q] < .78 * e.null) kb = std::max(kb, k); }
    w.k = kb > .96 ? 1 : kb > 0 ? kb : w.k;
    // Die Deckkraft ist nur messbar, wenn über eine Kante genug Zeichnung des Fotos läuft; sonst lieber kein Fenster als ein falsches
    if (w.k < 1) { bool inf = false; for (auto& e : w.e) inf |= e.ok && e.en > 2.5 && e.rho > .5 && e.sh >= .6; if (!inf || w.k < .36) { for (auto& e : w.e) e.ok = false; w.any = false; return w; } }
    for (int i = 0; i < 4; ++i) if (w.e[i].ok) w.e[i].pos = i < 2 ? sharpest(med, w.e[i].pos, Y0, Y1) : sharpest(tr, w.e[i].pos, X0, X1);
    int a = w.e[0].ok ? w.e[0].pos : 0, b = w.e[1].ok ? w.e[1].pos : W, d = w.e[2].ok ? w.e[2].pos : 0, e = w.e[3].ok ? w.e[3].pos : H; if (b - a < W / 6 || e - d < H / 6) { Win n; n.r = {0, 0, W, H}; return n; } w.r = {a, d, b - a, e - d}; return w;
}
// Grundhelligkeit: an den Kanten ist das Foto innen = k*außen, dazwischen glatt fortsetzen
Mat levelFromEdges(const Mat& Cg, const Mat& med, const Win& w) {
    cv::Rect r = w.r; Mat in = Cg(r); int g = std::max(1, int(std::ceil(std::max(r.width, r.height) / 120.0))), gw = std::max(4, r.width / g), gh = std::max(4, r.height / g); Mat E = Mat::zeros(gh, gw, CV_32FC3), fix = Mat::zeros(gh, gw, CV_8U);
    for (int s = 0; s < 4; ++s) if (w.e[s].ok) { bool v = s < 2; int n = v ? r.height : r.width, m = v ? gh : gw; Mat L(1, n, CV_32FC3); for (int i = 0; i < n; ++i) { cv::Vec3f a(0, 0, 0), b(0, 0, 0); for (int d = 3; d < 7; ++d) { int xi, yi, xo, yo; if (v) { yi = yo = r.y + i; xi = s ? r.x + r.width - 1 - d : r.x + d; xo = s ? r.x + r.width + d : r.x - 1 - d; } else { xi = xo = r.x + i; yi = s == 3 ? r.y + r.height - 1 - d : r.y + d; yo = s == 3 ? r.y + r.height + d : r.y - 1 - d; } xo = std::clamp(xo, 0, med.cols - 1); yo = std::clamp(yo, 0, med.rows - 1); a += Cg.at<cv::Vec3f>(yi, xi) * .25f; b += med.at<cv::Vec3f>(yo, xo) * .25f; } L.at<cv::Vec3f>(0, i) = b * float(w.k) - a; }
        int R = std::max(8, n / 14); for (int i = 0; i < m; ++i) { int c0 = int((i + .5) * n / m); cv::Vec3f o; for (int c = 0; c < 3; ++c) { vector<float> q; for (int j = std::max(0, c0 - R); j <= std::min(n - 1, c0 + R); ++j) q.push_back(L.at<cv::Vec3f>(0, j)[c]); o[c] = medianOf(q); } int y = v ? i : (s == 3 ? gh - 1 : 0), x = v ? (s ? gw - 1 : 0) : i; E.at<cv::Vec3f>(y, x) = fix.at<uchar>(y, x) ? (E.at<cv::Vec3f>(y, x) + o) * .5f : o; fix.at<uchar>(y, x) = 1; } }
    cv::Scalar mn = cv::mean(E, fix); for (int y = 0; y < gh; ++y) for (int x = 0; x < gw; ++x) if (!fix.at<uchar>(y, x)) E.at<cv::Vec3f>(y, x) = cv::Vec3f(float(mn[0]), float(mn[1]), float(mn[2]));
    for (int it = 0; it < 1500; ++it) { float ch = 0; for (int y = 0; y < gh; ++y) for (int x = 0; x < gw; ++x) if (!fix.at<uchar>(y, x)) { cv::Vec3f o = (E.at<cv::Vec3f>(y ? y - 1 : 1, x) + E.at<cv::Vec3f>(y + 1 < gh ? y + 1 : gh - 2, x) + E.at<cv::Vec3f>(y, x ? x - 1 : 1) + E.at<cv::Vec3f>(y, x + 1 < gw ? x + 1 : gw - 2)) * .25f; cv::Vec3f d = (o - E.at<cv::Vec3f>(y, x)) * 1.9f; E.at<cv::Vec3f>(y, x) += d; ch = std::max(ch, std::abs(d[1])); } if (ch < .01f) break; }
    return resizeTo(E, r.size(), cv::INTER_CUBIC);
}
Mat medianImage(const RawFrames& F, const vector<int>& sel) {
    Mat o(F.H, F.W, CV_32FC3); int T = int(sel.size()); cv::parallel_for_({0, F.H}, [&](const cv::Range& r) { vector<const uchar*> p(T); vector<uchar> b(T); for (int y = r.start; y < r.end; ++y) { for (int t = 0; t < T; ++t) p[t] = F.row(sel[t], y); float* q = o.ptr<float>(y); for (int i = 0; i < F.W * 3; ++i) { for (int t = 0; t < T; ++t) b[t] = p[t][i]; std::nth_element(b.begin(), b.begin() + T / 2, b.end()); q[i] = b[T / 2]; } } }); return o;
}
}  // namespace

// Welche Clips tragen wirklich dasselbe Bild? Verglichen wird die Zeichnung, die über den ganzen Clip stehen bleibt
static vector<vector<string>> sameStill(const vector<string>& vs, const Ctx& c) {
    int n = int(vs.size()); if (n < 2) return {vs}; vector<Mat> D(n), R(n);
    for (int i = 0; i < n; ++i) { auto q = probeVideo(vs[i]); double k = 200.0 / std::max(q.w, q.h); Size z(std::max(16, int(std::lround(q.w * k))), std::max(16, int(std::lround(q.h * k)))); auto ids = linspaceIdx(0, std::max(0, q.frames - 1), 24); uniq(ids); RawFrames F(int(ids.size()) + 1, z.height, z.width); auto rd = openReader(vs[i]); Mat fr; int t = 0; size_t j = 0; while (j < ids.size() && rd->grab()) { c.check(); if (t++ != ids[j]) continue; ++j; if (!rd->retrieve(fr)) break; F.add(resizeTo(fr, z)); } if (F.T < 3) continue; vector<int> sel(F.T); std::iota(sel.begin(), sel.end(), 0); Mat y = gray(medianImage(F, sel)); D[i] = detail(y); R[i] = y - blur(y, 3); c(double(i + 1) / n, "Vergleiche die Clips …"); }
    vector<int> g(n); std::iota(g.begin(), g.end(), 0); for (int i = 0; i < n; ++i) for (int j = 0; j < i; ++j) if (!D[i].empty() && D[i].size() == D[j].size()) { double ni = cv::norm(D[i]) + 1e-6, nj = cv::norm(D[j]) + 1e-6, r = D[i].dot(D[j]) / (ni * nj), x = R[i].dot(R[j]), q = x > 0 ? std::sqrt(R[i].dot(R[i]) / (R[j].dot(R[j]) + 1e-6)) : 99; q = std::max(q, 1 / std::max(q, 1e-3)); if (r > .55 && q < 1.32) {   // gleiche Zeichnung und gleiche Stärke
                 int a = g[i], b = g[j]; for (int& x : g) if (x == a) x = b; } }
    vector<vector<string>> o; for (int k = 0; k < n; ++k) { vector<string> m; for (int i = 0; i < n; ++i) if (g[i] == k) m.push_back(vs[i]); if (!m.empty()) o.push_back(m); } return o;
}

std::shared_ptr<Model> estimateStill(const vector<string>& vids, int nF, const Ctx& c) {
    vector<VideoInfo> inf; int tot = 0; for (auto& v : vids) { inf.push_back(probeVideo(v)); tot += std::max(1, inf.back().frames); } int W = inf[0].w, H = inf[0].h; RawFrames F(nF + 8 * int(vids.size()) + 8, H, W); int dn = 0; bool calm = false; for (int pass = 0; pass < 2 && F.T < 10; ++pass) { F.T = 0; dn = 0; calm = pass > 0;
    for (size_t i = 0; i < vids.size(); ++i) { int n = std::max(8, int(std::lround(double(nF) * inf[i].frames / tot))); auto ids = linspaceIdx(0, std::max(0, inf[i].frames - 1), int(n * 1.3)); uniq(ids); auto rd = openReader(vids[i]); Mat fr, last; int t = 0, tk = 0; size_t k = 0; while (k < ids.size() && tk < n && rd->grab()) { if (t++ != ids[k]) { ++dn; continue; } ++k; if (++dn % 20 == 0) c.check(); if (!rd->retrieve(fr)) break; c(std::min(.44, .45 * dn / tot), "Lies Frames …"); Mat s = f32(resizeTo(fr, Size(64, 36))); if (!last.empty() && cv::norm(s, last, cv::NORM_L1) / (64 * 36 * 3) < (pass ? 0 : 2)) continue; last = s; F.add(fr); ++tk; } } }
    if (F.T < 10) throw NotFound("Zu wenige unterschiedliche Frames gefunden.");
    c(.46, "Prüfe, wo das Overlay zu sehen ist …"); auto sel = selectFrames(F); int T = int(sel.size()); c.check(); Mat med = medianImage(F, sel); Win win = findWin(F, sel, med); c.check(); c(.5, "Trenne Overlay-Kanten von Bildinhalt …"); Mat gx, gy, sx, sy, lo, hi; robustGrad([&](int t, int y) { return F.row(sel[t], y); }, T, H, W, gx, gy, sx, sy, &lo, &hi); c.check(); c(.8, "Setze Overlay zusammen …");
    double te = teff(T); Mat e2 = blur(sum3(gx.mul(gx) + gy.mul(gy)), .7), se = sum3(sx.mul(sx) + sy.mul(sy)) * (1.2533 * 1.2533 / te) + .5, snr; cv::sqrt(e2 / blur(se, 1.5), snr); Mat strong; cv::dilate(snr > 8, strong, Mat::ones(7, 7, CV_8U)); double tex = cv::countNonZero((snr > 2) & ~strong) / double(H * W); auto m = std::make_shared<Model>(); m->W = m->OW = W; m->H = m->OH = H; double a; Mat C;
    if (tex <= .04) {                                 // Cartoon: Flächen + Konturen
        m->kind = "cartoon"; shrinkGradients(gx, gy, sx, sy, T, 3.5f); Mat Cg = poisson3(gx, gy), dx, dy, fr; cv::Sobel(Cg, dx, CV_32F, 1, 0); cv::Sobel(Cg, dy, CV_32F, 0, 1); int rd = std::max(4, int(std::lround(std::min(H, W) / 100.0))); cv::dilate(maxc(cv::abs(dx) + cv::abs(dy)) > 3, fr, Mat::ones(2 * rd + 1, 2 * rd + 1, CV_8U)); fr = fr == 0; if (cv::countNonZero(fr) < .15 * H * W) fr.setTo(255);
        Mat L = blur(lo - Cg, 1.5), U = blur(hi - Cg, 1.5); double ql[3], qh[3], rm = 0; for (int k = 0; k < 3; ++k) { vector<float> p, q; for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) if (fr.at<uchar>(y, x)) { p.push_back(L.at<cv::Vec3f>(y, x)[k]); q.push_back(U.at<cv::Vec3f>(y, x)[k]); } ql[k] = quantile(p, .01); qh[k] = quantile(q, .99); rm = std::max(rm, qh[k] - ql[k]); }
        a = std::clamp(1 - rm / 255, 0.0, .95); double cap = alphaCap(Cg); if (a > cap + .1) a = cap; cv::Scalar k; for (int j = 0; j < 3; ++j) { double f = std::pow(std::clamp((qh[j] - ql[j]) / std::max(rm, 1e-6), 0.0, 1.0), 4), w = .5 * f + .75 * (1 - f); k[j] = w * ql[j] + (1 - w) * (qh[j] - (1 - a) * 255); } C = Cg + k; double fl = alphaFloor(C); if (fl > a + .02) a = fl; c(.92, "Glätte Overlay-Flächen …"); C = l0smooth(C, 3 * .0015 * 255 * 255 * .25, c);
    } else {
        m->kind = "foto"; Mat eg = blur(gx.mul(gx) + gy.mul(gy), .7), s2 = blur((sx.mul(sx) + sy.mul(sy)) * (1.2533 * 1.2533 / te) + cv::Scalar::all(.25), 1), w = eg / (eg + s2); Mat Cg = poisson3(gx.mul(w), gy.mul(w)), sp = hi - lo; Mat ss = blur(maxc(sp), std::max(3.0, W / 200.0)); vector<float> v((float*)ss.datastart, (float*)ss.dataend); a = std::clamp(1 - quantile(v, .98) / 250.0, 0.0, .95); if (calm && a > .75) a = .75 + .5 * (a - .75); else if (a > .88) a = .88 + .3 * (a - .88);   // kleine Schwankung heißt meist ruhiger Inhalt, nicht volle Deckkraft
        double sig = std::max(8.0, W / 6.0);
        auto build = [&](double al) { double om = 1 - al; Mat D = 0.5 * (lo + hi) - cv::Scalar::all(.5 * om * (8 + 247)) - Cg, f = clip(sp / std::max(om * 250, 1.0), 0, 1); f = f.mul(f); f = f.mul(f); Mat wd = blurBig(f.mul(D), sig), ww = blurBig(f, sig); cv::Scalar nu = cv::sum(f.mul(D)), de = cv::sum(f), gl; for (int j = 0; j < 3; ++j) gl[j] = nu[j] / std::max(de[j], 1e-6); Mat lam = clip(ww / .05, 0, 1), loc = wd / cv::max(ww, 1e-6), G(H, W, CV_32FC3, gl); Mat Cw = Cg + lam.mul(loc) + (cv::Scalar::all(1) - lam).mul(G); Mat x = (lo - Cw) / om, y = (hi - Cw) / om; vector<float> p((float*)x.datastart, (float*)x.dataend), q((float*)y.datastart, (float*)y.dataend); bool uu = quantile(p, .1) < 25, ul = quantile(q, .9) > 230; if (!uu && !ul) return Cw; return Mat(Cg + envelope(lo - Cg, hi - cv::Scalar::all(om * 255) - Cg, sig, uu, ul)); };
        C = build(a); for (int i = 0; i < 3; ++i) { double cap = alphaCap(C); if (cap >= a - .1) break; a = cap; C = build(a); } for (int i = 0; i < 3; ++i) { double fl = alphaFloor(C); if (fl <= a + .02) break; a = fl; C = build(a); }
    }
    if (win.any) {                                   // Deckkraft und Grundhelligkeit aus der Fensterkante
        m->kind = "foto"; Mat g3 = gx, h3 = gy, eg = blur(gx.mul(gx) + gy.mul(gy), .7), s2 = blur((sx.mul(sx) + sy.mul(sy)) * (1.2533 * 1.2533 / te) + cv::Scalar::all(.25), 1), wt = eg / (eg + s2); Mat Cg = poisson3(gx.mul(wt), gy.mul(wt)); Mat sp = hi - lo, ss = blur(maxc(sp)(win.r), 3); vector<float> v; for (int y = 0; y < ss.rows; ++y) v.insert(v.end(), ss.ptr<float>(y), ss.ptr<float>(y) + ss.cols); double mx = 1 - quantile(v, .98) / 262.0;
        a = win.k < 1 ? std::min(win.k, mx + .03) : std::min(mx, .75 + .4 * std::max(0.0, mx - .75)); a = std::clamp(a, .05, .93); Win w2 = win; if (win.k < 1) w2.k = a;
        Mat Ci = Cg(win.r) + levelFromEdges(Cg, med, w2), l = lo(win.r), u = hi(win.r) - cv::Scalar::all((1 - a) * 255); for (int i = 0; i < 4; ++i) { Mat over = cv::max(Ci - l, 0), under = cv::max(u - Ci, 0); Ci = Ci - blurBig(over, 30) * 1.3 + blurBig(under, 30) * 1.3; } C = win.k < 1 ? Mat(med * a) : med.clone(); Ci.copyTo(C(win.r)); m->region = win.r;
    }
    C = cv::max(C, 0); bool soft = a > .6 && (win.any || calm); C = cv::min(C, soft ? 250.0 : a * 255); if (soft) for (int i = 0; i < 2; ++i) C -= blur(Mat(cv::max(Mat(C - lo - cv::Scalar::all(2)), 0)), 2.5) * 1.2; else C = cv::min(C, Mat(lo + cv::Scalar::all(2))); m->C = C; m->alpha = float(a); if (soft || win.any || calm) m->base = cv::min(cv::max(Mat(blurBig(med - C, std::max(4.0, W / 40.0)) / (1 - a)), 0), 255);
    { vector<Mat> fr; auto ix = linspaceIdx(0, T - 1.0, 24); uniq(ix); for (int i : ix) fr.push_back(F.at(sel[i])); measureNoise(fr, *m); }
    c(1, "Fertig"); return m;
}

// Je Clip: Abschnitte ohne Overlay (davor/danach) unverändert lassen
static std::shared_ptr<Model> gateStill(const string& v, const std::shared_ptr<Model>& m0, const Ctx& c) {
    auto m = std::make_shared<Model>(*m0); double k = 128.0 / std::max(m->W, m->H); Size sz(std::max(16, int(std::lround(m->W * k))), std::max(16, int(std::lround(m->H * k))));
    Stack s = readSmall(v, sz, c, "Prüfe Anfang und Ende"); Mat o = detail(gray(resizeTo(m->C, sz))); vector<float> g(s.T); double oo = std::max(o.dot(o), 1e-6);
    cv::parallel_for_({0, s.T}, [&](const cv::Range& r) { for (int t = r.start; t < r.end; ++t) g[t] = float(detail(s.at(t)).dot(o) / oo); });
    auto q = g; double hi = quantile(q, .8); auto f = medianFilter(g, 25); m->gain.assign(s.T, 1); if (hi < .05) return m;
    // Nur bei klarer Zweiteilung (Overlay-Kanten ganz weg) eingreifen
    for (int i = 0; i < s.T;) { bool off = f[i] < .3 * hi; int j = i; double mx = 0; while (j < s.T && (f[j] < .3 * hi) == off) { mx += f[j]; ++j; } if (off && j - i >= 25 && mx / (j - i) < .15 * hi) for (int t = i; t < j; ++t) m->gain[t] = 0; i = j; }
    return m;
}

Result analyse(const vector<string>& vids, const string& ref, bool refImg, const Mat& img, Kind kind, bool joint, const Ctx& c) {
    Result r; int n = int(vids.size());
    if (!ref.empty() || refImg) {
        for (int i = 0; i < n; ++i) try { auto s = c.sub(double(i) / n, (i + 1.0) / n, n > 1 ? "[" + std::to_string(i + 1) + "/" + std::to_string(n) + "] " : ""); r.models[vids[i]] = refImg ? alignImage(vids[i], img, s) : alignVideo(vids[i], ref, s); } catch (NotFound& e) { r.errors[vids[i]] = e.what(); } return r;
    }
    std::map<string, vector<string>> gr; for (auto& v : vids) { auto q = probeVideo(v); gr[joint ? std::to_string(q.w) + "x" + std::to_string(q.h) : v].push_back(v); } int gi = 0, G = int(gr.size());
    for (auto& [key, vs] : gr) {
        auto b = c.sub(double(gi) / G, (gi + 1.0) / G); ++gi; double half = 0; std::map<string, float> notes; vector<string> rest = vs;
        try { if (kind != Kind::Still) { half = .6; blind(vs, kind, b.sub(0, half), r, notes); rest.clear(); for (auto& v : vs) if (!r.models.count(v)) rest.push_back(v); } if (rest.empty()) continue; auto one = [&](const vector<string>& w, const Ctx& p) {
                try { auto m = estimateStill(w, 120, p); if (w.size() > 1 && !m->region.empty()) { for (size_t i = 0; i < w.size(); ++i) try { auto q = estimateStill({w[i]}, 120, p); r.models[w[i]] = gateStill(w[i], q, p.sub(1, 1)); } catch (NotFound& e) { r.errors[w[i]] = e.what(); } return; }   // Fenster liegt je Clip woanders
                    for (auto& v : w) { auto it = notes.find(v); auto q = gateStill(v, m, p.sub(1, 1)); if (it != notes.end() && it->second > .085f && it->second < .45f) q->unsure = true; r.models[v] = q; } } catch (NotFound& e) { for (auto& v : w) r.errors[v] = e.what(); } };
            auto gs = sameStill(rest, b.sub(half, half + .05 * (1 - half))); double p0 = half + .05 * (1 - half); for (size_t i = 0; i < gs.size(); ++i) one(gs[i], b.sub(p0 + (1 - p0) * i / gs.size(), p0 + (1 - p0) * (i + 1) / gs.size())); } catch (NotFound& e) { for (auto& v : rest) if (!r.models.count(v)) r.errors[v] = e.what(); }
    }
    return r;
}
}  // namespace eng
