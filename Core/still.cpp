#include <mutex>
#include "util.hpp"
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
}  // namespace

std::shared_ptr<Model> estimateStill(const vector<string>& vids, int nF, const Ctx& c) {
    vector<VideoInfo> inf; int tot = 0; for (auto& v : vids) { inf.push_back(probeVideo(v)); tot += std::max(1, inf.back().frames); } int W = inf[0].w, H = inf[0].h; RawFrames F(nF + 8 * int(vids.size()) + 8, H, W); int dn = 0;
    for (size_t i = 0; i < vids.size(); ++i) { int n = std::max(8, int(std::lround(double(nF) * inf[i].frames / tot))); auto ids = linspaceIdx(0, std::max(0, inf[i].frames - 1), int(n * 1.3)); uniq(ids); auto rd = openReader(vids[i]); Mat fr, last; int t = 0, tk = 0; size_t k = 0; while (k < ids.size() && tk < n && rd->grab()) { if (t++ != ids[k]) { ++dn; continue; } ++k; if (++dn % 20 == 0) c.check(); if (!rd->retrieve(fr)) break; c(std::min(.44, .45 * dn / tot), "Lies Frames …"); Mat s = f32(resizeTo(fr, Size(64, 36))); if (!last.empty() && cv::norm(s, last, cv::NORM_L1) / (64 * 36 * 3) < 2) continue; last = s; F.add(fr); ++tk; } }
    if (F.T < 10) throw NotFound("Zu wenige unterschiedliche Frames gefunden.");
    c(.46, "Prüfe, wo das Overlay zu sehen ist …"); auto sel = selectFrames(F); int T = int(sel.size()); c.check(); c(.5, "Trenne Overlay-Kanten von Bildinhalt …"); Mat gx, gy, sx, sy, lo, hi; robustGrad([&](int t, int y) { return F.row(sel[t], y); }, T, H, W, gx, gy, sx, sy, &lo, &hi); c.check(); c(.8, "Setze Overlay zusammen …");
    double te = teff(T); Mat e2 = blur(sum3(gx.mul(gx) + gy.mul(gy)), .7), se = sum3(sx.mul(sx) + sy.mul(sy)) * (1.2533 * 1.2533 / te) + .5, snr; cv::sqrt(e2 / blur(se, 1.5), snr); Mat strong; cv::dilate(snr > 8, strong, Mat::ones(7, 7, CV_8U)); double tex = cv::countNonZero((snr > 2) & ~strong) / double(H * W); auto m = std::make_shared<Model>(); m->W = m->OW = W; m->H = m->OH = H; double a; Mat C;
    if (tex <= .04) {                                 // Cartoon: Flächen + Konturen
        m->kind = "cartoon"; shrinkGradients(gx, gy, sx, sy, T, 3.5f); Mat Cg = poisson3(gx, gy), dx, dy, fr; cv::Sobel(Cg, dx, CV_32F, 1, 0); cv::Sobel(Cg, dy, CV_32F, 0, 1); int rd = std::max(4, int(std::lround(std::min(H, W) / 100.0))); cv::dilate(maxc(cv::abs(dx) + cv::abs(dy)) > 3, fr, Mat::ones(2 * rd + 1, 2 * rd + 1, CV_8U)); fr = fr == 0; if (cv::countNonZero(fr) < .15 * H * W) fr.setTo(255);
        Mat L = blur(lo - Cg, 1.5), U = blur(hi - Cg, 1.5); double ql[3], qh[3], rm = 0; for (int k = 0; k < 3; ++k) { vector<float> p, q; for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) if (fr.at<uchar>(y, x)) { p.push_back(L.at<cv::Vec3f>(y, x)[k]); q.push_back(U.at<cv::Vec3f>(y, x)[k]); } ql[k] = quantile(p, .01); qh[k] = quantile(q, .99); rm = std::max(rm, qh[k] - ql[k]); }
        a = std::clamp(1 - rm / 255, 0.0, .95); double cap = alphaCap(Cg); if (a > cap + .1) a = cap; cv::Scalar k; for (int j = 0; j < 3; ++j) { double f = std::pow(std::clamp((qh[j] - ql[j]) / std::max(rm, 1e-6), 0.0, 1.0), 4), w = .5 * f + .75 * (1 - f); k[j] = w * ql[j] + (1 - w) * (qh[j] - (1 - a) * 255); } C = Cg + k; double fl = alphaFloor(C); if (fl > a + .02) a = fl; c(.92, "Glätte Overlay-Flächen …"); C = l0smooth(C, 3 * .0015 * 255 * 255 * .25, c);
    } else {
        m->kind = "foto"; Mat eg = blur(gx.mul(gx) + gy.mul(gy), .7), s2 = blur((sx.mul(sx) + sy.mul(sy)) * (1.2533 * 1.2533 / te) + cv::Scalar::all(.25), 1), w = eg / (eg + s2); Mat Cg = poisson3(gx.mul(w), gy.mul(w)), sp = hi - lo; Mat ss = blur(maxc(sp), std::max(3.0, W / 200.0)); vector<float> v((float*)ss.datastart, (float*)ss.dataend); a = std::clamp(1 - quantile(v, .98) / 250.0, 0.0, .95); double sig = std::max(8.0, W / 6.0);
        auto build = [&](double al) { double om = 1 - al; Mat D = 0.5 * (lo + hi) - cv::Scalar::all(.5 * om * (8 + 247)) - Cg, f = clip(sp / std::max(om * 250, 1.0), 0, 1); f = f.mul(f); f = f.mul(f); Mat wd = blurBig(f.mul(D), sig), ww = blurBig(f, sig); cv::Scalar nu = cv::sum(f.mul(D)), de = cv::sum(f), gl; for (int j = 0; j < 3; ++j) gl[j] = nu[j] / std::max(de[j], 1e-6); Mat lam = clip(ww / .05, 0, 1), loc = wd / cv::max(ww, 1e-6), G(H, W, CV_32FC3, gl); Mat Cw = Cg + lam.mul(loc) + (cv::Scalar::all(1) - lam).mul(G); Mat x = (lo - Cw) / om, y = (hi - Cw) / om; vector<float> p((float*)x.datastart, (float*)x.dataend), q((float*)y.datastart, (float*)y.dataend); bool uu = quantile(p, .1) < 25, ul = quantile(q, .9) > 230; if (!uu && !ul) return Cw; return Mat(Cg + envelope(lo - Cg, hi - cv::Scalar::all(om * 255) - Cg, sig, uu, ul)); };
        C = build(a); for (int i = 0; i < 3; ++i) { double cap = alphaCap(C); if (cap >= a - .1) break; a = cap; C = build(a); } for (int i = 0; i < 3; ++i) { double fl = alphaFloor(C); if (fl <= a + .02) break; a = fl; C = build(a); }
    }
    C = cv::max(C, 0); C = cv::min(C, a * 255); C = cv::min(C, Mat(lo + cv::Scalar::all(2))); m->C = C; m->alpha = float(a); c(1, "Fertig"); return m;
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
        try { if (kind != Kind::Still) { half = .6; blind(vs, kind, b.sub(0, half), r, notes); rest.clear(); for (auto& v : vs) if (!r.models.count(v)) rest.push_back(v); } if (rest.empty()) continue; auto m = estimateStill(rest, 120, b.sub(half, 1)); for (auto& v : rest) { auto it = notes.find(v); if (it != notes.end() && it->second > .085f && it->second < .45f) m->unsure = true; } for (auto& v : rest) r.models[v] = gateStill(v, m, b.sub(1, 1)); } catch (NotFound& e) { for (auto& v : rest) if (!r.models.count(v)) r.errors[v] = e.what(); }
    }
    return r;
}
}  // namespace eng
