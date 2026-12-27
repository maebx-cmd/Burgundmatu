#include <mutex>
#include "util.hpp"
#include "pocketfft_hdronly.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

namespace eng {
std::function<std::unique_ptr<Reader>(const string&)> openReader;
std::function<VideoInfo(const string&)> probeVideo;
string tempDir = "/tmp";

Mat resizeTo(const Mat& a, Size s, int inter) {
    if (a.size() == s) return a.clone();
    Mat o; cv::resize(a, o, s, 0, 0, inter); return o;
}
Mat blurBig(const Mat& a, double s) {
    int f = std::clamp(int(s / 5), 1, 16);
    while (f > 1 && std::min(a.rows, a.cols) / f < 24) --f;
    if (f <= 1) return blur(a, s);
    Mat d = resizeTo(a, Size(std::max(1, a.cols / f), std::max(1, a.rows / f)));
    return resizeTo(blur(d, s / f), a.size(), cv::INTER_LINEAR);
}
Mat gray(const Mat& a) { if (a.channels() == 1) return a; Mat o; cv::cvtColor(a, o, cv::COLOR_BGR2GRAY); return o; }
Mat f32(const Mat& a) { if (a.depth() == CV_32F) return a; Mat o; a.convertTo(o, CV_32F); return o; }

float quantile(vector<float>& v, double q) {
    if (v.empty()) return 0;
    double x = q * (v.size() - 1);
    size_t k = size_t(x); double fr = x - k;
    std::nth_element(v.begin(), v.begin() + k, v.end());
    float a = v[k];
    if (fr < 1e-9 || k + 1 >= v.size()) return a;
    float b = *std::min_element(v.begin() + k + 1, v.end());
    return float(a + (b - a) * fr);
}
vector<int> linspaceIdx(double a, double b, int n) {
    vector<int> r; if (n <= 0) return r;
    for (int i = 0; i < n; ++i) r.push_back(int(n == 1 ? a : a + (b - a) * i / (n - 1) + 1e-9));
    return r;
}
void uniq(vector<int>& v) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); }
vector<float> medianFilter(const vector<float>& v, int width) {
    int n = int(v.size()), r = width / 2; vector<float> o(n), b;
    for (int i = 0; i < n; ++i) {
        b.clear();
        for (int k = -r; k <= r; ++k) b.push_back(v[std::clamp(i + k, 0, n - 1)]);
        std::nth_element(b.begin(), b.begin() + b.size() / 2, b.end());
        o[i] = b[b.size() / 2];
    }
    return o;
}

Stack readSmall(const string& path, Size sz, const Ctx& c, const string& label) {
    int n = std::max(1, probeVideo(path).frames);
    auto rd = openReader(path);
    Stack s; s.w = sz.width; s.h = sz.height;
    Mat fr;
    while (rd->grab()) {
        if (!rd->retrieve(fr)) break;
        Mat g = gray(resizeTo(fr, sz));
        s.d.insert(s.d.end(), g.datastart, g.dataend);
        if (++s.T % 30 == 0) { c.check(); c(std::min(1.0, double(s.T) / n), label + " … " + std::to_string(s.T) + "/" + std::to_string(n)); }
    }
    if (!s.T) throw std::runtime_error("Video nicht lesbar.");
    return s;
}

Mat detail(const Mat& img, double s1, double s2, double norm, float eps) {
    Mat f = f32(img), d = blur(f, s1) - blur(f, s2);
    Mat e = blur(d.mul(d), norm) + eps;
    cv::sqrt(e, e);
    return d / e;
}
FStack features(const Stack& s, const vector<int>& ids, bool center) {
    FStack f(int(ids.size()), s.h, s.w);
    cv::parallel_for_({0, f.T}, [&](const cv::Range& r) { for (int i = r.start; i < r.end; ++i) detail(s.at(ids[i])).copyTo(f.at(i)); });
    if (center && f.T > 3) {
        vector<double> m(f.n(), 0);
        for (int i = 0; i < f.T; ++i) { auto p = f.p(i); for (size_t k = 0; k < f.n(); ++k) m[k] += p[k]; }
        for (int i = 0; i < f.T; ++i) { auto p = f.p(i); for (size_t k = 0; k < f.n(); ++k) p[k] -= float(m[k] / f.T); }
    }
    return f;
}
vector<float> temporalMedian(const float* const* rows, int T, size_t n) {
    vector<float> o(n);
    cv::parallel_for_({0, int(n)}, [&](const cv::Range& r) {
        vector<float> b(T);
        for (int k = r.start; k < r.end; ++k) { b.resize(T); for (int t = 0; t < T; ++t) b[t] = rows[t][k]; o[k] = medianOf(b); }
    });
    return o;
}

float dot(const float* a, const float* b, size_t n) {
#ifdef __APPLE__
    float r; vDSP_dotpr(a, 1, b, 1, &r, n); return r;
#else
    float s[8] = {0}; size_t i = 0;
    for (; i + 8 <= n; i += 8) for (int k = 0; k < 8; ++k) s[k] += a[i + k] * b[i + k];
    float r = 0; for (float x : s) r += x;
    for (; i < n; ++i) r += a[i] * b[i];
    return r;
#endif
}
void gram(const vector<const float*>& A, const vector<const float*>& B, size_t n, vector<float>& S) {
    int na = int(A.size()), nb = int(B.size());
    S.assign(size_t(na) * nb, 0.f);
    const size_t blk = 1024;
    cv::parallel_for_({0, (na + 7) / 8}, [&](const cv::Range& r) {
        for (int g = r.start; g < r.end; ++g) {
            int a0 = g * 8, a1 = std::min(na, a0 + 8);
            for (size_t k = 0; k < n; k += blk)
                for (int j = 0; j < nb; ++j)
                    for (int i = a0; i < a1; ++i) S[size_t(i) * nb + j] += dot(A[i] + k, B[j] + k, std::min(blk, n - k));
        }
    });
}

Mat FrameSource::get(int i) {
    if (i < 0) return {};
    for (auto& c : cache) if (c.first == i) return c.second;
    if (!rd || i < pos) { rd = openReader(path); pos = 0; }
    if (fast && i - pos > 60 && rd->seek(i)) pos = i;
    while (pos < i) { if (!rd->grab()) return {}; ++pos; }
    Mat m;
    if (!rd->grab()) return {};
    ++pos;
    if (!rd->retrieve(m)) return {};
    m = m.clone();
    cache.emplace_back(i, m);
    while (int(cache.size()) > ncache) cache.erase(cache.begin());
    return m;
}

static std::atomic<int> tmpN{0};
static string tmpName(const char* e) { return tempDir + "/z" + std::to_string(getpid()) + "_" + std::to_string(++tmpN) + e; }
TempFile::TempFile() : path(tmpName(".tmp")) {
    f = fopen(path.c_str(), "w+b");
    if (!f) throw std::runtime_error("Kein Platz für Zwischendateien.");
    unlink(path.c_str());                           // verschwindet von selbst beim Schließen
}
TempFile::~TempFile() { if (f) fclose(f); }
void Store::put(std::pair<int, int> k, const vector<uchar>& b, float lo, float hi) {
    std::lock_guard<std::mutex> g(tf->mx);
    fseeko(tf->f, end, SEEK_SET);
    if (fwrite(b.data(), 1, b.size(), tf->f) != b.size()) throw std::runtime_error("Zu wenig freier Speicherplatz.");
    d[k] = {end, b.size(), lo, hi}; end += (long long)b.size();
}
void Store::addJpg(std::pair<int, int> k, const Mat& m, int q) {
    vector<uchar> b;
    cv::imencode(".jpg", m, b, {cv::IMWRITE_JPEG_QUALITY, q, cv::IMWRITE_JPEG_SAMPLING_FACTOR, cv::IMWRITE_JPEG_SAMPLING_FACTOR_444});
    put(k, b);
}
void Store::addPng(std::pair<int, int> k, const Mat& m) { vector<uchar> b; cv::imencode(".png", m, b, {cv::IMWRITE_PNG_COMPRESSION, 1}); put(k, b); }
Mat Store::get(std::pair<int, int> k) const {
    auto it = d.find(k); if (it == d.end()) return {};
    vector<uchar> b(it->second.n);
    { std::lock_guard<std::mutex> g(tf->mx); fseeko(tf->f, it->second.o, SEEK_SET); if (fread(b.data(), 1, b.size(), tf->f) != b.size()) return {}; }
    return cv::imdecode(b, cv::IMREAD_COLOR);
}
void Store::addFloat(int k, const Mat& C) {
    double lo, hi; cv::minMaxLoc(C.reshape(1), &lo, &hi);
    double sc = 255 / std::max(hi - lo, 1e-3);
    Mat u; C.convertTo(u, CV_8U, sc, -lo * sc);
    vector<uchar> b; cv::imencode(".png", u, b, {cv::IMWRITE_PNG_COMPRESSION, 1});
    put({k, 0}, b, float(lo), float(hi));
}
Mat Store::getFloat(int k) const {
    auto& e = d.at({k, 0}); Mat f; get({k, 0}).convertTo(f, CV_32F, std::max(double(e.hi - e.lo), 1e-3) / 255, e.lo); return f;
}
Mat StoreSource::get(int i) {
    if (i < 0 || i >= int(keys.size())) return {};
    if (i != last) { img = st->get({keys[i], 0}); last = i; }
    return img;
}

RawFrames::RawFrames(int maxT, int h, int w) : H(h), W(w), cap(size_t(maxT) * h * w * 3), path(tmpName(".raw")) {
    fd = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0 || ftruncate(fd, off_t(cap)) != 0) throw std::runtime_error("Zu wenig freier Speicherplatz.");
    unlink(path.c_str());
    p = (uchar*)mmap(nullptr, cap, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { p = nullptr; throw std::runtime_error("Zu wenig Speicher."); }
}
RawFrames::~RawFrames() { if (p) munmap(p, cap); if (fd >= 0) close(fd); }
void RawFrames::add(const Mat& m) {
    size_t n = size_t(H) * W * 3;
    if ((T + 1) * n > cap) return;
    m.copyTo(at(T)); ++T;
}

Matx33d to3(const Matx23d& a) { return {a(0, 0), a(0, 1), a(0, 2), a(1, 0), a(1, 1), a(1, 2), 0, 0, 1}; }
Matx23d to2(const Matx33d& a) { return {a(0, 0), a(0, 1), a(0, 2), a(1, 0), a(1, 1), a(1, 2)}; }
Mat warpOverlay(const Mat& o0, const Matx23d& M, Size size, bool flip) {
    Mat o = o0;
    if (flip) cv::flip(o0, o, 1);
    double s = std::sqrt(std::abs(M(0, 0) * M(1, 1) - M(0, 1) * M(1, 0)));
    if (s < 0.75) o = blur(o, 0.45 * std::sqrt(1 / (s * s) - 1));
    if (cv::norm(M - Matx23d(1, 0, 0, 0, 1, 0), cv::NORM_INF) < 1e-6 && o.size() == size) return o;
    Mat r; cv::warpAffine(o, r, M, size, cv::INTER_LINEAR, cv::BORDER_REPLICATE); return r;
}
Mat overlayMask(int OW, int OH, const Matx23d& M, Size size) {
    Mat Mi; cv::invertAffineTransform(Mat(M), Mi);
    double a = Mi.at<double>(0, 0), b = Mi.at<double>(0, 1), c = Mi.at<double>(0, 2), d = Mi.at<double>(1, 0), e = Mi.at<double>(1, 1), f = Mi.at<double>(1, 2);
    double su = 1 / std::hypot(a, b), sv = 1 / std::hypot(d, e);
    Mat m(size, CV_32F);
    for (int y = 0; y < size.height; ++y) {
        float* p = m.ptr<float>(y);
        for (int x = 0; x < size.width; ++x) {
            double u = a * x + b * y + c, v = d * x + e * y + f;
            double k = std::min(std::min(u + 0.5, OW - 0.5 - u) * su, std::min(v + 0.5, OH - 0.5 - v) * sv);
            p[x] = float(std::clamp(k + 0.5, 0.0, 1.0));
        }
    }
    return m;
}
vector<Placement> placements(double W, double H, double w, double h) {
    double sx = W / w, sy = H / h; vector<Placement> r{{"gestreckt", sx, sy}};
    if (std::abs(sx / sy - 1) > 0.02) { r.push_back({"eingepasst", std::min(sx, sy), std::min(sx, sy)}); r.push_back({"gefüllt", std::max(sx, sy), std::max(sx, sy)}); }
    return r;
}
double cornerDiff(const Matx23d& a, const Matx23d& b, double OW, double OH) {
    double r = 0; Matx23d d = a - b;
    for (double x : {0.0, OW - 1}) for (double y : {0.0, OH - 1})
        for (int k = 0; k < 2; ++k) r = std::max(r, std::abs(d(k, 0) * x + d(k, 1) * y + d(k, 2)));
    return r;
}

// --- Poisson -------------------------------------------------------------
Mat poisson(const Mat& gx, const Mat& gy) {
    int h = gx.rows, w = gx.cols;
    vector<double> div(size_t(h) * w);
    cv::parallel_for_({0, h}, [&](const cv::Range& r) {
        for (int y = r.start; y < r.end; ++y) {
            const float *a = gx.ptr<float>(y), *b = gy.ptr<float>(y), *bu = y ? gy.ptr<float>(y - 1) : nullptr;
            double* d = &div[size_t(y) * w];
            for (int x = 0; x < w; ++x) {
                double v = a[x] - (x ? a[x - 1] : 0) + b[x] - (bu ? bu[x] : 0);
                if (x == w - 1) v -= a[x];
                if (y == h - 1) v -= b[x];
                d[x] = v;
            }
        }
    });
    pocketfft::shape_t sh{size_t(h), size_t(w)}, ax{0, 1};
    pocketfft::stride_t st{ptrdiff_t(w * sizeof(double)), sizeof(double)};
    size_t nt = std::max(1, cv::getNumThreads());
    pocketfft::dct(sh, st, st, ax, 2, div.data(), div.data(), 1.0, true, nt);
    vector<double> cx(w), cy(h);
    for (int x = 0; x < w; ++x) cx[x] = 2 * std::cos(M_PI * x / w) - 2;
    for (int y = 0; y < h; ++y) cy[y] = 2 * std::cos(M_PI * y / h) - 2;
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) { double q = cx[x] + cy[y]; div[size_t(y) * w + x] = (x || y) ? div[size_t(y) * w + x] / q : 0; }
    pocketfft::dct(sh, st, st, ax, 3, div.data(), div.data(), 1.0, true, nt);
    double nrm = 1.0;                                // ortho=true, Skalierung getrennt (wie scipy)
    nrm = 1.0 / std::sqrt(4.0 * h * w); nrm *= nrm;
    Mat o(h, w, CV_32F);
    for (int y = 0; y < h; ++y) { float* p = o.ptr<float>(y); for (int x = 0; x < w; ++x) p[x] = float(div[size_t(y) * w + x] * nrm); }
    return o;
}
Mat poisson3(const Mat& gx, const Mat& gy) {
    vector<Mat> a, b, o(3); cv::split(gx, a); cv::split(gy, b);
    for (int c = 0; c < 3; ++c) o[c] = poisson(a[c], b[c]);
    Mat r; cv::merge(o, r); return r;
}

void robustGrad(const std::function<const uchar*(int, int)>& row, int T, int H, int W, Mat& mx, Mat& my, Mat& sx, Mat& sy, Mat* lo, Mat* hi) {
    for (Mat* m : {&mx, &my, &sx, &sy}) *m = Mat::zeros(H, W, CV_32FC3);
    if (lo) { lo->create(H, W, CV_32FC3); hi->create(H, W, CV_32FC3); }
    int k25 = int(0.25 * (T - 1)), k50 = (T - 1) / 2, k75 = int(std::nearbyint(0.75 * (T - 1)));
    cv::parallel_for_({0, H}, [&](const cv::Range& r) {
        vector<const uchar*> p(T), q(T); vector<short> b(T); vector<float> f(T);
        auto stat = [&](float& med, float& sig) {
            std::nth_element(b.begin(), b.begin() + k50, b.end()); med = b[k50];
            std::nth_element(b.begin(), b.begin() + k25, b.begin() + k50 + 1);
            short a = b[k25];
            std::nth_element(b.begin() + k50, b.begin() + k75, b.end());
            sig = (b[k75] - a) / 1.349f;
        };
        for (int y = r.start; y < r.end; ++y) {
            for (int t = 0; t < T; ++t) { p[t] = row(t, y); q[t] = y + 1 < H ? row(t, y + 1) : nullptr; }
            float *ax = mx.ptr<float>(y), *ay = my.ptr<float>(y), *bx = sx.ptr<float>(y), *by = sy.ptr<float>(y);
            for (int i = 0; i < W * 3; ++i) {
                if (i < (W - 1) * 3) { for (int t = 0; t < T; ++t) b[t] = short(p[t][i + 3] - p[t][i]); stat(ax[i], bx[i]); }
                if (y + 1 < H) { for (int t = 0; t < T; ++t) b[t] = short(q[t][i] - p[t][i]); stat(ay[i], by[i]); }
                if (lo) {
                    for (int t = 0; t < T; ++t) f[t] = p[t][i];
                    lo->ptr<float>(y)[i] = quantile(f, 0.02); hi->ptr<float>(y)[i] = quantile(f, 0.98);
                }
            }
        }
    });
}

static Mat sum3(const Mat& m) { Mat o; cv::transform(m, o, cv::Matx13f(1, 1, 1)); return o; }
void shrinkGradients(Mat& gx, Mat& gy, const Mat& sx, const Mat& sy, int T, float k) {
    if (k <= 0) return;
    double te = std::max(4.0, std::min(double(T), 4.0 * std::sqrt(double(T))));
    Mat se2 = sum3(sx.mul(sx) + sy.mul(sy)) * (1.2533 * 1.2533 / te) + 0.5;
    Mat e2 = blur(sum3(gx.mul(gx) + gy.mul(gy)), 0.7), thr = blur(se2, 1.5) * (k * k);
    Mat w = 1.0 - thr / cv::max(e2, 1e-6); w = cv::min(cv::max(w, 0), 1);
    Mat zone; cv::dilate(w > 0.5, zone, cv::getStructuringElement(cv::MORPH_ELLIPSE, Size(5, 5)));
    zone.convertTo(zone, CV_32F, 1 / 255.0);
    w = cv::min(cv::max(w, blur(zone, 0.6)), 1);
    Mat w3; cv::merge(vector<Mat>{w, w, w}, w3);
    gx = gx.mul(w3); gy = gy.mul(w3);
}

double robustSlope(const vector<float>& x, const vector<float>& y, double fl, double g) {
    size_t n = x.size(); if (!n) return 0;
    if (std::isnan(g)) { double a = 0, b = 0; for (size_t i = 0; i < n; ++i) { a += double(x[i]) * y[i]; b += double(x[i]) * x[i]; } g = a / std::max(b, 1e-9); }
    vector<float> r;
    size_t st = std::max<size_t>(1, n / 60000);      // Streuung reicht aus einer Stichprobe
    for (int it = 0; it < 25; ++it) {
        r.clear(); for (size_t i = 0; i < n; i += st) r.push_back(std::abs(float(y[i] - g * x[i])));
        double s = medianOf(r) + fl, a = 0, b = 0;
        for (size_t i = 0; i < n; ++i) { double e = (y[i] - g * x[i]) / s, w = x[i] / (1 + e * e); a += w * y[i]; b += w * x[i]; }
        g = a / std::max(b, 1e-9);
    }
    return g;
}

vector<Mat> bands(const Mat& img, Mat& low) {
    vector<Mat> o; Mat g = img;
    for (int i = 0; i < 4; ++i) { Mat d, u; cv::pyrDown(g, d); cv::pyrUp(d, u, g.size()); o.push_back(g - u); g = d; }
    low = g; return o;
}
vector<float> channelQuantiles(const Mat& m, double q) {
    vector<float> r;
    for (int c = 0; c < 3; ++c) {
        vector<float> v; v.reserve(m.total());
        for (int y = 0; y < m.rows; ++y) { auto p = m.ptr<cv::Vec3f>(y); for (int x = 0; x < m.cols; ++x) v.push_back(p[x][c]); }
        r.push_back(quantile(v, q));
    }
    return r;
}

// --------------------------------------------------------------------------
// Modell anwenden
// --------------------------------------------------------------------------
Mat edgeBand(const Mat& C) {
    Mat dx, dy; cv::Sobel(C, dx, CV_32F, 1, 0); cv::Sobel(C, dy, CV_32F, 0, 1);
    Mat g = cv::abs(dx) + cv::abs(dy); vector<Mat> ch; cv::split(g, ch);
    Mat m = cv::max(cv::max(ch[0], ch[1]), ch[2]) > 6;
    int r = std::max(2, int(std::lround(std::min(C.rows, C.cols) / 250.0)));
    cv::dilate(m, m, Mat::ones(2 * r + 1, 2 * r + 1, CV_8U));
    m.convertTo(m, CV_32F, 1 / 255.0);
    return blur(m, 1.5);
}
static Mat denoiseF(const Mat& f, const Mat& band, double meanA, float dn) {
    double sc = 6 + 14 * dn / (1 - meanA);
    Mat soft, strong; cv::bilateralFilter(f, soft, 5, sc, 2); cv::bilateralFilter(soft, strong, 5, sc * 2.5, 2);
    float mix = std::min(1.f, dn * 1.5f); Mat o(f.size(), CV_32FC3);
    cv::parallel_for_({0, f.rows}, [&](const cv::Range& r) {
        for (int y = r.start; y < r.end; ++y) {
            const float *a = f.ptr<float>(y), *b = soft.ptr<float>(y), *c = strong.ptr<float>(y), *k = band.ptr<float>(y); float* p = o.ptr<float>(y);
            for (int x = 0; x < f.cols; ++x) for (int j = 0; j < 3; ++j) { int i = 3 * x + j; p[i] = a[i] + mix * ((b[i] - a[i]) * (1 - k[x]) + (c[i] - a[i]) * k[x]); }
        }
    });
    return o;
}
// Buntes Rauschen: Farbe ist im Video nur halb aufgelöst und stark komprimiert, beim Zurückrechnen wird
// das zu farbigen Flecken. Die Farbanteile werden an den Helligkeitskanten entlang geglättet.
static Mat denoiseColor(const Mat& f, float dn) {
    int W = f.cols, H = f.rows; Mat y; cv::cvtColor(f, y, cv::COLOR_BGR2YCrCb); vector<Mat> ch; cv::split(y, ch); Size hs(std::max(1, W / 2), std::max(1, H / 2)); int r = std::max(2, int(std::lround(std::min(W, H) / 190.0))); Size k(2 * r + 1, 2 * r + 1);
    Mat G = resizeTo(ch[0], hs), mg, vg; cv::boxFilter(G, mg, -1, k); cv::boxFilter(G.mul(G), vg, -1, k); vg -= mg.mul(mg); vg += 60.0 * std::max(.1f, dn * 2);
    for (int c : {1, 2}) { Mat p = resizeTo(ch[c], hs), mp, a, b; cv::boxFilter(p, mp, -1, k); cv::boxFilter(G.mul(p), a, -1, k); a = (a - mg.mul(mp)) / vg; b = mp - a.mul(mg); cv::boxFilter(a, a, -1, k); cv::boxFilter(b, b, -1, k); a = resizeTo(a, f.size(), cv::INTER_LINEAR); b = resizeTo(b, f.size(), cv::INTER_LINEAR); float m = std::min(1.f, dn * 2.f); ch[c] = ch[c] * (1 - m) + (a.mul(ch[0]) + b) * m; }
    cv::merge(ch, y); Mat o; cv::cvtColor(y, o, cv::COLOR_YCrCb2BGR); return o;
}
Mat applyTone(const Mat& o, const Tone& t) {
    Mat r(o.size(), CV_32FC3);
    cv::parallel_for_({0, o.rows}, [&](const cv::Range& g) { for (int y = g.start; y < g.end; ++y) { const float* p = o.ptr<float>(y); float* q = r.ptr<float>(y); for (int x = 0; x < o.cols; ++x, p += 3, q += 3) { float l = .114f * p[0] + .587f * p[1] + .299f * p[2]; for (int c = 0; c < 3; ++c) { float v = p[c], n = v / 255; q[c] = t(c, 0) * v + t(c, 1) * v * n + t(c, 2) * v * n * n + t(c, 3) * l + t(c, 4); } } } });
    return r;
}

std::shared_ptr<Model> Model::session(bool fast) const {
    auto m = std::make_shared<Model>(*this);
    if (source) m->source = source->session(fast);
    return m;
}
Mat Model::mask() {
    if (mask_.empty()) {
        mask_ = overlayMask(OW, OH, M, Size(W, H));
        if (!refMask.empty()) { Mat a; cv::warpAffine(refMask, a, M, Size(W, H), cv::INTER_LINEAR, cv::BORDER_REPLICATE); mask_ = mask_.mul(a); }
        if (!region.empty()) { Mat r = Mat::zeros(H, W, CV_32F); mask_(region).copyTo(r(region)); mask_ = r; }
    }
    return mask_;
}
const vector<Mat>& Model::inner() {
    if (inner_.empty()) {
        Mat m = mask(); double lo; cv::minMaxLoc(m, &lo);
        Mat b; cv::erode(m > 0.99, b, Mat::ones(5, 5, CV_8U), {-1, -1}, 1, cv::BORDER_CONSTANT, cv::Scalar(255));
        for (int i = 0; i < 4; ++i) {
            Mat f; b.convertTo(f, CV_32F, 1 / 255.0); inner_.push_back(lo > 0.99 ? Mat() : f);
            Mat n = resizeTo(b, Size((b.cols + 1) / 2, (b.rows + 1) / 2), cv::INTER_NEAREST);
            cv::erode(n, b, Mat::ones(3, 3, CV_8U), {-1, -1}, 1, cv::BORDER_CONSTANT, cv::Scalar(255));
        }
    }
    return inner_;
}
Mat Model::maskAt(int i) {
    if (!moving || i < 0 || i >= int(warps.size())) return mask();
    Mat m = overlayMask(OW, OH, warps[i], Size(W, H));
    if (!region.empty()) { Mat r = Mat::zeros(H, W, CV_32F); m(region).copyTo(r(region)); m = r; }
    return m;
}
Mat Model::overlayAt(int i, int off) {
    if (!C.empty()) return cv::min(cv::max(Mat(C / std::max(alpha, 0.02f)), 0), 255);
    if (i < 0 || i >= int(index.size()) || index[i] < 0 || gain[i] <= 0.004f) return {};
    Mat o = source->get(index[i] + off);
    if (o.empty()) return {};
    o = f32(warpOverlay(o, warps.empty() ? M : warps[i], Size(W, H), flip));
    if (cv::norm(color - cv::Matx33f::eye(), cv::NORM_INF) > 1e-4) { Mat t; cv::transform(o, t, color); o = cv::min(cv::max(t, 0), 255); }
    if (hasTone) o = cv::min(cv::max(applyTone(o, tone), 0), 255);
    return o;
}
Mat Model::overlayImage(int i) {
    Mat o = overlayAt(i), r;
    if (o.empty()) return Mat::zeros(H, W, CV_8UC3);
    if (C.empty()) { Mat m = mask(), m3; cv::merge(vector<Mat>{m, m, m}, m3); o = o.mul(m3); }
    o.convertTo(r, CV_8U); return r;
}
Mat Model::adapt(const Mat& frame, const Mat& o, float a) {
    // Helligkeit und Farbe getrennt: 4:2:0 und Kompression schwächen Farbdetails viel stärker ab
    Mat yo, yv; cv::cvtColor(o, yo, cv::COLOR_BGR2YCrCb); cv::cvtColor(f32(frame), yv, cv::COLOR_BGR2YCrCb); vector<Mat> co, cv_; cv::split(yo, co); cv::split(yv, cv_); auto& in = inner(); const double sg[4] = {8, 7, 6, 5};
    Mat scr; if (screen) { Mat f0 = 255 - (255 - cv_[0]) / cv::max(1 - co[0] * (a / 255), 0.05); scr = cv::min(cv::max(1 - blur(f0, 6) / 255, 0), 1); }
    for (int c = 0; c < 3; ++c) {
        Mat low, d2; auto bo = bands(co[c], low), bv = bands(cv_[c], d2); Mat res = low;
        for (int l = 3; l >= 0; --l) {
            double g0 = c ? bandC[l] : band[l]; Mat up; cv::pyrUp(res, up, bo[l].size());
            if (c && l == 0) { res = up + bo[l] * g0; continue; }        // feinste Farbstufe ist im Video nicht messbar
            Mat x = bo[l] * a, y = bv[l]; if (screen) x = x.mul(resizeTo(scr, x.size())); if (!in[l].empty()) { x = x.mul(in[l]); y = y.mul(in[l]); }
            double s = sg[l]; Mat soo = blur(x.mul(x), s) + 1e-3, soy = blur(x.mul(y), s), e = y - x * g0, rv = blur(e.mul(e), s) + 0.05; double kp = 4 * M_PI * s * s / 5, prior = 1 / std::pow(0.35 * g0 + 0.05, 2);
            cv::parallel_for_({0, up.rows}, [&](const cv::Range& r) { for (int yy = r.start; yy < r.end; ++yy) { float* u = up.ptr<float>(yy); const float *b = bo[l].ptr<float>(yy), *p = soo.ptr<float>(yy), *q = soy.ptr<float>(yy), *v = rv.ptr<float>(yy); for (int xx = 0; xx < up.cols; ++xx) { double pr = p[xx] * kp / v[xx]; u[xx] += b[xx] * float(std::clamp((q[xx] / p[xx] * pr + g0 * prior) / (pr + prior), 0.0, 1.15)); } } });
            res = up;
        }
        co[c] = res;
    }
    Mat m, r; cv::merge(co, m); cv::cvtColor(m, r, cv::COLOR_YCrCb2BGR); return cv::min(cv::max(r, 0), 255);
}
// Schnittprogramme blenden beim Umrechnen der Bildrate Nachbarbilder ineinander, und die Zuordnung kann um ein
// Bild danebenliegen: Anteile von Vor-, Haupt- und Folgebild je Videobild messen.
static Mat mixTime(const Mat& frame, const Mat o[3], const Mat& mask, int W, int H) {
    double k = std::min(1.0, 480.0 / std::max(W, H)); Size s(int(W * k), int(H * k)); Mat mk = resizeTo(mask, s), dv = detail(gray(resizeTo(frame, s))), d[3]; Mat w = mk > .98; w.convertTo(w, CV_32F, 1 / 255.0); dv = dv.mul(w);
    Mat sd = f32(gray(resizeTo(frame, s))); sd = (blur(sd, .7) - blur(sd, 2.5)).mul(w); for (int i = 0; i < 3; ++i) { Mat g = f32(gray(resizeTo(o[i], s))); d[i] = (blur(g, .7) - blur(g, 2.5)).mul(w); }
    Mat ds = d[1] - d[0], de = d[2] - d[1]; double n1 = ds.dot(ds), n2 = de.dot(de), nn = d[1].dot(d[1]); if (std::max(n1, n2) < 2e-3 * nn || nn < 1) return o[1];       // steht still: egal
    // robuste Gewichte gegen Inhaltskanten
    Matx33d A = Matx33d::zeros(); cv::Vec3d b(0, 0, 0), x(0, 0, 0); Mat r = sd - d[1] * .4; double g = sd.dot(d[1]) / nn; if (g <= .02) return o[1];
    for (int it = 0; it < 6; ++it) { r = it ? Mat(sd - d[0] * x[0] - d[1] * x[1] - d[2] * x[2]) : Mat(sd - d[1] * g); double sc = std::sqrt(r.dot(r) / r.total()) * .7 + .2; Mat q = 1 / (1 + r.mul(r) / (sc * sc)); for (int i = 0; i < 3; ++i) { Mat t = q.mul(d[i]); for (int j = i; j < 3; ++j) A(i, j) = A(j, i) = t.dot(d[j]); b[i] = t.dot(sd); } double lam = .02 * A(1, 1) + 1e-6; Matx33d R = A; for (int i = 0; i < 3; ++i) R(i, i) += lam; cv::Vec3d y = R.inv() * (b + cv::Vec3d(0, lam * g, 0)); for (int i = 0; i < 3; ++i) x[i] = std::max(0.0, y[i]); }
    double t = x[0] + x[1] + x[2]; if (t < .3 * g) return o[1]; for (int i = 0; i < 3; ++i) x[i] = x[i] / t < .06 ? 0 : x[i]; t = x[0] + x[1] + x[2]; if (x[1] / t > .94) return o[1]; return Mat(o[0] * (x[0] / t) + o[1] * (x[1] / t) + o[2] * (x[2] / t));
}
// Rauschdämpfung für kräftige Standbilder: Was nach dem Abziehen je Stufe nicht stärker schwankt als das gemessene
// Kompressionsrauschen, ist kein Bildinhalt und darf nicht mitverstärkt werden.
void measureNoise(const vector<Mat>& fr, Model& m) {
    int T = int(fr.size()); if (T < 5) return; const double sg[4] = {5, 4, 3, 2.5}; vector<vector<Mat>> E(8, vector<Mat>(T));
    cv::parallel_for_({0, T}, [&](const cv::Range& g) { for (int t = g.start; t < g.end; ++t) { Mat y; cv::cvtColor(Mat(f32(fr[t]) - m.C), y, cv::COLOR_BGR2YCrCb); vector<Mat> c; cv::split(y, c); Mat low; auto a = bands(c[0], low), b = bands(c[1], low), d = bands(c[2], low); for (int l = 0; l < 4; ++l) { Size hs(std::max(1, a[l].cols / 2), std::max(1, a[l].rows / 2)); E[l][t] = resizeTo(blur(a[l].mul(a[l]), sg[l]), hs); E[4 + l][t] = resizeTo(blur((b[l].mul(b[l]) + d[l].mul(d[l])) * .5, sg[l]), hs); } } });
    m.noise.assign(8, Mat()); cv::parallel_for_({0, 8}, [&](const cv::Range& g) { for (int k = g.start; k < g.end; ++k) { Mat o(E[k][0].size(), CV_32F); vector<float> v(T); for (int y = 0; y < o.rows; ++y) for (int x = 0; x < o.cols; ++x) { for (int t = 0; t < T; ++t) v[t] = E[k][t].at<float>(y, x); o.at<float>(y, x) = quantile(v, .3); } m.noise[k] = blur(o, 1.5); vector<float> q((float*)o.datastart, (float*)o.dataend); m.noise[k] = cv::min(m.noise[k], std::min(1.2f * quantile(q, .15), 2.f)); /* höchstens so viel wie in den ruhigsten Bereichen, sonst ginge Inhalt verloren */ } });
}
static Mat wiener(const Mat& d, const vector<Mat>& noise, float dn) {   // d: Differenz vor dem Verstärken
    Mat y; cv::cvtColor(d, y, cv::COLOR_BGR2YCrCb); vector<Mat> c; cv::split(y, c); const double sg[4] = {2.5, 2, 1.6, 1.3};
    for (int k = 0; k < 3; ++k) { Mat low; auto b = bands(c[k], low); Mat r = low; for (int l = 3; l >= 0; --l) { Mat up; cv::pyrUp(r, up, b[l].size()); Mat e = blur(b[l].mul(b[l]), sg[l]), n = resizeTo(noise[(k ? 4 : 0) + l], b[l].size(), cv::INTER_LINEAR); float be = dn * (k ? 6.f : 4.f); for (int i = 0; i < up.rows; ++i) { float *u = up.ptr<float>(i); const float *p = b[l].ptr<float>(i), *q = e.ptr<float>(i), *z = n.ptr<float>(i); for (int x = 0; x < up.cols; ++x) u[x] += p[x] * std::max(0.f, 1 - be * z[x] / (q[x] + 1e-4f)); } r = up; } c[k] = r; }
    cv::merge(c, y); Mat o; cv::cvtColor(y, o, cv::COLOR_YCrCb2BGR); return o;
}
Mat Model::remove(const Mat& frame, int i, float aSet, float strength, float dn) {
    Mat f = f32(frame), out(frame.size(), CV_32FC3), r8;
    if (!C.empty()) {
        if (i >= 0 && i < int(gain.size()) && gain[i] <= 0) return frame.clone();
        float a = std::min(aSet >= 0 ? aSet : alpha, 0.97f);
        Mat d = f - C * strength; if (!base.empty() && std::abs(a - alpha) > 1e-3f) d -= base * (a - alpha);   // Helligkeit des Inhalts beibehalten
        if (!noise.empty() && dn > 0) { float w = dn * std::clamp((1 / (1 - a) - 2) / 3, 0.f, 1.f); if (w > .01f) d = wiener(d, noise, w); }
        d.convertTo(out, CV_32F, 1 / (1 - a));
        if (dn > 0) { if (edge_.empty()) edge_ = edgeBand(C); out = denoiseF(out, edge_, a, dn); }
        out.convertTo(r8, CV_8U); if (!region.empty()) { Mat z = Mat::zeros(r8.size(), r8.type()); r8(region).copyTo(z(region)); r8 = z; } return r8;
    }
    Mat o = overlayAt(i);
    if (o.empty()) return frame.clone();
    if (timeMix) { Mat n[3] = {overlayAt(i, -1), o, overlayAt(i, 1)}; for (int q : {0, 2}) if (n[q].empty()) n[q] = o; o = mixTime(frame, n, maskAt(i), W, H); }
    float a = alpha * gain[i];
    if (adaptive && std::min(W, H) >= 64) o = adapt(frame, o, a);
    float rel = aSet >= 0 && alpha > 0 ? aSet / alpha : 1.f;
    Mat m = maskAt(i), CC(o.size(), CV_32FC3); vector<double> sums(frame.rows, 0);
    cv::parallel_for_({0, frame.rows}, [&](const cv::Range& r) {
        for (int y = r.start; y < r.end; ++y) {
            const float *op = o.ptr<float>(y), *mp = m.ptr<float>(y), *fp = f.ptr<float>(y); float *p = out.ptr<float>(y), *cp = CC.ptr<float>(y);
            for (int x = 0; x < frame.cols; ++x) {
                float am = a * mp[x], ad = std::min(am * rel, 0.97f);
                float qm = 0;
                for (int j = 0; j < 3; ++j) {
                    int k = 3 * x + j; cp[k] = op[k] * am;
                    if (!screen) p[k] = (fp[k] - strength * cp[k]) / (1 - ad);
                    else { float q = strength * cp[k] * rel / 255; qm += q / 3; p[k] = 255 - (255 - fp[k]) / std::max(1 - q, 0.05f); }
                }
                sums[y] += screen ? std::min(qm, 0.95f) : ad;
            }
        }
    });
    if (dn > 0) {
        double mean = std::accumulate(sums.begin(), sums.end(), 0.0) / (region.empty() ? double(W) * H : double(region.area()));
        Mat d = denoiseColor(denoiseF(out, edgeBand(CC), mean, dn), dn);
        f.copyTo(d, m <= 0);
        out = d;
    }
    out.convertTo(r8, CV_8U);
    if (!region.empty()) { Mat z = Mat::zeros(r8.size(), r8.type()); r8(region).copyTo(z(region)); r8 = z; }  // außerhalb liegt kein Inhalt
    return r8;
}

string Model::describe() const {
    char b[256]; string d;
    snprintf(b, sizeof b, "Deckkraft %.0f %%", alpha * 100); d = b;
    if (kind == "ref-video") {
        string z;
        for (size_t i = 0; i < sections.size() && i < 3; ++i) {
            snprintf(b, sizeof b, "%s%.1f–%.1f s ← Overlay ab %.1f s", i ? "; " : "", sections[i].v0, sections[i].v1, sections[i].o0); z += b;
        }
        if (sections.size() > 3) d += ", " + std::to_string(sections.size()) + " Abschnitte";
        if (flip) d += ", gespiegelt";
        if (std::abs(tempo - 1) > 0.02) { snprintf(b, sizeof b, ", Tempo %.2f×", tempo); d += b; }
        if (screen) d += ", Negativ multiplizieren";
        if (moving) d += ", bewegt/zoomt";
        if (hasTone) d += ", Farbfilter ausgeglichen";
        if (!region.empty()) d += ", Inhalt nur im Fenster " + std::to_string(region.width) + "×" + std::to_string(region.height);
        return "Overlay-Video gefunden: " + z + " (" + d + ")";
    }
    if (kind == "ref-bild") return "Overlay-Bild gefunden (" + d + (flip ? ", gespiegelt" : "") + (screen ? ", Negativ multiplizieren" : "") + (region.empty() ? "" : ", Inhalt nur im Fenster " + std::to_string(region.width) + "×" + std::to_string(region.height)) + ")";
    if (kind == "schleife") { snprintf(b, sizeof b, "Schleife erkannt: %.2f s, %.0f Durchläufe (", loopS, loops); return b + d + ")"; }
    if (kind == "gemeinsam") { snprintf(b, sizeof b, "Gleiches Overlay in %d Clips erkannt, deckt %.0f %% dieses Clips ab (", clips, coverage * 100); return b + d + ")"; }
    if (kind == "ebenen") return "Nur Näherung: keine Wiederholung gefunden, stehende Teile werden abgeschwächt (" + d + ")";
    string t = "Standbild erkannt (" + string(kind == "foto" ? "Foto" : "Cartoon") + ", " + d + (region.empty() ? "" : ", Inhalt nur im Fenster " + std::to_string(region.width) + "×" + std::to_string(region.height)) + ")";
    if (!unsure && alpha > .8f) t += " – sehr deckend, ohne Overlay-Datei bleibt nur ein grobes Bild.";
    if (unsure) t += " – unsicher. Bewegt sich das Overlay, „Video“ wählen oder die Overlay-Datei angeben.";
    return t;
}

// Zeitmischung kostet drei Overlaybilder je Frame – nur einschalten, wenn sie in diesem Clip wirklich vorkommt
void probeMix(const string& video, Model& m) {
    vector<int> on; for (size_t i = 0; i < m.index.size(); ++i) if (m.index[i] > 0 && m.gain[i] > 0.95f) on.push_back(int(i)); m.timeMix = false; if (on.size() < 8) return;
    FrameSource src(video); m.source = m.source->session(false); int n = 0, hit = 0; auto ids = linspaceIdx(on.size() * .03, on.size() * .97, 24); uniq(ids);
    for (int k : ids) { int t = on[k]; Mat fr = src.get(t), a = m.overlayAt(t, -1), b = m.overlayAt(t), c = m.overlayAt(t, 1); if (fr.empty() || a.empty() || b.empty() || c.empty()) continue; Mat o[3] = {a, b, c}, r = mixTime(fr, o, m.maskAt(t), m.W, m.H); ++n; hit += r.data != b.data; }
    m.timeMix = n && hit >= .6 * n;
}
void measureBands(const string& video, Model& m) {
    vector<int> on; for (size_t i = 0; i < m.index.size(); ++i) if (m.index[i] >= 0 && m.gain[i] > 0.95f) on.push_back(int(i));
    if (on.size() < 4) return;
    FrameSource src(video); vector<float> X[2][4], Y[2][4]; Mat mk = m.mask() > 0.99; cv::RNG rng(1);
    for (int k : linspaceIdx(0, on.size() - 1.0, 14)) {
        int t = on[k]; Mat fr = src.get(t), o = m.overlayAt(t); if (fr.empty() || o.empty()) continue; Mat yv, yo; cv::cvtColor(f32(fr), yv, cv::COLOR_BGR2YCrCb); cv::cvtColor(o, yo, cv::COLOR_BGR2YCrCb); vector<Mat> cv_, co; cv::split(yv, cv_); cv::split(yo, co); Mat scr;
        if (m.screen) { Mat f0 = 255 - (255 - cv_[0]) / cv::max(1 - co[0] * (m.alpha / 255), 0.05); scr = cv::min(cv::max(1 - blur(f0, 6) / 255, 0), 1); }
        for (int c = 0; c < 3; ++c) { Mat x = co[c] * m.alpha, l1, l2; if (m.screen) x = x.mul(scr); auto a = bands(x, l1), b = bands(cv_[c], l2);
            for (int l = 0; l < 4; ++l) { Mat mm = resizeTo(mk, a[l].size(), cv::INTER_NEAREST); int n = std::min<int>(20000, int(a[l].total())); for (int i = 0; i < n; ++i) { int y = rng.uniform(0, mm.rows), xx = rng.uniform(0, mm.cols); if (mm.at<uchar>(y, xx)) { X[c > 0][l].push_back(a[l].at<float>(y, xx)); Y[c > 0][l].push_back(b[l].at<float>(y, xx)); } } } }
    }
    for (int l = 0; l < 4; ++l) { if (!X[0][l].empty()) m.band[l] = float(std::clamp(robustSlope(X[0][l], Y[0][l], 0.2), 0.05, 1.0)); if (!X[1][l].empty()) m.bandC[l] = float(std::clamp(robustSlope(X[1][l], Y[1][l], 0.2), 0.0, 1.0)); }
}
}  // namespace eng
