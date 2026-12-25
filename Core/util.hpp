#pragma once
#include "engine.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace eng {
using cv::Mat; using cv::Matx23d; using cv::Matx33d; using cv::Size;
using std::vector; using std::string;

inline Mat blur(const Mat& a, double s) { Mat o; cv::GaussianBlur(a, o, Size(0, 0), s); return o; }
Mat blurBig(const Mat& a, double s);               // große Radien verkleinert rechnen
Mat resizeTo(const Mat& a, Size s, int inter = cv::INTER_AREA);
Mat gray(const Mat& a);
Mat f32(const Mat& a);

template <class T> float medianOf(vector<T>& v) {  // wie np.median (verändert v)
    if (v.empty()) return 0;
    size_t n = v.size(), k = n / 2;
    std::nth_element(v.begin(), v.begin() + k, v.end());
    float hi = float(v[k]);
    if (n % 2) return hi;
    return 0.5f * (hi + float(*std::max_element(v.begin(), v.begin() + k)));
}
float quantile(vector<float>& v, double q);        // lineare Interpolation wie np.quantile
vector<int> linspaceIdx(double a, double b, int n);
void uniq(vector<int>& v);
vector<float> medianFilter(const vector<float>& v, int width);

struct Stack {                                     // kleine Graubilder über die Zeit
    int T = 0, h = 0, w = 0;
    vector<uchar> d;
    Mat at(int i) const { return Mat(h, w, CV_8U, const_cast<uchar*>(d.data()) + size_t(i) * h * w); }
};
struct FStack {
    int T = 0, h = 0, w = 0;
    vector<float> d;
    FStack() = default;
    FStack(int T_, int h_, int w_) : T(T_), h(h_), w(w_), d(size_t(T_) * h_ * w_) {}
    float* p(int i) { return d.data() + size_t(i) * h * w; }
    const float* p(int i) const { return d.data() + size_t(i) * h * w; }
    Mat at(int i) { return Mat(h, w, CV_32F, p(i)); }
    size_t n() const { return size_t(h) * w; }
};

Stack readSmall(const string& path, Size sz, const Ctx& c, const string& label);
Mat detail(const Mat& img, double s1 = 0.7, double s2 = 2.5, double norm = 6.0, float eps = 3.0f);
FStack features(const Stack& s, const vector<int>& ids, bool center = true);
vector<float> temporalMedian(const float* const* rows, int T, size_t n);

float dot(const float* a, const float* b, size_t n);
// S[i*nb+j] = A_i · B_j
void gram(const vector<const float*>& A, const vector<const float*>& B, size_t n, vector<float>& S);

// Frames
struct FrameSource : Source {
    string path; int pos = 0, ncache; bool fast;
    std::unique_ptr<Reader> rd;
    vector<std::pair<int, Mat>> cache;
    FrameSource(string p, int cacheN = 4, bool f = false) : path(std::move(p)), ncache(cacheN), fast(f) {}
    Mat get(int i) override;
    std::shared_ptr<Source> session(bool f) override { return std::make_shared<FrameSource>(path, 4, f); }
    void close() { rd.reset(); cache.clear(); pos = 0; }
};
struct StillSource : Source {
    Mat img;
    explicit StillSource(Mat m) : img(std::move(m)) {}
    Mat get(int i) override { return i == 0 ? img : Mat(); }
    std::shared_ptr<Source> session(bool) override { return std::make_shared<StillSource>(img); }
    int count() const override { return 1; }
};

struct TempFile {
    FILE* f; string path; std::mutex mx;
    TempFile(); ~TempFile();
};
struct Store {                                     // komprimierte Bilder in einer Temporärdatei
    struct E { long long o; size_t n; float lo, hi; };
    std::shared_ptr<TempFile> tf = std::make_shared<TempFile>();
    std::map<std::pair<int, int>, E> d; long long end = 0;
    void put(std::pair<int, int> k, const vector<uchar>& b, float lo = 0, float hi = 0);
    void addJpg(std::pair<int, int> k, const Mat& m, int q = 98);
    void addPng(std::pair<int, int> k, const Mat& m);
    Mat get(std::pair<int, int> k) const;
    void addFloat(int k, const Mat& C);
    Mat getFloat(int k) const;
};
struct StoreSource : Source {
    std::shared_ptr<Store> st; vector<int> keys; int last = -1; Mat img;
    Mat get(int i) override;
    std::shared_ptr<Source> session(bool) override { auto s = std::make_shared<StoreSource>(); s->st = st; s->keys = keys; return s; }
    int count() const override { return int(keys.size()); }
};

struct RawFrames {                                 // Rohbilder in einer eingeblendeten Datei (belegt kaum RAM)
    int T = 0, H = 0, W = 0; size_t cap = 0; int fd = -1; uchar* p = nullptr; string path;
    RawFrames(int maxT, int h, int w); ~RawFrames();
    void add(const Mat& m);
    const uchar* row(int t, int y) const { return p + (size_t(t) * H + y) * W * 3; }
    Mat at(int t) const { return Mat(H, W, CV_8UC3, p + size_t(t) * H * W * 3); }
};

// Geometrie
Matx33d to3(const Matx23d& a);
Matx23d to2(const Matx33d& a);
Mat warpOverlay(const Mat& o, const Matx23d& M, Size size, bool flip);
Mat overlayMask(int OW, int OH, const Matx23d& M, Size size);
struct Placement { string name; double sx, sy; };
vector<Placement> placements(double W, double H, double w, double h);
double cornerDiff(const Matx23d& a, const Matx23d& b, double OW, double OH);

// Schätzung
Mat poisson(const Mat& gx, const Mat& gy);         // 32F einkanalig
Mat poisson3(const Mat& gx, const Mat& gy);        // 32FC3
void robustGrad(const std::function<const uchar*(int, int)>& row, int T, int H, int W, Mat& mx, Mat& my, Mat& sx, Mat& sy,
                Mat* lo = nullptr, Mat* hi = nullptr);
void shrinkGradients(Mat& gx, Mat& gy, const Mat& sx, const Mat& sy, int T, float k);
double robustSlope(const vector<float>& x, const vector<float>& y, double floor_ = 0.3, double g0 = NAN);
using Tone = cv::Matx<float, 3, 5>;
Mat applyTone(const Mat& o, const Tone& t);        // 32FC3
vector<Mat> bands(const Mat& img, Mat& low);
void measureBands(const string& video, Model& m);
void measureNoise(const vector<Mat>& frames, Model& m);
void probeMix(const string& video, Model& m);
Mat edgeBand(const Mat& C);
vector<float> channelQuantiles(const Mat& m3, double q);  // je Kanal

static const double STD_FPS[] = {12, 15, 18, 20, 24000 / 1001.0, 24, 25, 30000 / 1001.0, 30, 48, 50, 60000 / 1001.0, 60};

std::shared_ptr<Model> alignVideo(const string& video, const string& ref, const Ctx& c);
std::shared_ptr<Model> alignImage(const string& video, const Mat& img, const Ctx& c);
void blind(const vector<string>& videos, Kind kind, const Ctx& c, Result& out, std::map<string, float>& notes);
std::shared_ptr<Model> estimateStill(const vector<string>& videos, int nFrames, const Ctx& c);
}  // namespace eng
