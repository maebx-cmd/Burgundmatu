// Rechenkern (plattformneutral). Portierung der geprüften Python-Fassung.
#pragma once
#include <opencv2/core.hpp>
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace eng {

struct NotFound : std::runtime_error { using std::runtime_error::runtime_error; };
struct Cancelled : std::runtime_error { Cancelled() : std::runtime_error("Abgebrochen.") {} };

struct VideoInfo { int w = 0, h = 0, frames = 0; double fps = 25; };

struct Reader {
    virtual ~Reader() = default;
    virtual bool grab() = 0;                       // nächstes Bild dekodieren
    virtual bool retrieve(cv::Mat& bgr) = 0;       // zuletzt geholtes Bild (BGR, 8 Bit)
    virtual bool seek(int) { return false; }       // nur Vorschau: ungefähr an Frame i springen
};
// Von der Plattform gesetzt (iOS: AVFoundation, Test: ffmpeg)
extern std::function<std::unique_ptr<Reader>(const std::string&)> openReader;
extern std::function<VideoInfo(const std::string&)> probeVideo;
extern std::string tempDir;

using ProgFn = std::function<void(double, const std::string&)>;
struct Ctx {
    ProgFn prog = [](double, const std::string&) {};
    std::atomic<bool>* cancel = nullptr;
    void operator()(double p, const std::string& m) const { prog(p, m); }
    void check() const { if (cancel && cancel->load()) throw Cancelled(); }
    Ctx sub(double a, double b, std::string pre = "") const {
        Ctx c = *this; auto f = prog;
        c.prog = [f, a, b, pre](double p, const std::string& m) { f(a + (b - a) * p, pre + m); };
        return c;
    }
};

struct Source {
    virtual ~Source() = default;
    virtual cv::Mat get(int i) = 0;                // leer, wenn nicht vorhanden
    virtual std::shared_ptr<Source> session(bool fast) = 0;
    virtual int count() const { return -1; }
};

struct Section { double v0, v1, o0; };

struct Model {
    int W = 0, H = 0, OW = 0, OH = 0;
    float alpha = 0;
    std::string kind;                              // ref-video, ref-bild, schleife, gemeinsam, ebenen, foto, cartoon
    // bewegtes Overlay / Referenz
    std::shared_ptr<Source> source;
    std::vector<int> index;
    std::vector<float> gain;
    cv::Matx23d M{1, 0, 0, 0, 1, 0};
    bool flip = false, screen = false, adaptive = false;
    cv::Matx33f color = cv::Matx33f::eye();
    float band[4] = {1, 1, 1, 1}, bandC[4] = {1, 1, 1, 1};   // Helligkeit / Farbe
    cv::Matx<float, 3, 5> tone;                    // Farbfilter des Overlays: o, o², o³, Helligkeit, fix
    bool hasTone = false, timeMix = false, moving = false;
    std::vector<cv::Matx23d> warps;
    cv::Mat refMask;                               // Transparenz eines Referenzbildes (32F, Overlaygröße)
    cv::Rect region;                               // Inhalt liegt nur in diesem Fenster (leer = ganzes Bild)
    // Standbild-Schätzung
    cv::Mat C;                                     // 32FC3 = a*O
    cv::Mat base;                                  // 32FC3: mittlerer Inhalt (weich) – hält die Helligkeit, wenn die Deckkraft verstellt wird
    std::vector<cv::Mat> noise;                    // Kompressionsrauschen je Stufe (Helligkeit 0–3, Farbe 4–7), 32F, Energie
    // Beschreibung
    std::vector<Section> sections;
    double tempo = 1, loopS = 0, loops = 0, coverage = 1, overlayFps = 25;
    int clips = 0;
    bool unsure = false;

    std::shared_ptr<Model> session(bool fast) const;
    cv::Mat overlayImage(int i);                                   // 8UC3
    cv::Mat remove(const cv::Mat& frame, int i, float alphaSet, float strength, float denoise);  // alphaSet<0: Schätzung
    std::string describe() const;
    bool exportable() const { return kind == "schleife" || kind == "gemeinsam"; }

    cv::Mat mask();
    cv::Mat maskAt(int i);
    cv::Mat overlayAt(int i, int off = 0);                         // 32FC3 oder leer
private:
    cv::Mat mask_, edge_;
    std::vector<cv::Mat> inner_;
    cv::Mat adapt(const cv::Mat& frame, const cv::Mat& o, float a);
    const std::vector<cv::Mat>& inner();
};

enum class Kind { Auto, Still, Video };

struct Result {
    std::map<std::string, std::shared_ptr<Model>> models;
    std::map<std::string, std::string> errors;
};

Result analyse(const std::vector<std::string>& videos, const std::string& ref, bool refIsImage, const cv::Mat& refImage,
               Kind kind, bool joint, const Ctx& ctx);

}  // namespace eng
