#include <mutex>
#include "../Core/util.hpp"
#import "CoreEngine.h"
#import <AVFoundation/AVFoundation.h>
using namespace eng;

@implementation ClipInfo @end
@implementation ClipResult @end

static NSString *S(const std::string &s) { return [NSString stringWithUTF8String:s.c_str()] ?: @""; }
static AVURLAsset *assetFor(const std::string &p) {
    return [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:S(p)] options:@{AVURLAssetPreferPreciseDurationAndTimingKey : @YES}];
}
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
static AVAssetTrack *trackOf(AVAsset *a, AVMediaType t) { return [a tracksWithMediaType:t].firstObject; }
#pragma clang diagnostic pop

static int rotationOf(AVAssetTrack *t) {               // Hochkant-Aufnahmen vom iPhone
    CGAffineTransform m = t.preferredTransform;
    int d = int(std::lround(atan2(m.b, m.a) * 180 / M_PI));
    return ((d % 360) + 360) % 360;
}

static VideoInfo probe(const std::string &p) {
    static std::mutex mx; static std::map<std::string, VideoInfo> cache;
    std::lock_guard<std::mutex> g(mx);
    auto it = cache.find(p); if (it != cache.end()) return it->second;
    AVURLAsset *a = assetFor(p); AVAssetTrack *t = trackOf(a, AVMediaTypeVideo);
    if (!t) throw std::runtime_error("Video kann nicht geöffnet werden.");
    VideoInfo i; CGSize s = t.naturalSize; int r = rotationOf(t);
    i.w = int(std::lround(s.width)); i.h = int(std::lround(s.height)); if (r == 90 || r == 270) std::swap(i.w, i.h);
    i.fps = t.nominalFrameRate > 1 ? t.nominalFrameRate : 25;
    i.frames = std::max(1, int(std::lround(CMTimeGetSeconds(t.timeRange.duration) * i.fps)));
    cache[p] = i; return i;
}

struct AVReader : Reader {
    AVURLAsset *asset; AVAssetTrack *track; AVAssetReader *rd = nil; AVAssetReaderTrackOutput *out = nil;
    CMSampleBufferRef cur = nullptr; int rot; double fps;
    explicit AVReader(const std::string &p) {
        asset = assetFor(p); track = trackOf(asset, AVMediaTypeVideo);
        if (!track) throw std::runtime_error("Video kann nicht geöffnet werden.");
        rot = rotationOf(track); fps = probe(p).fps; start(kCMTimeZero);
    }
    ~AVReader() override { drop(); [rd cancelReading]; }
    void drop() { if (cur) { CFRelease(cur); cur = nullptr; } }
    void start(CMTime from) {
        drop(); [rd cancelReading]; NSError *e = nil;
        rd = [AVAssetReader assetReaderWithAsset:asset error:&e];
        if (!rd) throw std::runtime_error("Video kann nicht gelesen werden.");
        out = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track outputSettings:@{(id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA)}];
        out.alwaysCopiesSampleData = NO;
        if (![rd canAddOutput:out]) throw std::runtime_error("Videoformat wird nicht unterstützt.");
        [rd addOutput:out];
        if (CMTimeCompare(from, kCMTimeZero) > 0) rd.timeRange = CMTimeRangeMake(from, kCMTimePositiveInfinity);
        if (![rd startReading]) throw std::runtime_error("Video kann nicht gelesen werden.");
    }
    bool grab() override {
        @autoreleasepool {
            for (;;) {
                drop(); cur = [out copyNextSampleBuffer];
                if (!cur) {
                    if (rd.status == AVAssetReaderStatusFailed) throw std::runtime_error("Lesen unterbrochen. Bitte die App während der Verarbeitung geöffnet lassen.");
                    return false;
                }
                if (CMSampleBufferGetImageBuffer(cur)) return true;
            }
        }
    }
    bool retrieve(cv::Mat &o) override {
        CVImageBufferRef b = cur ? CMSampleBufferGetImageBuffer(cur) : nullptr; if (!b) return false;
        CVPixelBufferLockBaseAddress(b, kCVPixelBufferLock_ReadOnly);
        cv::Mat m(int(CVPixelBufferGetHeight(b)), int(CVPixelBufferGetWidth(b)), CV_8UC4, CVPixelBufferGetBaseAddress(b), CVPixelBufferGetBytesPerRow(b)), t;
        cv::cvtColor(m, t, cv::COLOR_BGRA2BGR);
        CVPixelBufferUnlockBaseAddress(b, kCVPixelBufferLock_ReadOnly);
        if (rot == 90) cv::rotate(t, o, cv::ROTATE_90_CLOCKWISE); else if (rot == 180) cv::rotate(t, o, cv::ROTATE_180);
        else if (rot == 270) cv::rotate(t, o, cv::ROTATE_90_COUNTERCLOCKWISE); else o = t;
        return true;
    }
    bool seek(int i) override { start(CMTimeMakeWithSeconds(std::max(0.0, (i - 0.5) / fps), 90000)); return true; }
    CMTime pts() const { return CMSampleBufferGetPresentationTimeStamp(cur); }
};

static cv::Mat loadImage(NSString *path) {              // BGRA, auch HEIC, Ausrichtung berücksichtigt
    UIImage *im = [UIImage imageWithContentsOfFile:path]; if (!im) throw std::runtime_error("Bild nicht lesbar.");
    int w = int(im.size.width * im.scale), h = int(im.size.height * im.scale); double k = std::min(1.0, 4096.0 / std::max(w, h)); w = int(w * k); h = int(h * k);
    cv::Mat m = cv::Mat::zeros(h, w, CV_8UC4); CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef c = CGBitmapContextCreate(m.data, w, h, 8, m.step, cs, (uint32_t)kCGImageAlphaPremultipliedFirst | (uint32_t)kCGBitmapByteOrder32Little); CGColorSpaceRelease(cs);
    if (!c) throw std::runtime_error("Bild nicht lesbar.");
    CGContextTranslateCTM(c, 0, h); CGContextScaleCTM(c, 1, -1); UIGraphicsPushContext(c); [im drawInRect:CGRectMake(0, 0, w, h)]; UIGraphicsPopContext(); CGContextRelease(c);
    m.forEach<cv::Vec4b>([](cv::Vec4b &p, const int *) { if (p[3] && p[3] < 255) for (int i = 0; i < 3; ++i) p[i] = uchar(std::min(255, p[i] * 255 / p[3])); });
    return m;
}
static UIImage *toImage(const cv::Mat &bgr) {
    if (bgr.empty()) return nil;
    cv::Mat m; cv::cvtColor(bgr, m, cv::COLOR_BGR2BGRA); CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef c = CGBitmapContextCreate(m.data, m.cols, m.rows, 8, m.step, cs, (uint32_t)kCGImageAlphaNoneSkipFirst | (uint32_t)kCGBitmapByteOrder32Little); CGColorSpaceRelease(cs); if (!c) return nil;
    CGImageRef i = CGBitmapContextCreateImage(c); CGContextRelease(c); UIImage *u = [UIImage imageWithCGImage:i]; CGImageRelease(i); return u;
}

// H.264-Ausgabe; Bildzeiten und Ton des Originals bleiben erhalten
struct Writer {
    AVAssetWriter *wr; AVAssetWriterInput *vi, *ai = nil; AVAssetWriterInputPixelBufferAdaptor *ad; AVAssetReader *ar = nil; AVAssetReaderTrackOutput *ao = nil; bool audioDone = true, ok = false; NSURL *url; CMSampleBufferRef pend = nullptr; int W, H;
    Writer(NSString *dst, int w, int h, double fps, double srcRate, AVAsset *audioFrom) : W(w & ~1), H(h & ~1) {
        url = [NSURL fileURLWithPath:dst]; [NSFileManager.defaultManager removeItemAtURL:url error:nil]; NSError *e = nil; wr = [AVAssetWriter assetWriterWithURL:url fileType:AVFileTypeMPEG4 error:&e]; if (!wr) throw std::runtime_error("Ausgabedatei kann nicht angelegt werden."); wr.shouldOptimizeForNetworkUse = YES;
        double rate = std::clamp(std::max(srcRate * 2.5, double(W) * H * fps * 0.3), 6e6, 80e6);
        vi = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:@{AVVideoCodecKey : AVVideoCodecTypeH264, AVVideoWidthKey : @(W), AVVideoHeightKey : @(H),
            AVVideoColorPropertiesKey : @{AVVideoColorPrimariesKey : AVVideoColorPrimaries_ITU_R_709_2, AVVideoTransferFunctionKey : AVVideoTransferFunction_ITU_R_709_2, AVVideoYCbCrMatrixKey : AVVideoYCbCrMatrix_ITU_R_709_2},
            AVVideoCompressionPropertiesKey : @{AVVideoAverageBitRateKey : @(rate), AVVideoProfileLevelKey : AVVideoProfileLevelH264HighAutoLevel}}];
        vi.expectsMediaDataInRealTime = NO; ad = [AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:vi sourcePixelBufferAttributes:@{(id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA), (id)kCVPixelBufferWidthKey : @(W), (id)kCVPixelBufferHeightKey : @(H)}]; [wr addInput:vi];
        AVAssetTrack *at = audioFrom ? trackOf(audioFrom, AVMediaTypeAudio) : nil; if (at) addAudio(audioFrom, at);
        if (![wr startWriting]) throw std::runtime_error("Export konnte nicht gestartet werden."); [wr startSessionAtSourceTime:kCMTimeZero];
    }
    void addAudio(AVAsset *a, AVAssetTrack *t) {
        CMFormatDescriptionRef f = (__bridge CMFormatDescriptionRef)t.formatDescriptions.firstObject; bool aac = f && CMFormatDescriptionGetMediaSubType(f) == kAudioFormatMPEG4AAC;
        ar = [AVAssetReader assetReaderWithAsset:a error:nil]; if (!ar) return;
        ao = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:t outputSettings:aac ? nil : @{AVFormatIDKey : @(kAudioFormatLinearPCM), AVLinearPCMBitDepthKey : @16, AVLinearPCMIsFloatKey : @NO, AVLinearPCMIsBigEndianKey : @NO, AVLinearPCMIsNonInterleaved : @NO, AVNumberOfChannelsKey : @2, AVSampleRateKey : @48000}];
        ai = aac ? [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeAudio outputSettings:nil sourceFormatHint:f] : [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeAudio outputSettings:@{AVFormatIDKey : @(kAudioFormatMPEG4AAC), AVNumberOfChannelsKey : @2, AVSampleRateKey : @48000, AVEncoderBitRateKey : @192000}];
        ai.expectsMediaDataInRealTime = NO; if (![ar canAddOutput:ao] || ![wr canAddInput:ai]) { ai = nil; ar = nil; return; } [ar addOutput:ao]; [wr addInput:ai]; if (![ar startReading]) throw std::runtime_error("Ton kann nicht gelesen werden."); audioDone = false;
    }
    void audio(double upTo) {
        while (!audioDone && ai.readyForMoreMediaData) {
            if (!pend) pend = [ao copyNextSampleBuffer];
            if (!pend) { audioDone = true; [ai markAsFinished]; return; }
            if (CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(pend)) > upTo) return;
            BOOL k = [ai appendSampleBuffer:pend]; CFRelease(pend); pend = nullptr; if (!k) fail();
        }
    }
    [[noreturn]] void fail() { NSString *m = wr.error.localizedDescription ?: @"unbekannt"; throw std::runtime_error("Export unterbrochen (" + std::string(m.UTF8String) + "). Bitte die App während des Exports geöffnet lassen."); }
    void video(const cv::Mat &bgr, CMTime t) {
        @autoreleasepool {
            double s = CMTimeGetSeconds(t); audio(s + 1); while (!vi.readyForMoreMediaData) { if (wr.status != AVAssetWriterStatusWriting) fail(); audio(s + 5); [NSThread sleepForTimeInterval:.002]; }
            CVPixelBufferRef b = nullptr; if (CVPixelBufferPoolCreatePixelBuffer(nullptr, ad.pixelBufferPool, &b) != kCVReturnSuccess) fail(); CVPixelBufferLockBaseAddress(b, 0); cv::Mat m(H, W, CV_8UC4, CVPixelBufferGetBaseAddress(b), CVPixelBufferGetBytesPerRow(b)); cv::cvtColor(bgr(cv::Rect(0, 0, W, H)), m, cv::COLOR_BGR2BGRA); CVPixelBufferUnlockBaseAddress(b, 0);
            BOOL k = [ad appendPixelBuffer:b withPresentationTime:t]; CVPixelBufferRelease(b); if (!k) fail();
        }
    }
    void finish() {
        [vi markAsFinished]; while (!audioDone) { if (wr.status != AVAssetWriterStatusWriting) fail(); audio(1e12); [NSThread sleepForTimeInterval:.002]; }
        dispatch_semaphore_t s = dispatch_semaphore_create(0); [wr finishWritingWithCompletionHandler:^{ dispatch_semaphore_signal(s); }]; dispatch_semaphore_wait(s, DISPATCH_TIME_FOREVER); if (wr.status != AVAssetWriterStatusCompleted) fail(); ok = true;
    }
    ~Writer() { if (pend) CFRelease(pend); if (!ok) { [ar cancelReading]; if (wr.status == AVAssetWriterStatusWriting) [wr cancelWriting]; [NSFileManager.defaultManager removeItemAtURL:url error:nil]; } }
};

@implementation CoreEngine {
    std::atomic<bool> _cancel; std::mutex _mx, _pmx;
    std::map<std::string, std::shared_ptr<Model>> _models, _sess;
    std::shared_ptr<FrameSource> _psrc;
}
+ (void)initialize {
    if (self != CoreEngine.class) return;
    tempDir = NSTemporaryDirectory().fileSystemRepresentation; while (tempDir.size() > 1 && tempDir.back() == '/') tempDir.pop_back();
    openReader = [](const std::string &p) { return std::unique_ptr<Reader>(new AVReader(p)); }; probeVideo = probe;
}
static NSError *err(const char *m) { return [NSError errorWithDomain:@"Engine" code:strcmp(m, "Abgebrochen.") ? 1 : 2 userInfo:@{NSLocalizedDescriptionKey : S(m)}]; }
+ (ClipInfo *)infoFor:(NSString *)p { try { auto i = probe(p.UTF8String); ClipInfo *c = [ClipInfo new]; c.width = i.w; c.height = i.h; c.frames = i.frames; c.fps = i.fps; return c; } catch (...) { return nil; } }
+ (UIImage *)thumbnail:(NSString *)p {
    try { AVReader r(p.UTF8String); int n = std::min(12, probe(p.UTF8String).frames / 2 + 1); cv::Mat m; for (int i = 0; i < n && r.grab(); ++i) r.retrieve(m); if (m.empty()) return nil; double k = 240.0 / std::max(m.cols, m.rows); return toImage(resizeTo(m, cv::Size(std::max(1, int(m.cols * k)), std::max(1, int(m.rows * k))))); } catch (...) { return nil; }
}
- (void)cancel { _cancel = true; }
- (std::shared_ptr<Model>)modelFor:(NSString *)p { std::lock_guard<std::mutex> g(_mx); auto it = _models.find(p.UTF8String); return it == _models.end() ? nullptr : it->second; }
- (void)forget:(NSString *)p { { std::lock_guard<std::mutex> g(_mx); _models.erase(p.UTF8String); } std::lock_guard<std::mutex> g(_pmx); _sess.erase(p.UTF8String); if (_psrc && _psrc->path == p.UTF8String) _psrc.reset(); }

- (NSDictionary *)analyse:(NSArray<NSString *> *)videos reference:(NSString *)ref referenceIsImage:(BOOL)isImage kind:(NSInteger)kind joint:(BOOL)joint progress:(ProgressBlock)progress error:(NSError **)error {
    _cancel = false; { std::lock_guard<std::mutex> g(_pmx); _psrc.reset(); _sess.clear(); }
    try {
        Ctx c; c.cancel = &_cancel; c.prog = [progress](double p, const std::string &m) { @autoreleasepool { progress(std::clamp(p, 0.0, 1.0), S(m)); } }; std::vector<std::string> v; for (NSString *s in videos) v.push_back(s.UTF8String);
        cv::Mat img; if (ref && isImage) img = loadImage(ref);
        Result r = eng::analyse(v, ref && !isImage ? ref.UTF8String : "", ref && isImage, img, kind == 1 ? Kind::Still : kind == 2 ? Kind::Video : Kind::Auto, joint, c);
        NSMutableDictionary *d = [NSMutableDictionary dictionary]; std::lock_guard<std::mutex> g(_mx);
        for (auto &s : v) { ClipResult *q = [ClipResult new]; auto it = r.models.find(s); if (it != r.models.end()) { _models[s] = it->second; q.ok = YES; q.text = S(it->second->describe()); q.alpha = it->second->alpha; q.exportable = it->second->exportable(); q.approximate = it->second->kind == "ebenen"; q.windowed = !it->second->region.empty(); } else { _models.erase(s); q.text = S(r.errors.count(s) ? r.errors[s] : "Kein Overlay erkannt."); } d[S(s)] = q; }
        return d;
    } catch (std::exception &e) { if (error) *error = err(e.what()); return nil; }
}
- (UIImage *)preview:(NSString *)p frame:(NSInteger)f view:(NSInteger)view alpha:(float)a strength:(float)s denoise:(float)dn crop:(BOOL)crop {
    std::lock_guard<std::mutex> g(_pmx);
    @autoreleasepool { try {
        std::string k = p.UTF8String; auto m = [self modelFor:p]; if (m && !_sess.count(k)) { auto q = m->session(true); if (auto fs = std::dynamic_pointer_cast<FrameSource>(q->source)) fs->fast = true; _sess[k] = q; }
        cv::Rect rg = m && crop ? m->region : cv::Rect(); auto cut = [&](const cv::Mat &x) { return rg.empty() ? x : cv::Mat(x(rg)).clone(); };
        if (view == 2) return m ? toImage(cut(_sess[k]->overlayImage(int(f)))) : nil;
        if (!_psrc || _psrc->path != k) _psrc = std::make_shared<FrameSource>(k, 3, true);
        cv::Mat fr = _psrc->get(int(f)); if (fr.empty()) { _psrc.reset(); return nil; } if (view == 1 || !m) return toImage(cut(fr)); return toImage(cut(_sess[k]->remove(fr, int(f), a, s, dn)));
    } catch (...) { _psrc.reset(); return nil; } }
}
- (BOOL)exportVideo:(NSString *)p to:(NSString *)dst alpha:(float)a strength:(float)s denoise:(float)dn crop:(BOOL)crop progress:(ProgressBlock)progress error:(NSError **)error {
    _cancel = false;
    try {
        auto m0 = [self modelFor:p]; if (!m0) throw std::runtime_error("Bitte zuerst das Overlay erkennen lassen."); auto m = m0->session(false); std::string k = p.UTF8String; auto inf = probe(k); AVReader rd(k); cv::Rect rg = crop ? m->region : cv::Rect(); if (rg.empty()) rg = cv::Rect(0, 0, inf.w, inf.h); rg.width &= ~1; rg.height &= ~1; Writer w(dst, rg.width, rg.height, inf.fps, rd.track.estimatedDataRate, rd.asset); cv::Mat fr; int i = 0; CMTime t0 = kCMTimeInvalid;
        while (rd.grab()) { @autoreleasepool { if (_cancel) throw Cancelled(); if (!rd.retrieve(fr)) break; CMTime t = rd.pts(); if (CMTIME_IS_INVALID(t0)) t0 = kCMTimeZero; w.video(m->remove(fr, i, a, s, dn)(rg), t); if (++i % 3 == 0) progress(std::min(.995, double(i) / inf.frames), [NSString stringWithFormat:@"Exportiere Bild %d von %d", i, inf.frames]); } }
        if (!i) throw std::runtime_error("Video kann nicht gelesen werden."); w.finish(); progress(1, @"Fertig"); return YES;
    } catch (std::exception &e) { if (error) *error = err(e.what()); return NO; }
}
- (BOOL)exportLayer:(NSString *)p to:(NSString *)dst progress:(ProgressBlock)progress error:(NSError **)error {
    _cancel = false;
    try { auto m = [self modelFor:p]; if (!m || !m->exportable()) throw std::runtime_error("Für diesen Clip gibt es kein rekonstruiertes Overlay-Video."); auto s = m->source->session(false); int n = s->count(); Writer w(dst, m->W, m->H, m->overlayFps, 12e6, nil); for (int i = 0; i < n; ++i) { if (_cancel) throw Cancelled(); w.video(s->get(i), CMTimeMakeWithSeconds(i / m->overlayFps, 90000)); progress(double(i) / n, @"Speichere Overlay-Video …"); } w.finish(); return YES; } catch (std::exception &e) { if (error) *error = err(e.what()); return NO; }
}
@end
