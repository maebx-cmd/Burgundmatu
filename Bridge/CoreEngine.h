#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
NS_ASSUME_NONNULL_BEGIN

@interface ClipInfo : NSObject
@property (nonatomic) NSInteger width, height, frames;
@property (nonatomic) double fps;
@end

@interface ClipResult : NSObject
@property (nonatomic) BOOL ok, exportable, approximate, windowed;
@property (nonatomic, copy) NSString *text;
@property (nonatomic) float alpha;
@end

typedef void (^ProgressBlock)(double fraction, NSString *message);

/// Alle Aufrufe blockieren – im Hintergrund aufrufen.
@interface CoreEngine : NSObject
+ (nullable ClipInfo *)infoFor:(NSString *)path;
+ (nullable UIImage *)thumbnail:(NSString *)path;
- (void)cancel;
/// kind: 0 automatisch, 1 Standbild, 2 Video
- (nullable NSDictionary<NSString *, ClipResult *> *)analyse:(NSArray<NSString *> *)videos
                                                   reference:(nullable NSString *)reference
                                            referenceIsImage:(BOOL)isImage
                                                        kind:(NSInteger)kind
                                                       joint:(BOOL)joint
                                                    progress:(ProgressBlock)progress
                                                       error:(NSError **)error;
/// view: 0 Ergebnis, 1 Original, 2 Overlay. alpha < 0: Schätzung verwenden
- (nullable UIImage *)preview:(NSString *)path frame:(NSInteger)frame view:(NSInteger)view
                        alpha:(float)alpha strength:(float)strength denoise:(float)denoise crop:(BOOL)crop;
- (BOOL)exportVideo:(NSString *)path to:(NSString *)dst alpha:(float)alpha strength:(float)strength
            denoise:(float)denoise crop:(BOOL)crop progress:(ProgressBlock)progress error:(NSError **)error;
- (BOOL)exportLayer:(NSString *)path to:(NSString *)dst progress:(ProgressBlock)progress error:(NSError **)error;
- (void)forget:(NSString *)path;
@end
NS_ASSUME_NONNULL_END
