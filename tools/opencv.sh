#!/bin/bash
# OpenCV (nur core, imgproc, imgcodecs) statisch für Gerät und Simulator
set -euo pipefail
V=4.13.0
[ -d ocvsrc ] || git clone -q --depth 1 -b $V https://github.com/opencv/opencv ocvsrc
for sdk in iphoneos iphonesimulator; do
  cmake -G Ninja -S ocvsrc -B ocvbuild/$sdk -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_SYSTEM_PROCESSOR=aarch64 -DCMAKE_OSX_SYSROOT=$sdk \
    -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=17.0 -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD/ocv/$sdk" \
    -DBUILD_LIST=core,imgproc,imgcodecs -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
    -DBUILD_JAVA=OFF -DBUILD_opencv_python3=OFF -DBUILD_OBJC=OFF -DWITH_IPP=OFF -DWITH_TIFF=OFF -DWITH_WEBP=OFF -DWITH_OPENEXR=OFF -DWITH_JASPER=OFF \
    -DWITH_OPENJPEG=OFF -DWITH_AVIF=OFF -DWITH_ITT=OFF -DWITH_PROTOBUF=OFF -DWITH_ADE=OFF -DWITH_LAPACK=OFF -DWITH_OPENCL=OFF -DWITH_EIGEN=OFF \
    -DBUILD_JPEG=ON -DBUILD_PNG=ON -DBUILD_ZLIB=ON -DWITH_CAROTENE=OFF -DWITH_KLEIDICV=OFF -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY
  cmake --build ocvbuild/$sdk --target install
  mkdir -p ocv/$sdk/all
  find ocv/$sdk ocvbuild/$sdk/3rdparty ocvbuild/$sdk/lib -name '*.a' ! -name libcvall.a | awk -F/ '!s[$NF]++' > libs.txt
  cat libs.txt
  xargs xcrun libtool -static -no_warning_for_no_symbols -o ocv/$sdk/all/libcvall.a < libs.txt
done
rm -rf ocvsrc ocvbuild
