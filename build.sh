#!/usr/bin/env bash
# Roro Merge — clean open-source build (no Gradle, no secrets).
# Requirements: JDK 17+, Android SDK build-tools 34 + platform android-34,
# Android NDK r26+ (for the NCNN JNI lib). Dependencies (ONNX Runtime AAR,
# NCNN android-vulkan) are downloaded into .deps/ on first run.
#
# Environment:
#   ANDROID_SDK_ROOT / ANDROID_HOME   SDK location (auto-detected if unset)
#   ANDROID_NDK_HOME / NDK_HOME       NDK location (auto-detected if unset)
#   JAVA_HOME                         JDK location
#   KEYSTORE, KEYSTORE_PASSWORD, KEY_ALIAS, KEY_PASSWORD
#                                     optional release signing; without them
#                                     a throwaway debug key signs the APK.
set -euo pipefail
cd "$(dirname "$0")"

ORT_VERSION="${ORT_VERSION:-1.20.0}"
NCNN_VERSION="${NCNN_VERSION:-20261020}"
DEPS=.deps; mkdir -p "$DEPS" dist

# --- locate SDK / NDK -------------------------------------------------------
SDK="${ANDROID_SDK_ROOT:-${ANDROID_HOME:-}}"
for c in "$SDK" "$HOME/Android/Sdk" /usr/lib/android-sdk; do
  [ -n "$c" ] && [ -d "$c/build-tools" ] && { SDK="$c"; break; }
done
[ -n "${SDK:-}" ] && [ -d "$SDK/build-tools" ] || { echo "ERROR: Android SDK not found; set ANDROID_SDK_ROOT"; exit 1; }
BT="$(ls -d "$SDK"/build-tools/*/ | sort -V | tail -1)"; BT="${BT%/}"
ANDROID_JAR="$SDK/platforms/android-34/android.jar"
[ -f "$ANDROID_JAR" ] || { echo "ERROR: platform android-34 missing in $SDK"; exit 1; }
NDK="${ANDROID_NDK_HOME:-${NDK_HOME:-}}"
for c in "$NDK" "$SDK"/ndk/*; do
  [ -n "$c" ] && [ -d "$c/toolchains" ] && { NDK="$c"; break; }
done
[ -n "${NDK:-}" ] && [ -d "$NDK/toolchains" ] || { echo "ERROR: Android NDK not found; set ANDROID_NDK_HOME"; exit 1; }
[ -n "${JAVA_HOME:-}" ] && export PATH="$JAVA_HOME/bin:$PATH"
echo "SDK=$SDK"; echo "NDK=$NDK"; echo "build-tools=$BT"

# --- fetch dependencies (MIT / BSD-3, never committed) ----------------------
if [ ! -f "$DEPS/onnxruntime-android.aar" ]; then
  echo "Downloading ONNX Runtime $ORT_VERSION (MIT)…"
  curl -fL "https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/$ORT_VERSION/onnxruntime-android-$ORT_VERSION.aar" \
    -o "$DEPS/onnxruntime-android.aar"
fi
NCNN_DIR="$DEPS/ncnn-$NCNN_VERSION-android-vulkan/arm64-v8a"
if [ ! -d "$NCNN_DIR" ]; then
  echo "Downloading NCNN $NCNN_VERSION android-vulkan (BSD-3)…"
  curl -fL "https://github.com/Tencent/ncnn/releases/download/$NCNN_VERSION/ncnn-$NCNN_VERSION-android-vulkan.zip" \
    -o "$DEPS/ncnn.zip"
  (cd "$DEPS" && unzip -q -o ncnn.zip)
fi

# --- build ------------------------------------------------------------------
rm -rf build && mkdir -p build/compiled build/gen build/classes build/dex build/aar build/stage/lib/arm64-v8a
(cd build/aar && unzip -q "../../$DEPS/onnxruntime-android.aar" classes.jar 'jni/arm64-v8a/*')
"$BT/aapt2" compile --dir app/src/main/res -o build/compiled/res.zip
"$BT/aapt2" link -o build/base.apk -I "$ANDROID_JAR" \
  --manifest app/src/main/AndroidManifest.xml -A app/src/main/assets \
  --java build/gen --min-sdk-version 27 --target-sdk-version 34 \
  --version-code 1 --version-name 0.1.0-open build/compiled/res.zip
find app/src/main/java build/gen -name '*.java' > build/sources.txt
javac -encoding UTF-8 --release 8 -cp "$ANDROID_JAR:build/aar/classes.jar" \
  -d build/classes @build/sources.txt
"$BT/d8" --lib "$ANDROID_JAR" --min-api 27 --output build/dex \
  $(find build/classes -name '*.class') build/aar/classes.jar
cp build/dex/classes*.dex build/stage/
cp build/aar/jni/arm64-v8a/libonnxruntime.so build/aar/jni/arm64-v8a/libonnxruntime4j_jni.so \
  build/stage/lib/arm64-v8a/

NDKCXX="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android27-clang++"
"$NDKCXX" -O2 -std=c++17 -fPIC -shared -I"$NCNN_DIR/include/ncnn" \
  jni/roro_ncnn.cpp -o build/stage/lib/arm64-v8a/libroro_ncnn.so \
  -Wl,--start-group "$NCNN_DIR/lib/libncnn.a" "$NCNN_DIR/lib/libglslang.a" \
  "$NCNN_DIR/lib/libMachineIndependent.a" "$NCNN_DIR/lib/libSPIRV.a" \
  "$NCNN_DIR/lib/libGenericCodeGen.a" \
  "$NCNN_DIR/lib/libglslang-default-resource-limits.a" -Wl,--end-group \
  -lvulkan -llog -landroid -static-libstdc++ -fopenmp
# NCNN is built with OpenMP: ship libomp.so or dlopen fails (__kmpc_*)
LIBOMP="$(find "$NDK/toolchains/llvm/prebuilt" -path '*aarch64/libomp.so' | head -1)"
[ -n "$LIBOMP" ] && cp "$LIBOMP" build/stage/lib/arm64-v8a/
# Symbol gate: NCNN needs a __hash_memory shim (in jni/roro_ncnn.cpp);
# no unresolved libc++ (__ndk1) symbols may remain.
READELF="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-readelf"
if "$READELF" --dyn-syms build/stage/lib/arm64-v8a/libroro_ncnn.so | grep UND | grep -q __ndk1; then
  echo "FAIL: unresolved __ndk1 symbols"; exit 1
fi
echo "symbol gate OK"

(cd build/stage && zip -q -r ../base.apk classes*.dex lib)
"$BT/zipalign" -f 4 build/base.apk build/aligned.apk

# --- sign: release key from environment, else throwaway debug key ----------
OUT=dist/roro-merge-open.apk
if [ -n "${KEYSTORE:-}" ]; then
  : "${KEYSTORE_PASSWORD:?set KEYSTORE_PASSWORD}" "${KEY_ALIAS:?set KEY_ALIAS}" "${KEY_PASSWORD:?set KEY_PASSWORD}"
  "$BT/apksigner" sign --ks "$KEYSTORE" --ks-pass "pass:$KEYSTORE_PASSWORD" \
    --ks-key-alias "$KEY_ALIAS" --key-pass "pass:$KEY_PASSWORD" \
    --out "$OUT" build/aligned.apk
else
  if [ ! -f build/debug.keystore ]; then
    keytool -genkeypair -keystore build/debug.keystore -alias debug -keyalg RSA \
      -keysize 2048 -validity 3650 -storepass android -keypass android \
      -dname "CN=Roro Merge Debug, O=Open Source, C=US" >/dev/null 2>&1
  fi
  "$BT/apksigner" sign --ks build/debug.keystore --ks-pass pass:android \
    --ks-key-alias debug --key-pass pass:android --out "$OUT" build/aligned.apk
  echo "NOTE: debug-signed build (set KEYSTORE etc. for a release key)"
fi
"$BT/apksigner" verify --verbose "$OUT" | sed -n '1,4p'
"$BT/aapt2" dump badging "$OUT" | sed -n '1,4p'
ls -lh "$OUT"
