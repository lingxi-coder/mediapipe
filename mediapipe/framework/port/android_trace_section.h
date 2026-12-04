// Copyright 2026 The MediaPipe Authors.
// SPDX-License-Identifier: Apache-2.0

#ifndef MEDIAPIPE_FRAMEWORK_PORT_ANDROID_TRACE_SECTION_H_
#define MEDIAPIPE_FRAMEWORK_PORT_ANDROID_TRACE_SECTION_H_

#if defined(__ANDROID__) && __ANDROID_API__ >= 23
#include <android/trace.h>
#endif

namespace mediapipe {

class AndroidTraceSection {
 public:
  static bool Enabled() {
#if defined(__ANDROID__) && __ANDROID_API__ >= 23
    return ATrace_isEnabled();
#else
    return false;
#endif
  }

  explicit AndroidTraceSection(const char* name)
      : tracing_(name != nullptr && Enabled()) {
#if defined(__ANDROID__) && __ANDROID_API__ >= 23
    if (tracing_) ATrace_beginSection(name);
#endif
  }
  AndroidTraceSection(const AndroidTraceSection&) = delete;
  AndroidTraceSection& operator=(const AndroidTraceSection&) = delete;

  ~AndroidTraceSection() {
#if defined(__ANDROID__) && __ANDROID_API__ >= 23
    if (tracing_) ATrace_endSection();
#endif
  }

 private:
  const bool tracing_;
};

}  // namespace mediapipe

#endif  // MEDIAPIPE_FRAMEWORK_PORT_ANDROID_TRACE_SECTION_H_
