# Copyright 2026 The MediaPipe Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

licenses(["notice"])

ORIENTED_OBJECT_DETECTOR_DEPS = [
    "@com_google_absl//absl/status",
    "@com_google_absl//absl/status:statusor",
    "@com_google_absl//absl/log:absl_check",
    "//mediapipe/framework/formats:image",
    "//mediapipe/tasks/c/components/containers:oriented_detection_result",
    "//mediapipe/tasks/c/components/containers:oriented_detection_result_converter",
    "//mediapipe/tasks/c/core:base_options",
    "//mediapipe/tasks/c/core:base_options_converter",
    "//mediapipe/tasks/c/core:common",
    "//mediapipe/tasks/c/core:mp_status",
    "//mediapipe/tasks/c/core:mp_status_converter",
    "//mediapipe/tasks/c/core:result_callback",
    "//mediapipe/tasks/c/vision/core:image",
    "//mediapipe/tasks/c/vision/core:image_frame_util",
    "//mediapipe/tasks/c/vision/core:image_processing_options",
    "//mediapipe/tasks/c/vision/core:image_processing_options_converter",
    "//mediapipe/tasks/cc/vision/core:image_processing_options",
    "//mediapipe/tasks/cc/vision/core:running_mode",
    "//mediapipe/tasks/cc/vision/oriented_object_detector",
]

cc_library(
    name = "oriented_object_detector_lib",
    srcs = [
        "oriented_object_detector.cc",
        "tiling_options_converter.cc",
        "tracking_options_converter.cc",
    ],
    hdrs = [
        "oriented_object_detector.h",
        "tiling_options_converter.h",
        "tracking_options_converter.h",
    ],
    visibility = ["//visibility:public"],
    deps = ORIENTED_OBJECT_DETECTOR_DEPS,
)

cc_test(
    name = "oriented_object_detector_test",
    srcs = ["oriented_object_detector_test.cc"],
    data = [
        "//mediapipe/framework/formats:image_frame_opencv",
        "//mediapipe/framework/port:opencv_core",
        "//mediapipe/framework/port:opencv_imgproc",
        "//mediapipe/tasks/testdata/vision:test_images",
        "//mediapipe/tasks/testdata/vision:yolo_obb_test_model",
    ],
    linkstatic = 1,
    deps = [
        ":oriented_object_detector_lib",
        "//mediapipe/framework/deps:file_helpers",
        "//mediapipe/framework/deps:file_path",
        "//mediapipe/framework/port:gtest",
        "//mediapipe/tasks/c/components/containers:category",
        "//mediapipe/tasks/c/core:common",
        "//mediapipe/tasks/c/core:mp_status",
        "//mediapipe/tasks/c/vision/core:image",
        "//mediapipe/tasks/c/vision/core:image_frame_util",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "tiling_options_converter_test",
    srcs = ["tiling_options_converter_test.cc"],
    deps = [
        ":oriented_object_detector_lib",
        "//mediapipe/framework/port:gtest",
        "//mediapipe/tasks/cc/vision/oriented_object_detector",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "tracking_options_converter_test",
    srcs = ["tracking_options_converter_test.cc"],
    deps = [
        ":oriented_object_detector_lib",
        "//mediapipe/framework/port:gtest",
        "//mediapipe/tasks/cc/vision/oriented_object_detector",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "tiling_options_abi_test",
    srcs = ["tiling_options_abi_test.cc"],
    deps = [
        ":oriented_object_detector_lib",
        "//mediapipe/framework/port:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "tracking_options_abi_test",
    srcs = ["tracking_options_abi_test.cc"],
    deps = [
        ":oriented_object_detector_lib",
        "//mediapipe/framework/port:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "oriented_object_detector_c_lib",
    srcs = [
        "oriented_object_detector.cc",
        "tiling_options_converter.cc",
        "tracking_options_converter.cc",
    ],
    hdrs = [
        "oriented_object_detector.h",
        "tiling_options_converter.h",
        "tracking_options_converter.h",
    ],
    visibility = [
        "//mediapipe/tasks/c:__subpackages__",
        "//mediapipe/tasks/ios:__pkg__",
    ],
    deps = ORIENTED_OBJECT_DETECTOR_DEPS,
    alwayslink = 1,
)
