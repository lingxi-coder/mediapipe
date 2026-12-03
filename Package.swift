// swift-tools-version: 6.0

import PackageDescription

let package = Package(
  name: "MediaPipeTasks",
  platforms: [.iOS(.v15)],
  products: [
    .library(
      name: "MediaPipeTasksVision",
      targets: ["MediaPipeTasksVision", "MediaPipeTasksVisionC"])
  ],
  targets: [
    .binaryTarget(
      name: "MediaPipeTasksVision", path: "ios-artifacts/MediaPipeTasksVision.xcframework"),
    .binaryTarget(
      name: "MediaPipeTasksVisionC", path: "ios-artifacts/MediaPipeTasksVisionC.xcframework"),
    .target(
      name: "MediaPipeTasksTestCommon",
      path: "mediapipe/tasks/ios/test/common",
      exclude: ["BUILD", "LiveStreamCollectorTests.swift"]),
    .testTarget(
      name: "MediaPipeTasksVisionTests",
      dependencies: ["MediaPipeTasksVision", "MediaPipeTasksVisionC", "MediaPipeTasksTestCommon"],
      path: "mediapipe/tasks/ios/test/vision/custom_object_detectors_runtime",
      resources: [.copy("Fixtures")]),
  ]
)
