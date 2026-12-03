// Copyright 2026 The MediaPipe Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import Foundation
import MediaPipeTasksTestCommon
import MediaPipeTasksVision
import Testing

struct CustomDetectorRuntimeTests {
  private enum RuntimeTestError: Error {
    case liveStreamCollectorRequiresIOS16
  }

  private func baseOptions(_ model: String) throws -> BaseOptions {
    let url = try #require(
      Bundle.module.url(forResource: model, withExtension: "tflite", subdirectory: "Fixtures"))
    return BaseOptions(modelAssetPath: url.path, delegate: .cpu)
  }

  private func image() throws -> MPImage {
    try MPImage(rgbaData: Array(repeating: 255, count: 32 * 32 * 4), width: 32, height: 32)
  }

  // The fixtures return normalized center (0.375, 0.625) and size (0.25, 0.125).
  private func checkYOLO(_ result: ObjectDetectorResult, timestamp: Int) throws {
    #expect(result.timestampInMilliseconds == timestamp)
    #expect(result.detections.count == 1)
    let detection = try #require(result.detections.first)
    let category = try #require(detection.categories.first)
    #expect(abs(category.score - 0.9) < 0.001)
    #expect(detection.boundingBox.midX == 12)
    #expect(detection.boundingBox.midY == 20)
    #expect(detection.boundingBox.width == 8)
    #expect(detection.boundingBox.height == 4)
  }

  private func checkOriented(_ result: OrientedObjectDetectorResult, timestamp: Int) throws {
    #expect(result.timestampInMilliseconds == timestamp)
    #expect(result.detections.count == 1)
    let detection = try #require(result.detections.first)
    let category = try #require(detection.categories.first)
    #expect(abs(category.score - 0.9) < 0.001)
    #expect(abs(detection.center.x - 12) < 0.01)
    #expect(abs(detection.center.y - 20) < 0.01)
    #expect(abs(detection.size.width - 8) < 0.01)
    #expect(abs(detection.size.height - 4) < 0.01)
    #expect(abs(detection.rotation - 0.25) < 0.01)
  }

  @Test func yoloRunsImageAndVideoInference() throws {
    let frame = try image()
    var options = try YoloObjectDetectorOptions(
      baseOptions: baseOptions("yolo"), scoreThreshold: 0.5, numClasses: 1)
    let imageDetector = try YoloObjectDetector(options: options)
    try checkYOLO(imageDetector.detect(image: frame), timestamp: 0)

    options.runningMode = .video
    let videoDetector = try YoloObjectDetector(options: options)
    try checkYOLO(
      videoDetector.detect(videoFrame: frame, timestampInMilliseconds: 42), timestamp: 42)
  }

  @Test func orientedRunsImageAndVideoInference() throws {
    let frame = try image()
    var options = try OrientedObjectDetectorOptions(
      baseOptions: baseOptions("oriented"), scoreThreshold: 0.5, numClasses: 1)
    let imageDetector = try OrientedObjectDetector(options: options)
    try checkOriented(imageDetector.detect(image: frame), timestamp: 0)

    options.runningMode = .video
    let videoDetector = try OrientedObjectDetector(options: options)
    try checkOriented(
      videoDetector.detect(videoFrame: frame, timestampInMilliseconds: 42), timestamp: 42)
  }

  @Test func yoloDeliversLiveStreamDetection() async throws {
    guard #available(iOS 16.0, *) else {
      throw RuntimeTestError.liveStreamCollectorRequiresIOS16
    }
    let collector = LiveStreamCollector<LiveStreamEvent<ObjectDetectorResult>>()
    let options = try YoloObjectDetectorOptions(
      baseOptions: baseOptions("yolo"), runningMode: .liveStream, scoreThreshold: 0.5,
      numClasses: 1,
      liveStreamResultHandler: { result, timestamp in
        collector.record(.init(outcome: result, timestampInMilliseconds: timestamp))
      })
    let detector = try YoloObjectDetector(options: options)
    try detector.detectAsync(image: image(), timestampInMilliseconds: 42)
    let event = try await collector.next()
    try withExtendedLifetime(detector) {
      #expect(event.timestampInMilliseconds == 42)
      try checkYOLO(event.outcome.get(), timestamp: 42)
    }
  }

  @Test func orientedDeliversLiveStreamDetection() async throws {
    guard #available(iOS 16.0, *) else {
      throw RuntimeTestError.liveStreamCollectorRequiresIOS16
    }
    let collector = LiveStreamCollector<LiveStreamEvent<OrientedObjectDetectorResult>>()
    let options = try OrientedObjectDetectorOptions(
      baseOptions: baseOptions("oriented"), runningMode: .liveStream, scoreThreshold: 0.5,
      numClasses: 1,
      liveStreamResultHandler: { result, timestamp in
        collector.record(.init(outcome: result, timestampInMilliseconds: timestamp))
      })
    let detector = try OrientedObjectDetector(options: options)
    try detector.detectAsync(image: image(), timestampInMilliseconds: 42)
    let event = try await collector.next()
    try withExtendedLifetime(detector) {
      #expect(event.timestampInMilliseconds == 42)
      try checkOriented(event.outcome.get(), timestamp: 42)
    }
  }
}
