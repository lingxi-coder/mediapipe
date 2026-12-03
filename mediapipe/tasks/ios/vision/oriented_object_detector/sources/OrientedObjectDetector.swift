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
private import third_party_mediapipe_tasks_c_vision_oriented_object_detector_oriented_object_detector_lib

#if !MEDIAPIPE_SINGLE_MODULE
  @_exported import MediaPipeTasksComponents
  @_exported import MediaPipeTasksCore
  @_exported import MediaPipeTasksVisionCore
#endif

/// Detects objects and their rotated pixel-space bounding boxes across images, video frames, and live
/// camera streams.
///
/// - Note: `OrientedObjectDetector` is not thread-safe. Synchronize concurrent calls externally across
///   threads.
public final class OrientedObjectDetector {
  private let cDetector: MpOrientedObjectDetectorPtr
  private let runner: VisionTaskRunner
  /// Receives the live-stream results. The C task keeps an unretained pointer to it until the task
  /// has been closed.
  private let liveStreamContext: VisionLiveStreamContext<MpOrientedObjectDetectorResult>?

  /// Creates an `OrientedObjectDetector` configured with `options`.
  public init(options: OrientedObjectDetectorOptions) throws {
    let runner = try VisionTaskRunner(
      baseOptions: options.baseOptions,
      runningMode: options.runningMode,
      roiAllowed: false,
      normRectAllowed: true,
      hasLiveStreamHandler: options.liveStreamResultHandler != nil
    )
    let liveStreamContext = options.liveStreamResultHandler.map { handler in
      VisionLiveStreamContext<MpOrientedObjectDetectorResult>(
        queueLabelSuffix: "orientedObjectDetector",
        decode: { cResultPtr, _, timestampMs in
          OrientedObjectDetectorResult(
            cResult: cResultPtr.pointee, timestampInMilliseconds: timestampMs)
        },
        handler: handler
      )
    }

    var detectorPtr: MpOrientedObjectDetectorPtr?
    try withExtendedLifetime(liveStreamContext) {
      try options.withCOptions { cOptionsPtr in
        if let liveStreamContext {
          cOptionsPtr.pointee.result_callback = {
            VisionLiveStreamContext.receive(
              userData: $0, status: $1, errorMessage: $2, result: $3, image: $4, timestampMs: $5)
          }
          cOptionsPtr.pointee.result_callback_user_data = liveStreamContext.userData
        }
        try MpStatus.check(defaultMessage: "Failed to create OrientedObjectDetector.") { errorMsg in
          MpOrientedObjectDetectorCreate(cOptionsPtr, &detectorPtr, &errorMsg)
        }
      }
    }
    guard let detectorPtr else {
      throw TasksError.internalError(
        "MpOrientedObjectDetectorCreate succeeded without returning a task.")
    }
    self.cDetector = detectorPtr
    self.runner = runner
    self.liveStreamContext = liveStreamContext
  }

  /// Creates a detector in `.image` mode using a model file and its number of classes.
  public convenience init(modelPath: String, numClasses: Int) throws {
    try self.init(
      options: OrientedObjectDetectorOptions(
        baseOptions: BaseOptions(modelAssetPath: modelPath), numClasses: numClasses))
  }

  deinit {
    withExtendedLifetime(liveStreamContext) {
      _ = MpOrientedObjectDetectorClose(cDetector, nil)
    }
  }

  /// Detects objects in a standalone `image` (`.image` running mode only).
  public func detect(
    image: MPImage,
    imageProcessingOptions: ImageProcessingOptions? = nil
  ) throws -> OrientedObjectDetectorResult {
    try runner.withPreparedInput(
      image: image,
      imageProcessingOptions: imageProcessingOptions,
      expectedMode: .image
    ) { cImage, cProcessingOptions in
      var cResult = MpOrientedObjectDetectorResult()
      defer { MpOrientedObjectDetectorCloseResult(&cResult) }
      try MpStatus.check(defaultMessage: "Failed to detect objects in image.") { errorMsg in
        MpOrientedObjectDetectorDetectImage(
          cDetector, cImage, cProcessingOptions, &cResult, &errorMsg)
      }
      return OrientedObjectDetectorResult(cResult: cResult, timestampInMilliseconds: 0)
    }
  }

  /// Detects objects in a sequential `videoFrame` at monotonically increasing
  /// `timestampInMilliseconds` (`.video` running mode only).
  public func detect(
    videoFrame: MPImage,
    timestampInMilliseconds: Int,
    imageProcessingOptions: ImageProcessingOptions? = nil
  ) throws -> OrientedObjectDetectorResult {
    try runner.withPreparedInput(
      image: videoFrame,
      imageProcessingOptions: imageProcessingOptions,
      expectedMode: .video
    ) { cImage, cProcessingOptions in
      let cTimestamp = try runner.cTimestamp(timestampInMilliseconds)
      var cResult = MpOrientedObjectDetectorResult()
      defer { MpOrientedObjectDetectorCloseResult(&cResult) }
      try MpStatus.check(defaultMessage: "Failed to detect objects in video frame.") { errorMsg in
        MpOrientedObjectDetectorDetectForVideo(
          cDetector, cImage, cProcessingOptions, cTimestamp, &cResult, &errorMsg)
      }
      return OrientedObjectDetectorResult(
        cResult: cResult, timestampInMilliseconds: timestampInMilliseconds)
    }
  }

  /// Submits a live camera `image` at monotonically increasing `timestampInMilliseconds` for
  /// asynchronous result delivery (`.liveStream` running mode only).
  public func detectAsync(
    image: MPImage,
    timestampInMilliseconds: Int,
    imageProcessingOptions: ImageProcessingOptions? = nil
  ) throws {
    try runner.withPreparedInput(
      image: image,
      imageProcessingOptions: imageProcessingOptions,
      expectedMode: .liveStream
    ) { cImage, cProcessingOptions in
      let cTimestamp = try runner.cTimestamp(timestampInMilliseconds)
      try MpStatus.check(
        defaultMessage: "Failed to send live-stream frame to OrientedObjectDetector."
      ) {
        errorMsg in
        MpOrientedObjectDetectorDetectAsync(
          cDetector, cImage, cProcessingOptions, cTimestamp, &errorMsg)
      }
    }
  }
}
