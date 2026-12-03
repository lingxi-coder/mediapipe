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
package import third_party_mediapipe_tasks_c_vision_oriented_object_detector_oriented_object_detector_lib

#if !MEDIAPIPE_SINGLE_MODULE
  @_exported import MediaPipeTasksComponents
#endif

/// Rotated detections produced by `OrientedObjectDetector`.
public struct OrientedObjectDetectorResult: Sendable, Equatable, Hashable {
  public let detections: [OrientedDetection]
  public let timestampInMilliseconds: Int

  public init(detections: [OrientedDetection], timestampInMilliseconds: Int) {
    self.detections = detections
    self.timestampInMilliseconds = timestampInMilliseconds
  }

  package init(cResult: MpOrientedObjectDetectorResult, timestampInMilliseconds: Int) {
    self.detections = Array(
      cArray: cResult.detections, count: cResult.detections_count,
      transform: OrientedDetection.init
    )
    self.timestampInMilliseconds = timestampInMilliseconds
  }
}
