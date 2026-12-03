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

import CoreGraphics
import Foundation
package import third_party_mediapipe_tasks_c_components_containers_oriented_detection_result

/// A rotated object detection in input image pixel coordinates.
public struct OrientedDetection: Sendable, Equatable {
  public let categories: [ResultCategory]
  public let center: CGPoint
  public let size: CGSize

  /// Counter-clockwise rotation, in radians.
  public let rotation: Float

  /// Persistent identifier assigned when tracking is enabled.
  public let trackID: String?

  public init(
    categories: [ResultCategory], center: CGPoint, size: CGSize, rotation: Float,
    trackID: String? = nil
  ) {
    self.categories = categories
    self.center = center
    self.size = size
    self.rotation = rotation
    self.trackID = trackID
  }

  package init(cDetection: MpOrientedDetection) {
    self.categories = Array(
      cArray: cDetection.categories, count: cDetection.categories_count,
      transform: ResultCategory.init
    )
    self.center = CGPoint(x: CGFloat(cDetection.cx), y: CGFloat(cDetection.cy))
    self.size = CGSize(width: CGFloat(cDetection.width), height: CGFloat(cDetection.height))
    self.rotation = cDetection.rotation
    self.trackID = cDetection.track_id.map { String(cString: $0) }
  }
}

extension OrientedDetection: Hashable {
  public func hash(into hasher: inout Hasher) {
    hasher.combine(categories)
    hasher.combine(center.x)
    hasher.combine(center.y)
    hasher.combine(size.width)
    hasher.combine(size.height)
    hasher.combine(rotation)
    hasher.combine(trackID)
  }
}
