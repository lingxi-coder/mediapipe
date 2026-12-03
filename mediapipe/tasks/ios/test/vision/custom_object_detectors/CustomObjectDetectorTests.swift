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
import MediaPipeTasksVision
import Testing
import third_party_mediapipe_tasks_c_components_containers_detection_result
import third_party_mediapipe_tasks_c_components_containers_oriented_detection_result
import third_party_mediapipe_tasks_c_vision_oriented_object_detector_oriented_object_detector_lib
import third_party_mediapipe_tasks_c_vision_yolo_object_detector_yolo_object_detector_lib

struct CustomObjectDetectorTests {
  @Test func testYoloTilingSchedulingAndTrackingOptions() throws {
    var options = YoloObjectDetectorOptions(runningMode: .video, numClasses: 80)
    options.tilingOptions.tileRows = 2
    options.tilingOptions.tileCols = 3
    options.tilingOptions.enableMotionScheduling = true
    options.tilingOptions.maxScheduledTiles = 2
    options.trackingOptions.trackerType = .boTSORT
    options.trackingOptions.nominalFrameRate = 60
    try options.withCOptions { optionsPtr in
      let cOptions = optionsPtr.pointee
      #expect(cOptions.num_classes == 80)
      #expect(cOptions.tiling.tile_rows == 2)
      #expect(cOptions.tiling.tile_cols == 3)
      #expect(cOptions.tiling.enable_motion_scheduling)
      #expect(cOptions.tiling.max_scheduled_tiles == 2)
      #expect(cOptions.tracking.tracker_type == 2)
      #expect(cOptions.tracking.nominal_frame_rate == 60)
    }
  }

  @Test func testOrientedExplicitTilesAndSuppressionOptions() throws {
    var options = OrientedObjectDetectorOptions(classAgnosticNMS: true, numClasses: 15)
    options.tilingOptions.explicitTiles = [
      .init(xCenter: 0.25, yCenter: 0.75, width: 0.5, height: 0.5)
    ]
    try options.withCOptions { optionsPtr in
      let cOptions = optionsPtr.pointee
      #expect(cOptions.class_agnostic_nms)
      #expect(cOptions.tiling.explicit_tiles_count == 1)
      let tile = try #require(cOptions.tiling.explicit_tiles).pointee
      #expect(tile.x_center == 0.25)
      #expect(tile.y_center == 0.75)
      #expect(tile.width == 0.5)
      #expect(cOptions.tracking.tracker_type == 0)
    }
  }

  @Test func testRejectsGridOverflowAndMissingClasses() {
    var yolo = YoloObjectDetectorOptions(numClasses: 80)
    var oriented = OrientedObjectDetectorOptions(numClasses: 15)
    yolo.tilingOptions.tileRows = Int(Int32.max)
    yolo.tilingOptions.tileCols = 2
    oriented.tilingOptions.tileRows = Int(Int32.max) + 1
    let gridOverflow = #expect(throws: TasksError.self) { try yolo.withCOptions { _ in } }
    #expect(gridOverflow?.code == .invalidArgument)
    let dimensionOverflow = #expect(throws: TasksError.self) { try oriented.withCOptions { _ in } }
    #expect(dimensionOverflow?.code == .invalidArgument)
    let missingYoloClasses = #expect(throws: TasksError.self) {
      try YoloObjectDetectorOptions().withCOptions { _ in }
    }
    #expect(missingYoloClasses?.code == .invalidArgument)
    let missingOrientedClasses = #expect(throws: TasksError.self) {
      try OrientedObjectDetectorOptions().withCOptions { _ in }
    }
    #expect(missingOrientedClasses?.code == .invalidArgument)
  }

  @Test func testRejectsInvalidTrackerAndCategoryLists() {
    var yolo = YoloObjectDetectorOptions(numClasses: 80)
    yolo.trackingOptions.trackerType = .boTSORT
    let oriented = OrientedObjectDetectorOptions(
      categoryAllowlist: ["ship"], categoryDenylist: ["car"], numClasses: 15)
    var boxTracker = OrientedObjectDetectorOptions(runningMode: .video, numClasses: 15)
    boxTracker.trackingOptions.trackerType = .boxTracker
    let invalidYoloMode = #expect(throws: TasksError.self) { try yolo.withCOptions { _ in } }
    #expect(invalidYoloMode?.code == .invalidArgument)
    let conflictingCategoryLists = #expect(throws: TasksError.self) {
      try oriented.withCOptions { _ in }
    }
    #expect(conflictingCategoryLists?.code == .invalidArgument)
    let invalidOrientedTracker = #expect(throws: TasksError.self) {
      try boxTracker.withCOptions { _ in }
    }
    #expect(invalidOrientedTracker?.code == .invalidArgument)
  }

  @Test func testDetectionResultsPreserveTrackIDsAndRotatedGeometry() {
    "track-12".withCString { trackID in
      var box = MpDetection()
      box.track_id = trackID
      #expect(Detection(cDetection: box).trackID == "track-12")

      var cDetection = MpOrientedDetection()
      cDetection.cx = 13
      cDetection.cy = 27
      cDetection.width = 6
      cDetection.height = 8
      cDetection.rotation = 0.5
      cDetection.track_id = trackID
      let detection = OrientedDetection(cDetection: cDetection)
      #expect(detection.center == CGPoint(x: 13, y: 27))
      #expect(detection.size == CGSize(width: 6, height: 8))
      #expect(detection.rotation == 0.5)
      #expect(detection.trackID == "track-12")
      cDetection.track_id = nil
      #expect(OrientedDetection(cDetection: cDetection).trackID == nil)
    }
  }
}
