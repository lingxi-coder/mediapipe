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
package import third_party_mediapipe_tasks_c_vision_yolo_object_detector_yolo_object_detector_lib

#if !MEDIAPIPE_SINGLE_MODULE
  @_exported import MediaPipeTasksCore
  @_exported import MediaPipeTasksVisionCore
  @_exported import MediaPipeTasksObjectDetector
#endif

/// Configuration options for the MediaPipe `YoloObjectDetector` task.
public struct YoloObjectDetectorOptions: Sendable {
  /// Tensor output layout of the model.
  public enum Layout: Int32, Sendable {
    case channelsFirst = 1
    case channelsLast = 2
  }

  /// A tile specified by its normalized center and dimensions.
  public struct TileRect: Sendable {
    public let xCenter: Float
    public let yCenter: Float
    public let width: Float
    public let height: Float

    public init(xCenter: Float, yCenter: Float, width: Float, height: Float) {
      self.xCenter = xCenter
      self.yCenter = yCenter
      self.width = width
      self.height = height
    }
  }

  /// Grid or explicit tiles for large images.
  public struct TilingOptions: Sendable {
    public var tileRows = 1
    public var tileCols = 1
    public var tileOverlapFraction: Float = 0
    public var explicitTiles: [TileRect] = []
    public var tileLocalNMSIOUThreshold: Float = 0
    public var maxDetectionsAfterTileNMS = 0

    /// Uses motion to schedule inferred tiles in video and live stream.
    public var enableMotionScheduling = false

    /// Caps inferred tiles per scheduled frame. Zero keeps all scheduled tiles.
    public var maxScheduledTiles = 0

    public init() {}
  }

  /// Tracker configuration for tiled video and live stream.
  public struct TrackingOptions: Sendable {
    public enum TrackerType: Int32, Sendable {
      case boxTracker = 1
      case boTSORT = 2
    }

    public var trackerType: TrackerType = .boxTracker
    public var trackHighThreshold: Float = 0.6
    public var trackLowThreshold: Float = 0.1
    public var newTrackThreshold: Float = 0.7
    public var trackBuffer = 30
    public var matchThreshold: Float = 0.7
    public var enableGMC = false
    public var nominalFrameRate = 30

    public init() {}
  }

  /// Live-stream results delivered on a serial queue.
  public typealias LiveStreamResultHandler =
    @Sendable (Result<ObjectDetectorResult, any Error>, _ timestampInMilliseconds: Int) -> Void

  public var baseOptions: BaseOptions
  public var runningMode: VisionRunningMode
  public var displayNamesLocale: String
  public var maxResults: Int
  public var scoreThreshold: Float
  public var categoryAllowlist: [String]
  public var categoryDenylist: [String]

  /// IoU threshold for non-maximum suppression.
  public var iouThreshold: Float

  public var layout: Layout
  public var numClasses: Int
  public var tilingOptions: TilingOptions
  public var trackingOptions: TrackingOptions
  public var liveStreamResultHandler: LiveStreamResultHandler?

  public init(
    baseOptions: BaseOptions = BaseOptions(),
    runningMode: VisionRunningMode = .image,
    displayNamesLocale: String = "en",
    maxResults: Int = -1,
    scoreThreshold: Float = 0,
    categoryAllowlist: [String] = [],
    categoryDenylist: [String] = [],
    iouThreshold: Float = 0.45,
    layout: Layout = .channelsFirst,
    numClasses: Int = 0,
    tilingOptions: TilingOptions = TilingOptions(),
    trackingOptions: TrackingOptions = TrackingOptions(),
    liveStreamResultHandler: LiveStreamResultHandler? = nil
  ) {
    self.baseOptions = baseOptions
    self.runningMode = runningMode
    self.displayNamesLocale = displayNamesLocale
    self.maxResults = maxResults
    self.scoreThreshold = scoreThreshold
    self.categoryAllowlist = categoryAllowlist
    self.categoryDenylist = categoryDenylist
    self.iouThreshold = iouThreshold
    self.layout = layout
    self.numClasses = numClasses
    self.tilingOptions = tilingOptions
    self.trackingOptions = trackingOptions
    self.liveStreamResultHandler = liveStreamResultHandler
  }

  /// Calls `body` with C options and buffers borrowed only for the call.
  package func withCOptions<Result>(
    _ body: (UnsafeMutablePointer<MpYoloObjectDetectorOptions>) throws -> Result
  ) throws -> Result {
    guard maxResults != 0 else {
      throw TasksError.invalidArgument("maxResults must not be zero.")
    }
    guard categoryAllowlist.isEmpty || categoryDenylist.isEmpty else {
      throw TasksError.invalidArgument(
        "categoryAllowlist and categoryDenylist are mutually exclusive.")
    }
    guard numClasses > 0 else {
      throw TasksError.invalidArgument("numClasses must be set in YoloObjectDetectorOptions.")
    }
    guard let cMaxResults = Int32(exactly: maxResults),
      let cNumClasses = Int32(exactly: numClasses),
      let maxDetections = Int32(exactly: tilingOptions.maxDetectionsAfterTileNMS),
      let trackBuffer = Int32(exactly: trackingOptions.trackBuffer),
      let frameRate = Int32(exactly: trackingOptions.nominalFrameRate),
      let explicitTilesCount = UInt32(exactly: tilingOptions.explicitTiles.count)
    else {
      throw TasksError.invalidArgument("A detector option exceeds its C integer range.")
    }
    guard tilingOptions.tileRows >= 0, tilingOptions.tileCols >= 0,
      let tileRows = Int32(exactly: tilingOptions.tileRows),
      let tileCols = Int32(exactly: tilingOptions.tileCols),
      Int64(tileRows) * Int64(tileCols) <= Int64(Int32.max)
    else {
      throw TasksError.invalidArgument("Tile dimensions and grid size must be in 0...Int32.max.")
    }
    if trackingOptions.trackerType == .boTSORT {
      guard runningMode != .image else {
        throw TasksError.invalidArgument("BoTSORT requires video or live stream mode.")
      }
      guard frameRate > 0 else {
        throw TasksError.invalidArgument("BoTSORT requires a positive nominalFrameRate.")
      }
    }

    guard let scheduledTiles = Int32(exactly: tilingOptions.maxScheduledTiles) else {
      throw TasksError.invalidArgument("maxScheduledTiles exceeds the Int32 range.")
    }
    if tilingOptions.enableMotionScheduling && runningMode == .image {
      throw TasksError.invalidArgument("Motion scheduling requires video or live stream mode.")
    }

    let cTiles: [MpTileRect] = tilingOptions.explicitTiles.map {
      MpTileRect(x_center: $0.xCenter, y_center: $0.yCenter, width: $0.width, height: $0.height)
    }
    let cTracking = MpTrackingOptions(
      tracker_type: trackingOptions.trackerType.rawValue,
      track_high_threshold: trackingOptions.trackHighThreshold,
      track_low_threshold: trackingOptions.trackLowThreshold,
      new_track_threshold: trackingOptions.newTrackThreshold,
      track_buffer: trackBuffer,
      match_threshold: trackingOptions.matchThreshold,
      enable_gmc: trackingOptions.enableGMC,
      nominal_frame_rate: frameRate
    )
    return try baseOptions.withCOptions { cBaseOptions in
      try cTiles.withUnsafeBufferPointer { tiles in
        var cTiling = MpTilingOptions()
        cTiling.tile_rows = tileRows
        cTiling.tile_cols = tileCols
        cTiling.tile_overlap_fraction = tilingOptions.tileOverlapFraction
        cTiling.explicit_tiles = tiles.baseAddress
        cTiling.explicit_tiles_count = explicitTilesCount
        cTiling.tile_local_nms_iou_threshold = tilingOptions.tileLocalNMSIOUThreshold
        cTiling.max_detections_after_tile_nms = maxDetections
        cTiling.enable_motion_scheduling = tilingOptions.enableMotionScheduling
        cTiling.max_scheduled_tiles = scheduledTiles

        return try displayNamesLocale.withCString { locale in
          try categoryAllowlist.withCStringArray { allowlist, allowlistCount in
            try categoryDenylist.withCStringArray { denylist, denylistCount in
              var cOptions = MpYoloObjectDetectorOptions()
              cOptions.base_options = cBaseOptions
              cOptions.running_mode = runningMode.cRunningMode
              cOptions.display_names_locale = locale
              cOptions.max_results = cMaxResults
              cOptions.score_threshold = scoreThreshold
              cOptions.category_allowlist = allowlist
              cOptions.category_allowlist_count = allowlistCount
              cOptions.category_denylist = denylist
              cOptions.category_denylist_count = denylistCount
              cOptions.iou_threshold = iouThreshold
              cOptions.layout = layout.rawValue
              cOptions.num_classes = cNumClasses
              cOptions.tiling = cTiling
              cOptions.tracking = cTracking
              return try withUnsafeMutablePointer(to: &cOptions, body)
            }
          }
        }
      }
    }
  }
}
