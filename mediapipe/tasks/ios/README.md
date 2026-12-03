# Building the Swift Vision SDK

The development checkout includes `YoloObjectDetector` and `OrientedObjectDetector` in
the Swift `MediaPipeTasksVision` module. Both use the existing native detector graph
and support image, video and live stream modes. Configure tiled inference and
tracking through the detector options. Detections expose an optional `trackID`.

Build the iOS C XCFramework from the repository root on a Mac with Xcode.

```sh
bazel build --config=ios -c opt --apple_generate_dsym=false \
  --define OPENCV=source //mediapipe/tasks/c:MediaPipeTasksVisionC
```

Extract the XCFramework from the Bazel output and build the Swift XCFramework
with Swift 6. Embed both frameworks in the app. The root SwiftPM manifest points
to published upstream binaries. Use the locally built pair to access the
development detectors.

```sh
python3 mediapipe/tasks/ios/build_swift_vision.py \
  --vision-c /path/to/MediaPipeTasksVisionC.xcframework \
  --output /path/to/MediaPipeTasksVision.xcframework
```

Existing iOS callers can create either detector with a model path and class count.

```swift
import MediaPipeTasksVision

let detector = try YoloObjectDetector(modelPath: modelPath, numClasses: 80)
let detections = try detector.detect(image: image).detections

let rotatedDetector = try OrientedObjectDetector(modelPath: rotatedModelPath, numClasses: 15)
let rotatedDetections = try rotatedDetector.detect(image: image).detections
```

Compile the Swift module and type-check the regression tests with the iOS
simulator SDK without building native dependencies.

```sh
python3 mediapipe/tasks/ios/build_swift_vision.py --check
```
