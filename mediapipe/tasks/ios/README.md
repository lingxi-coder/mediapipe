# Building the Swift Vision SDK

The dev package includes `YoloObjectDetector` and `OrientedObjectDetector` in
`MediaPipeTasksVision`. Both use the native C++ detector graphs and support image,
video, and live-stream modes. The public build includes the Vision tasks whose C
implementations ship in this repository.

## Build and use the package

Build the native iOS XCFramework on a Mac with Xcode and CMake 3.24.4 on `PATH`.
OpenCV 4.5.3 uses CMake for its Xcode project. [CMake 3.24.4 release](https://github.com/Kitware/CMake/releases/tag/v3.24.4)

```sh
bazel build --config=ios -c opt --apple_generate_dsym=false \
  --define OPENCV=source //mediapipe/tasks/c:MediaPipeTasksVisionC
```

Extract `MediaPipeTasksVisionC.xcframework` from the Bazel output archive. Then
build and stage the two frameworks for the root Swift package.

```sh
python3 mediapipe/tasks/ios/build_swift_vision.py \
  --vision-c /path/to/MediaPipeTasksVisionC.xcframework
```

Add this checkout as a local Swift package in Xcode and select the
`MediaPipeTasksVision` product. The product loads both frameworks from
`ios-artifacts`.

```swift
import MediaPipeTasksVision

let detector = try YoloObjectDetector(modelPath: modelPath, numClasses: 80)
let detections = try detector.detect(image: image).detections

let rotatedDetector = try OrientedObjectDetector(modelPath: rotatedModelPath, numClasses: 15)
let rotatedDetections = try rotatedDetector.detect(image: image).detections
```

## Verify the SDK

Run the Swift package tests on an iOS 17 or newer simulator after staging the
frameworks. The bundled synthetic TFLite models exercise image inference, video
timestamps, and live-stream results through the C API.

```sh
xcodebuild test -scheme MediaPipeTasks \
  -destination 'platform=iOS Simulator,id=SIMULATOR_UDID'
```

For a source-only check without the native build, run
`python3 mediapipe/tasks/ios/build_swift_vision.py --check`.

The C and Python bindings use the current C ABI. Build the native library and
bindings from the same checkout.
