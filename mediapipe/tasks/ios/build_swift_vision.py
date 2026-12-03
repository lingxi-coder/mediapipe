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

"""Build the checkout's Swift Vision SDK against its MediaPipeTasksVisionC."""

import argparse
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import tempfile


IOS = Path(__file__).resolve().parent
ROOT = IOS.parents[2]
MODULE = "MediaPipeTasksVision"
C_MODULE = "MediaPipeTasksVisionC"
MIN_IOS = "15.0"
PACKAGE_ARTIFACTS = ROOT / "ios-artifacts"
# The new stroke-based InteractiveSegmenter is header-only in the public C build.
HEADER_ONLY_TASKS = {IOS / "vision/interactive_segmenter"}


def run(*args):
    subprocess.run(args, check=True)


def vision_sources():
    return sorted(
        path for section in ("common", "core", "components", "vision")
        for path in (IOS / section).rglob("*.swift")
        if not HEADER_ONLY_TASKS.intersection(path.parents)
    )


def compile_args(temp, sources):
    imports = set()
    for path in sources:
        imports.update(re.findall(
            r"^\s*(?:package |private |internal )?import (third_party_mediapipe_tasks_c_\w+)",
            path.read_text(),
            re.MULTILINE,
        ))
    headers = {
        "third_party_" + path.relative_to(ROOT).with_suffix("").as_posix().replace("/", "_"): path
        for path in (ROOT / "mediapipe/tasks/c").rglob("*.h")
    }
    modules = []
    for name in sorted(imports):
        header = headers.get(name) or headers.get(name.removesuffix("_lib"))
        if header is None:
            raise ValueError(f"No MediaPipe C header found for Swift import {name}")
        modules.append(f'module {name} {{\n  header "{header}"\n  export *\n}}')
    module_map = temp / "module.modulemap"
    module_map.write_text("\n".join(modules) + "\n")
    return [
        "-swift-version", "6", "-package-name", "MediaPipeTasks",
        "-D", "MEDIAPIPE_SINGLE_MODULE", "-module-cache-path", temp / "module-cache",
        "-Xcc", f"-I{ROOT}", "-Xcc", f"-fmodule-map-file={module_map}",
    ]


def swift_compile(target, simulator, args, *, tests=False):
    sdk = "iphonesimulator" if simulator else "iphoneos"
    sdk_path = Path(subprocess.check_output(
        ["xcrun", "--sdk", sdk, "--show-sdk-path"], text=True
    ).strip())
    test_args = []
    if tests:
        test_args.extend(["-F", sdk_path.parents[1] / "Library/Frameworks"])
        compiler = Path(subprocess.check_output(["xcrun", "--find", "swiftc"], text=True).strip())
        plugins = compiler.parents[1] / "lib/swift/host/plugins/testing"
        if plugins.is_dir():
            test_args.extend(["-plugin-path", plugins])
    run("xcrun", "--sdk", sdk, "swiftc", "-target", target, "-sdk", sdk_path, *test_args, *args)


def check_sources(temp, args, sources):
    target = "arm64-apple-ios" + MIN_IOS + "-simulator"
    swift_compile(target, True, [
        *args, "-emit-module", "-module-name", MODULE,
        "-emit-module-path", temp / (MODULE + ".swiftmodule"), *sources,
    ])
    tests = sorted((IOS / "test/vision/custom_object_detectors").glob("*.swift"))
    swift_compile("arm64-apple-ios17.0-simulator", True, [
        *args, "-I", temp, "-typecheck", "-module-name", MODULE + "Tests", *tests,
    ], tests=True)


def build_framework(temp, c_xcframework, output, args, sources):
    with (c_xcframework / "Info.plist").open("rb") as file:
        slices = plistlib.load(file)["AvailableLibraries"]
    framework_args = []
    for index, info in enumerate(slices):
        if info["SupportedPlatform"] != "ios":
            continue
        variant = info.get("SupportedPlatformVariant")
        if variant not in (None, "simulator"):
            continue
        simulator = variant == "simulator"
        directory = temp / f"slice-{index}"
        framework = directory / (MODULE + ".framework")
        modules = framework / "Modules" / (MODULE + ".swiftmodule")
        modules.mkdir(parents=True)
        c_framework = (c_xcframework / info["LibraryIdentifier"] / info["LibraryPath"]).resolve()
        if not c_framework.is_relative_to(c_xcframework) or c_framework.name != f"{C_MODULE}.framework":
            raise ValueError(f"Invalid Vision C framework slice: {c_framework}")
        binaries = []
        for arch in info["SupportedArchitectures"]:
            if arch not in {"arm64", "x86_64"}:
                raise ValueError(f"Unsupported iOS architecture: {arch}")
            triple = f"{arch}-apple-ios" + ("-simulator" if simulator else "")
            target = f"{arch}-apple-ios{MIN_IOS}" + ("-simulator" if simulator else "")
            binary = directory / f"{MODULE}-{arch}"
            swift_compile(target, simulator, [
                *args, "-O", "-parse-as-library", "-emit-library",
                "-enable-library-evolution", "-module-name", MODULE,
                "-emit-module-path", modules / (triple + ".swiftmodule"),
                "-emit-module-interface-path", modules / (triple + ".swiftinterface"),
                "-F", c_framework.parent, "-framework", C_MODULE,
                "-Xlinker", "-install_name", "-Xlinker", f"@rpath/{MODULE}.framework/{MODULE}",
                "-o", binary, *sources,
            ])
            binaries.append(binary)
        run("xcrun", "lipo", "-create", *binaries, "-output", framework / MODULE)
        with (framework / "Info.plist").open("wb") as file:
            plistlib.dump({
                "CFBundleIdentifier": "com.lingxi.mediapipe.tasks.vision",
                "CFBundleName": MODULE,
                "CFBundleExecutable": MODULE,
                "CFBundlePackageType": "FMWK",
                "CFBundleShortVersionString": "1.0",
                "CFBundleVersion": "1",
                "CFBundleSupportedPlatforms": ["iPhoneSimulator" if simulator else "iPhoneOS"],
                "MinimumOSVersion": MIN_IOS,
            }, file)
        shutil.copyfile(IOS / "PrivacyInfo.xcprivacy.template", framework / "PrivacyInfo.xcprivacy")
        framework_args.extend(["-framework", framework])
    if not framework_args:
        raise ValueError("The C XCFramework must have at least one iOS slice.")
    run("xcodebuild", "-create-xcframework", *framework_args, "-output", output)


def stage_package(temp, vision_c, args, sources):
    staging = temp / "package"
    staging.mkdir()
    c_framework = staging / f"{C_MODULE}.xcframework"
    shutil.copytree(vision_c, c_framework, symlinks=True)
    build_framework(temp, c_framework, staging / f"{MODULE}.xcframework", args, sources)

    previous = temp / "previous-package"
    if PACKAGE_ARTIFACTS.is_dir():
        PACKAGE_ARTIFACTS.rename(previous)
    try:
        staging.rename(PACKAGE_ARTIFACTS)
    except OSError:
        if previous.exists():
            previous.rename(PACKAGE_ARTIFACTS)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Compile Swift sources and type-check unit tests.")
    mode.add_argument(
        "--vision-c", type=Path, help="Build the dev Swift package from a local Vision C XCFramework."
    )
    options = parser.parse_args()
    sources = vision_sources()
    # Keep the staged package on the same filesystem as its final directory.
    temp_parent = None if options.check else ROOT
    with tempfile.TemporaryDirectory(prefix=".mediapipe-swift-vision-", dir=temp_parent) as work:
        temp = Path(work)
        args = compile_args(temp, sources)
        if options.check:
            check_sources(temp, args, sources)
        else:
            stage_package(temp, options.vision_c.resolve(), args, sources)


if __name__ == "__main__":
    main()
