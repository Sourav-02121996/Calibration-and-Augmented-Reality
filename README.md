# Project 4: Calibration and Augmented Reality

**Authors:** Joseph Defendre, Sourav Das
**Course:** CS 5330 - Pattern Recognition and Computer Vision
**Date:** Spring 2026

## Overview

Camera calibration and augmented reality system using OpenCV. Detects a 9x6 checkerboard pattern, calibrates the camera, estimates pose in real time, and renders virtual 3D objects that track with the target.

## Building

```bash
make
```

Requires OpenCV 4 installed and accessible via `pkg-config`.

## Programs

### calibrate (Tasks 1-3)
Camera calibration tool. Detects checkerboard corners, collects calibration images, and computes camera intrinsics.

```bash
./calibrate
```

Or run Task 1 against the bundled static checkerboard image:

```bash
./calibrate checkerboard.png
```

**Controls:**
- `s` - Save current frame for calibration (need 5+ frames)
- `c` - Run calibration and print the initial/final matrices plus reprojection error
- `w` - Write calibration to `data/calibration.yml`
- `q` - Quit

When you press `s`, the program stores the last successful checkerboard detection in memory for calibration, writes an annotated image to `assets/calibration_N.png`, and writes the matching 2D/3D sample data to `data/calibration_sample_N.yml`.
When you press `c`, the program requires at least 5 saved views, initializes a `CV_64FC1` 3x3 camera matrix at the image center, estimates 5 distortion coefficients with `cv::CALIB_FIX_ASPECT_RATIO`, and reports the final reprojection error for Task 3.

### ar_overlay (Tasks 4-6)
Augmented reality overlay. Loads calibration, estimates camera pose, and draws 3D axes + a floating virtual object on the checkerboard.

```bash
./ar_overlay
```

**Controls:**
- `s` - Save screenshot
- `q` - Quit

For Task 4, `./ar_overlay` reads `data/calibration.yml`, detects the checkerboard each frame, uses `solvePnP` to estimate the camera pose, prints `rvec` and `tvec` in real time, and shows those values on screen while the target is visible.
For Task 5, it projects both 3D axes and a cyan board outline with `projectPoints`.
For Task 6, it draws a multi-colored floating rocket made from projected 3D line segments.

### harris (Task 7)
Harris corner feature detection with adjustable parameters.

```bash
./harris
```

Or run Task 7 on the bundled pattern image:

```bash
./harris fiducial_pattern.jpeg
```

**Controls:**
- `+`/`-` - Adjust detection threshold
- `b` - Cycle block size
- `k` - Cycle aperture size
- `s` - Save screenshot
- `q` - Quit

Task 7 uses Harris corners and marks local maxima of the normalized Harris response. It can run on the live webcam or on a static image pattern so different thresholds and settings can be compared directly.

### feature_ar (Uber extension 2)
Feature-point tracking AR using ORB descriptors and the intrinsic calibration
learned from the checkerboard workflow. This same program also implements the
non-checkerboard target extension by defaulting to the image target
`assets/new_target.jpg`.

```bash
./feature_ar
```

By default, `./feature_ar` uses `assets/new_target.jpg` as the planar reference
target and the live webcam as the scene input. The target should be visible in
the camera view as a printed sheet or on a display.

You can also provide a custom reference image, plus an optional scene image or
video:

```bash
./feature_ar my_target.jpg
./feature_ar my_target.jpg scene_video.mp4
./feature_ar checkerboard.png
./feature_ar --auto
```

If you provide a reference image explicitly, `feature_ar` uses only that target.
`./feature_ar --auto` enables the multi-target mode that tries both
`assets/new_target.jpg` and `checkerboard.png`.

**Controls:**
- `s` - Save screenshot
- `q` - Quit

`feature_ar` detects ORB keypoints on the reference target and the current
frame, matches descriptors with a ratio test, estimates a homography with
RANSAC, and uses the 4 target corners as a non-checkerboard image plane for
pose recovery. Once the target is acquired, optical flow tracks those corners
frame-to-frame for a more stable overlay. The program then draws the target
outline, 3D axes, and the same floating rocket used in the checkerboard AR
path.

## Video URLs
(To be added)

## Time Travel Days
None used.
