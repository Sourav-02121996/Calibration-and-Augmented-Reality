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
Augmented reality overlay. Loads calibration, estimates camera pose, and draws 3D axes + virtual house on the checkerboard.

```bash
./ar_overlay
```

**Controls:**
- `s` - Save screenshot
- `q` - Quit

For Task 4, `./ar_overlay` reads `data/calibration.yml`, detects the checkerboard each frame, uses `solvePnP` to estimate the camera pose, prints `rvec` and `tvec` in real time, and shows those values on screen while the target is visible.

### harris (Task 7)
Harris corner feature detection with adjustable parameters.

```bash
./harris
```

**Controls:**
- `+`/`-` - Adjust detection threshold
- `b` - Cycle block size
- `k` - Cycle aperture size
- `s` - Save screenshot
- `q` - Quit

## Video URLs
(To be added)

## Time Travel Days
None used.
