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

**Controls:**
- `s` - Save current frame for calibration (need 5+ frames)
- `c` - Run calibration
- `w` - Write calibration to file
- `q` - Quit

### ar_overlay (Tasks 4-6)
Augmented reality overlay. Loads calibration, estimates camera pose, and draws 3D axes + virtual house on the checkerboard.

```bash
./ar_overlay
```

**Controls:**
- `s` - Save screenshot
- `q` - Quit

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
