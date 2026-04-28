================================================================================
                    CS 5330 - Pattern Recognition and Computer Vision
                    Project 4: Calibration and Augmented Reality
================================================================================

Name: Joseph Defendre, Sourav Das
Date: March 18 2026
Course: CS 5330 Pattern Recognition and Computer Vision
Project: Project 4: Calibration and Augmented Reality

================================================================================
                                  DESCRIPTION
================================================================================

This project implements a camera calibration and augmented reality system using
OpenCV. The project begins with checkerboard-based camera calibration, then
uses the learned intrinsic parameters to estimate camera pose in real time and
draw virtual 3D content into the scene.

The main project components are:
- Checkerboard corner detection and extraction
- Interactive calibration frame collection
- Camera intrinsic calibration with reprojection error reporting
- Real-time pose estimation with solvePnP
- 3D axes and projected board outline rendering
- A multi-colored 3D rocket virtual object
- Harris corner detection for robust feature exploration

Extensions implemented:
- Non-checkerboard image target AR using assets/new_target.jpg
- ORB feature-point tracking AR with planar target pose recovery
- Optional multi-target mode in feature_ar for assets/new_target.jpg and
  checkerboard.png

================================================================================
                            BUILDING INSTRUCTIONS
================================================================================

Prerequisites:
--------------
- OpenCV 4.x installed and accessible through pkg-config
- C++17-compatible compiler
- Make build system

Build Steps:
------------
1. Navigate to the project directory:
   cd path/to/project4-calibration-ar

2. Build all targets:
   make

3. The executables will be created in the project root:
   calibrate
   ar_overlay
   harris
   feature_ar

To rebuild only the feature AR target:
   make feature_ar

To clean the build:
   make clean

================================================================================
                             RUNNING INSTRUCTIONS
================================================================================

1. Camera Calibration (Tasks 1-3):
   ./calibrate

   Or test the checkerboard detector on the bundled image:
   ./calibrate checkerboard.png

2. Checkerboard AR Overlay (Tasks 4-6):
   ./ar_overlay

   This requires a previously saved calibration file:
   data/calibration.yml

3. Harris Corner Detector (Task 7):
   ./harris

   Or test on the bundled fiducial image:
   ./harris fiducial_pattern.jpeg

4. Feature / Image Target AR (Extensions):
   ./feature_ar

   By default this uses:
   assets/new_target.jpg

   You can also provide a specific reference target:
   ./feature_ar assets/new_target.jpg
   ./feature_ar checkerboard.png
   ./feature_ar fiducial_pattern.jpeg

   Multi-target auto mode:
   ./feature_ar --auto

================================================================================
                              KEYBOARD CONTROLS
================================================================================

calibrate:
----------
   Key     Action
   ---     ------
   s       Save current checkerboard detection for calibration
   c       Run calibration (requires at least 5 saved frames)
   w       Write calibration to data/calibration.yml
   q       Quit

ar_overlay:
-----------
   Key     Action
   ---     ------
   s       Save screenshot to assets/
   q       Quit

harris:
-------
   Key     Action
   ---     ------
   + / =   Increase Harris threshold
   - / _   Decrease Harris threshold
   b       Cycle block size
   k       Cycle Sobel aperture size
   s       Save screenshot to assets/
   q       Quit

feature_ar:
-----------
   Key     Action
   ---     ------
   s       Save screenshot to assets/
   q       Quit

================================================================================
                               FILE STRUCTURE
================================================================================

Source Files:
- src/calibration.cpp         - Main program for Tasks 1-3
- src/ar_overlay.cpp          - Main program for Tasks 4-6
- src/harris.cpp              - Main program for Task 7
- src/feature_ar.cpp          - Extension program for feature/image-target AR
- src/calibration_utils.cpp   - Checkerboard detection and calibration I/O
- src/virtual_object.cpp      - 3D rocket, axes, and projected outline drawing

Header Files:
- include/calibration_utils.h - Checkerboard/calibration utility declarations
- include/virtual_object.h    - Virtual object and overlay declarations

Build / Config Files:
- Makefile                    - Build configuration
- .clangd                     - clangd include-path configuration
- .vscode/c_cpp_properties.json - VS Code IntelliSense include configuration

Important Data / Assets:
- checkerboard.png            - Checkerboard target image
- fiducial_pattern.jpeg       - Feature-rich planar target used for testing
- assets/new_target.jpg       - Custom non-checkerboard image target
- data/calibration.yml        - Saved camera intrinsic calibration
- data/calibration_sample_*.yml - Saved calibration correspondences
- assets/*.png                - Saved screenshots and report images
- report.html                 - Project report source
- README.md                   - Markdown project overview

Executables After Build:
- calibrate
- ar_overlay
- harris
- feature_ar

================================================================================
                              TIME TRAVEL DAYS
================================================================================

Time travel days used: 0

================================================================================
                              ACKNOWLEDGEMENTS
================================================================================

- Claude (Anthropic)
  Used as a generative AI assistant for help with the debugging, and understanding the concepts.

- OpenCV Documentation
  Reference for camera calibration, checkerboard detection, feature matching,
  homography estimation, optical flow, solvePnP, and projectPoints.

- OpenCV Tutorials and Example Workflows
  Helpful for understanding the overall calibration pipeline and the practical
  use of OpenCV functions for feature detection, matching, and pose recovery.

- CS 5330 Course Materials
  Project specification and course guidance for calibration, pose estimation,
  and augmented reality tasks.

- Professor Bruce Maxwell
  Provided the checkerboard target image and assignment framework.

================================================================================
