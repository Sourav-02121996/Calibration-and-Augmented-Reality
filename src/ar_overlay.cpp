/**
 * @file ar_overlay.cpp
 * @brief Main program for Tasks 4-6: pose estimation, 3D axes, and virtual object overlay.
 * @author Joseph Defendre
 *
 * Loads a previously saved camera calibration, opens the webcam, and for every
 * frame where the checkerboard target is visible:
 *   - Estimates the board-to-camera pose with solvePnP
 *   - Prints rotation and translation vectors to the console
 *   - Draws 3D coordinate axes at the board origin
 *   - Draws a 3D virtual house floating above the board
 *
 * Controls:
 *   's'  -- save a screenshot to assets/
 *   'q'  -- quit
 */
#include <ctime>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "calibration_utils.h"
#include "virtual_object.h"

/** Default path to the calibration YAML file produced by the calibrate program. */
static const std::string kCalibrationPath = "data/calibration.yml";

/** Window name for the live display. */
static const std::string kWindowName = "AR Overlay";

/**
 * @brief Generates a timestamped filename for saving screenshots.
 * @return A string of the form "assets/screenshot_YYYYMMDD_HHMMSS.png".
 */
static std::string generateScreenshotFilename() {
    std::time_t now = std::time(nullptr);
    std::tm *localTime = std::localtime(&now);

    std::ostringstream oss;
    oss << "assets/screenshot_"
        << std::put_time(localTime, "%Y%m%d_%H%M%S")
        << ".png";
    return oss.str();
}

/**
 * @brief Entry point for the AR overlay application.
 * @return 0 on success, 1 on failure.
 */
int main() {
    // ---- Load calibration ----
    cv::Mat cameraMatrix, distCoeffs;
    if (!loadCalibration(kCalibrationPath, cameraMatrix, distCoeffs)) {
        std::cerr << "Error: could not load calibration from "
                  << kCalibrationPath << std::endl;
        return 1;
    }
    std::cout << "Calibration loaded successfully." << std::endl;
    std::cout << "Camera matrix:\n" << cameraMatrix << std::endl;
    std::cout << "Distortion coefficients:\n" << distCoeffs << std::endl;

    // ---- Open webcam ----
    cv::VideoCapture capture(0);
    if (!capture.isOpened()) {
        std::cerr << "Error: could not open webcam." << std::endl;
        return 1;
    }

    // Pre-compute the 3D world points for the checkerboard (z = 0 plane)
    std::vector<cv::Vec3f> worldPoints = generateWorldPoints();

    cv::Mat frame;
    std::cout << "\nPress 's' to save a screenshot, 'q' to quit.\n" << std::endl;

    while (true) {
        capture >> frame;
        if (frame.empty()) {
            std::cerr << "Warning: empty frame received." << std::endl;
            break;
        }

        // ---- Detect checkerboard ----
        std::vector<cv::Point2f> corners;
        bool found = detectCheckerboard(frame, corners);

        if (found) {
            // ---- Pose estimation via solvePnP ----
            cv::Mat rvec, tvec;
            cv::solvePnP(worldPoints, corners, cameraMatrix, distCoeffs,
                         rvec, tvec);

            // Print rotation and translation to console
            std::cout << "rvec: " << rvec.t()
                      << "  tvec: " << tvec.t() << std::endl;

            // ---- Draw 3D axes at board origin ----
            drawAxes(frame, rvec, tvec, cameraMatrix, distCoeffs);

            // ---- Draw virtual house ----
            drawVirtualObject(frame, rvec, tvec, cameraMatrix, distCoeffs);

            // HUD: target detected
            cv::putText(frame, "Target DETECTED", cv::Point(10, 30),
                        cv::FONT_HERSHEY_SIMPLEX, 0.8,
                        cv::Scalar(0, 255, 0), 2);
        } else {
            // HUD: target not detected
            cv::putText(frame, "Target not detected", cv::Point(10, 30),
                        cv::FONT_HERSHEY_SIMPLEX, 0.8,
                        cv::Scalar(0, 0, 255), 2);
        }

        // ---- Display ----
        cv::imshow(kWindowName, frame);

        // ---- Handle keypresses ----
        int key = cv::waitKey(1) & 0xFF;
        if (key == 'q') {
            std::cout << "Quitting." << std::endl;
            break;
        } else if (key == 's') {
            std::string filename = generateScreenshotFilename();
            cv::imwrite(filename, frame);
            std::cout << "Screenshot saved to " << filename << std::endl;
        }
    }

    capture.release();
    cv::destroyAllWindows();
    return 0;
}
