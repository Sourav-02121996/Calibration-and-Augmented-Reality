/**
 * @file ar_overlay.cpp
 *
 * Authors: Joseph Defendre,
 *          Sourav Das
 *
 * Date: March 16, 2026
 *
 * @brief Main program for Tasks 4-6: pose estimation, 3D axes, and virtual object overlay.
 *
 * Loads a previously saved camera calibration, opens the webcam, and for every
 * frame where the checkerboard target is visible:
 *   - Estimates the board-to-camera pose with solvePnP
 *   - Prints rotation and translation vectors to the console
 *   - Draws 3D coordinate axes at the board origin
 *   - Draws a 3D virtual rocket floating above the board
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

/** Draw colours for live HUD text. */
static const cv::Scalar kGreen(0, 255, 0);
static const cv::Scalar kRed(0, 0, 255);
static const cv::Scalar kYellow(0, 255, 255);

/**
 * @brief Formats a 3-vector cv::Mat as "[x, y, z]".
 */
static std::string formatVec3(const cv::Mat &vec) {
    cv::Mat rowVec = vec.reshape(1, 1);

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3)
        << "[" << rowVec.at<double>(0, 0)
        << ", " << rowVec.at<double>(0, 1)
        << ", " << rowVec.at<double>(0, 2) << "]";
    return oss.str();
}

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
    capture.set(cv::CAP_PROP_BUFFERSIZE, 1);
    capture.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    capture.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
    capture.set(cv::CAP_PROP_FPS, 30);

    // Pre-compute the 3D world points for the checkerboard (z = 0 plane)
    std::vector<cv::Vec3f> worldPoints = generateWorldPoints();

    cv::Mat frame;
    std::cout << "\nPress 's' to save a screenshot, 'q' to quit.\n" << std::endl;
    std::cout << "Requested webcam preview size: 1280x720" << std::endl;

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
            bool poseFound = cv::solvePnP(worldPoints, corners, cameraMatrix,
                                          distCoeffs, rvec, tvec, false,
                                          cv::SOLVEPNP_ITERATIVE);

            if (poseFound) {
                // Print rotation and translation to console
                std::cout << "rvec: " << formatVec3(rvec)
                          << "  tvec: " << formatVec3(tvec) << std::endl;

                // ---- Draw 3D axes at board origin ----
                drawAxes(frame, rvec, tvec, cameraMatrix, distCoeffs);

                // ---- Draw projected board outline for Task 5 ----
                drawProjectedBoardOutline(frame, rvec, tvec,
                                          cameraMatrix, distCoeffs);

                // ---- Draw virtual rocket ----
                drawVirtualObject(frame, rvec, tvec, cameraMatrix, distCoeffs);

                // HUD: target detected
                cv::putText(frame, "Target DETECTED", cv::Point(10, 30),
                            cv::FONT_HERSHEY_SIMPLEX, 0.8, kGreen, 2);
                cv::putText(frame, "Corners: " + std::to_string(corners.size()),
                            cv::Point(10, 60), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                            kYellow, 2);
                cv::putText(frame, "rvec: " + formatVec3(rvec),
                            cv::Point(10, 90), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                            kYellow, 2);
                cv::putText(frame, "tvec: " + formatVec3(tvec),
                            cv::Point(10, 120), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                            kYellow, 2);
            } else {
                cv::putText(frame, "solvePnP failed", cv::Point(10, 30),
                            cv::FONT_HERSHEY_SIMPLEX, 0.8, kRed, 2);
            }
        } else {
            // HUD: target not detected
            cv::putText(frame, "Target not detected", cv::Point(10, 30),
                        cv::FONT_HERSHEY_SIMPLEX, 0.8,
                        kRed, 2);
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
