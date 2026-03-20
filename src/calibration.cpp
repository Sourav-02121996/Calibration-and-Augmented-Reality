/**
 * @file calibration.cpp
 *
 * Authors: Joseph Defendre,
 *          Sourav Das
 *
 * Date: March 16, 2026
 *
 * @brief Main program for camera calibration (Tasks 1-3).
 *
 * Opens either a live webcam feed or a single input image and allows the user
 * to detect a checkerboard target, collect calibration frames, run camera
 * calibration, and save/load the result.
 *
 * Key bindings:
 *   s - Save current corners for calibration (minimum 5 frames required)
 *   c - Run camera calibration with the saved frames
 *   w - Write calibration to data/calibration.yml
 *   q - Quit
 *
 */

#include "calibration_utils.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

/** Path where calibration images are stored. */
static const std::string ASSETS_DIR = "assets/";

/** Path where calibration YAML is stored. */
static const std::string CALIBRATION_FILE = "data/calibration.yml";

/** Prefix used for Task 2 sample metadata files. */
static const std::string CALIBRATION_SAMPLE_PREFIX = "data/calibration_sample_";

/** Minimum number of frames required before calibration can run. */
static const int MIN_CALIBRATION_FRAMES = 5;

/** Number of distortion coefficients estimated during calibration. */
static const int DISTORTION_COEFF_COUNT = 5;

/** Number of internal corners expected for the project checkerboard target. */
static const int EXPECTED_CORNER_COUNT =
    CHECKERBOARD_SIZE.width * CHECKERBOARD_SIZE.height;

/** Draw colours for HUD text. */
static const cv::Scalar GREEN(0, 255, 0);
static const cv::Scalar RED(0, 0, 255);
static const cv::Scalar YELLOW(0, 255, 255);
static const cv::Scalar CYAN(255, 200, 0);

/**
 * @brief Formats a 2D point as "(x, y)" with one decimal place.
 */
static std::string formatCornerPoint(const cv::Point2f &point)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1)
        << "(" << point.x << ", " << point.y << ")";
    return oss.str();
}

/**
 * @brief Logs a successful corner extraction once per newly detected board pose.
 */
static void logCornerExtraction(const std::vector<cv::Point2f> &corners,
                                const cv::Point2f &lastLoggedCorner,
                                bool forceLog)
{
    if (corners.empty()) {
        return;
    }

    const cv::Point2f &firstCorner = corners.front();
    float dx = firstCorner.x - lastLoggedCorner.x;
    float dy = firstCorner.y - lastLoggedCorner.y;
    bool movedEnough = std::sqrt(dx * dx + dy * dy) >= 5.0f;

    if (forceLog || movedEnough) {
        std::cout << "Detected " << corners.size()
                  << " corners. First corner: "
                  << formatCornerPoint(firstCorner) << std::endl;
    }
}

/**
 * @brief Prints a calibration matrix/vector pair with a heading.
 */
static void printCalibrationState(const std::string &heading,
                                  const cv::Mat &cameraMatrix,
                                  const cv::Mat &distCoeffs)
{
    std::cout << heading << std::endl;
    std::cout << "Camera Matrix:\n" << cameraMatrix << std::endl;
    std::cout << "Distortion Coefficients:\n" << distCoeffs.t() << std::endl;
}

/**
 * @brief Entry point for the calibration program.
 * @return 0 on success, 1 on failure.
 */
int main(int argc, char *argv[])
{
    bool useStaticImage = argc > 1;
    std::string imagePath;
    cv::Mat staticImage;
    cv::VideoCapture capture;

    if (useStaticImage) {
        imagePath = argv[1];
        staticImage = cv::imread(imagePath);
        if (staticImage.empty()) {
            std::cerr << "Error: Could not load image: " << imagePath
                      << std::endl;
            return 1;
        }
    } else {
        capture.open(0);
        if (!capture.isOpened()) {
            std::cerr << "Error: Could not open webcam." << std::endl;
            return 1;
        }

        // Reduce end-to-end latency by keeping the driver queue shallow and
        // requesting a more modest preview size.
        capture.set(cv::CAP_PROP_BUFFERSIZE, 1);
        capture.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
        capture.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
        capture.set(cv::CAP_PROP_FPS, 30);
    }

    // Ensure output directories exist
    std::filesystem::create_directories(ASSETS_DIR);
    std::filesystem::create_directories("data/");

    // Storage for calibration data
    std::vector<std::vector<cv::Vec3f>> pointList;   // 3D world points per frame
    std::vector<std::vector<cv::Point2f>> cornerList; // 2D image corners per frame

    // Calibration results
    cv::Mat cameraMatrix;
    cv::Mat distCoeffs;
    bool calibrated = false;
    double reprojError = 0.0;
    std::vector<cv::Mat> calibrationRvecs;
    std::vector<cv::Mat> calibrationTvecs;

    int savedImageCount = 0;
    int frameCount = 0;
    bool hadDetectionInPreviousFrame = false;
    bool hasLastSuccessfulDetection = false;
    cv::Point2f lastLoggedFirstCorner(-1000.0f, -1000.0f);
    cv::Mat lastDetectedFrame;
    std::vector<cv::Point2f> lastDetectedCorners;

    std::cout << "Camera Calibration - Tasks 1-3" << std::endl;
    if (useStaticImage) {
        std::cout << "  input image: " << imagePath << std::endl;
    } else {
        std::cout << "  input: default webcam" << std::endl;
        std::cout << "  requested preview size: 1280x720" << std::endl;
    }
    std::cout << "  s - Save frame corners for calibration" << std::endl;
    std::cout << "  c - Calibrate camera (need >= " << MIN_CALIBRATION_FRAMES << " frames)" << std::endl;
    std::cout << "  w - Write calibration to " << CALIBRATION_FILE << std::endl;
    std::cout << "  q - Quit" << std::endl;
    std::cout << "  calibration flags: FIX_ASPECT_RATIO, "
              << DISTORTION_COEFF_COUNT
              << " distortion coefficients" << std::endl;

    cv::Mat frame;
    while (true) {
        if (useStaticImage) {
            frame = staticImage.clone();
        } else {
            capture >> frame;
        }
        if (frame.empty()) {
            std::cerr << "Error: Empty frame from input source." << std::endl;
            break;
        }
        frameCount++;

        // Detect checkerboard corners in the current frame
        std::vector<cv::Point2f> corners;
        bool found = detectCheckerboard(frame, corners);
        if (found) {
            hasLastSuccessfulDetection = true;
            lastDetectedFrame = frame.clone();
            lastDetectedCorners = corners;
            logCornerExtraction(corners, lastLoggedFirstCorner,
                                !hadDetectionInPreviousFrame);
            lastLoggedFirstCorner = corners.front();
        } else if (hadDetectionInPreviousFrame) {
            std::cout << "Checkerboard lost." << std::endl;
        }
        hadDetectionInPreviousFrame = found;

        // Draw detected corners on the display frame
        cv::Mat displayFrame = frame.clone();
        cv::drawChessboardCorners(displayFrame, CHECKERBOARD_SIZE, corners, found);

        // Overlay status text
        std::string frameText = "Frame: " + std::to_string(frameCount);
        std::string savedText = "Saved: " + std::to_string(savedImageCount) +
                                "/" + std::to_string(MIN_CALIBRATION_FRAMES);
        std::string statusText = found ? "Checkerboard DETECTED" : "Checkerboard not found";
        std::string cornersText = "Corners: " + std::to_string(corners.size()) +
                                  "/" + std::to_string(EXPECTED_CORNER_COUNT);
        std::string firstCornerText = found
            ? "First corner: " + formatCornerPoint(corners.front())
            : "First corner: n/a";

        cv::putText(displayFrame, frameText, cv::Point(10, 25),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, GREEN, 2);
        cv::putText(displayFrame, savedText, cv::Point(10, 55),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, GREEN, 2);
        cv::putText(displayFrame, statusText, cv::Point(10, 85),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7,
                    found ? GREEN : RED, 2);
        cv::putText(displayFrame, cornersText, cv::Point(10, 115),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7,
                    found ? YELLOW : RED, 2);
        cv::putText(displayFrame, firstCornerText, cv::Point(10, 145),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7,
                    found ? YELLOW : RED, 2);

        if (!found && hasLastSuccessfulDetection) {
            cv::putText(displayFrame, "Using last valid detection for [s] save",
                        cv::Point(10, 175), cv::FONT_HERSHEY_SIMPLEX, 0.65,
                        YELLOW, 2);
        }

        if (calibrated) {
            std::string convergenceText = "Reprojection Error: " +
                                          std::to_string(reprojError);
            cv::putText(displayFrame, convergenceText, cv::Point(10, 205),
                        cv::FONT_HERSHEY_SIMPLEX, 0.7, CYAN, 2);
        }

        cv::imshow("Camera Calibration", displayFrame);

        // Handle key presses
        int key = cv::waitKey(10) & 0xFF;

        if (key == 'q') {
            // Quit
            std::cout << "Exiting." << std::endl;
            break;
        }
        else if (key == 's') {
            // Save the current detection, or the most recent valid extraction if
            // the user pressed the key slightly after the board left the frame.
            if (!hasLastSuccessfulDetection) {
                std::cout << "Cannot save: checkerboard has not been detected yet." << std::endl;
                continue;
            }

            std::vector<cv::Vec3f> worldPoints = generateWorldPoints();
            pointList.push_back(worldPoints);
            cornerList.push_back(lastDetectedCorners);
            savedImageCount++;

            // Save an annotated calibration image so the extracted corners are visible.
            cv::Mat annotatedFrame = lastDetectedFrame.clone();
            cv::drawChessboardCorners(annotatedFrame, CHECKERBOARD_SIZE,
                                      lastDetectedCorners, true);

            std::string imagePath = ASSETS_DIR + "calibration_" +
                                    std::to_string(savedImageCount) + ".png";
            if (!cv::imwrite(imagePath, annotatedFrame)) {
                std::cout << "Failed to write calibration image to "
                          << imagePath << std::endl;
                pointList.pop_back();
                cornerList.pop_back();
                savedImageCount--;
                continue;
            }

            std::string samplePath = CALIBRATION_SAMPLE_PREFIX +
                                     std::to_string(savedImageCount) + ".yml";
            if (!saveCalibrationSample(samplePath, imagePath,
                                       lastDetectedCorners, worldPoints)) {
                std::cout << "Failed to write calibration sample metadata to "
                          << samplePath << std::endl;
                pointList.pop_back();
                cornerList.pop_back();
                savedImageCount--;
                continue;
            }

            std::cout << "Saved calibration frame " << savedImageCount
                      << " -> " << imagePath
                      << ", metadata -> " << samplePath
                      << " (" << lastDetectedCorners.size()
                      << " corners, first "
                      << formatCornerPoint(lastDetectedCorners.front())
                      << ")" << std::endl;
        }
        else if (key == 'c') {
            // Run camera calibration
            if (savedImageCount < MIN_CALIBRATION_FRAMES) {
                std::cout << "Need at least " << MIN_CALIBRATION_FRAMES
                          << " saved frames to calibrate. Currently have: "
                          << savedImageCount << std::endl;
                continue;
            }

            // Initialize camera matrix with identity-like values
            int cols = frame.cols;
            int rows = frame.rows;
            cameraMatrix = cv::Mat::eye(3, 3, CV_64FC1);
            cameraMatrix.at<double>(0, 2) = cols / 2.0;
            cameraMatrix.at<double>(1, 2) = rows / 2.0;

            distCoeffs = cv::Mat::zeros(DISTORTION_COEFF_COUNT, 1, CV_64FC1);

            std::cout << "\n=== Calibration Input ===" << std::endl;
            std::cout << "Saved frames: " << savedImageCount << std::endl;
            std::cout << "Image size: " << cols << " x " << rows << std::endl;
            printCalibrationState("Initial Guess:", cameraMatrix, distCoeffs);

            reprojError = cv::calibrateCamera(pointList, cornerList,
                                              cv::Size(cols, rows),
                                              cameraMatrix, distCoeffs,
                                              calibrationRvecs, calibrationTvecs,
                                              cv::CALIB_FIX_ASPECT_RATIO);

            if (!cv::checkRange(cameraMatrix) || !cv::checkRange(distCoeffs)) {
                std::cout << "Calibration failed: invalid values returned."
                          << std::endl;
                calibrated = false;
                continue;
            }

            calibrated = true;

            std::cout << "\n=== Calibration Results ===" << std::endl;
            printCalibrationState("Optimized Parameters:",
                                  cameraMatrix, distCoeffs);
            std::cout << "Reprojection Error: " << reprojError << std::endl;
            std::cout << "Per-image poses estimated: "
                      << calibrationRvecs.size() << std::endl;
            if (reprojError < 1.0) {
                std::cout << "Error check: under 1 pixel, which is strong."
                          << std::endl;
            } else if (reprojError <= 3.0) {
                std::cout << "Error check: within the 2-3 pixel range that is"
                          << " often acceptable for larger images/cell phones."
                          << std::endl;
            } else {
                std::cout << "Error check: high reprojection error; collect more"
                          << " diverse calibration views." << std::endl;
            }
            std::cout << "===========================\n" << std::endl;
        }
        else if (key == 'w') {
            // Write calibration to file
            if (!calibrated) {
                std::cout << "Cannot save: camera has not been calibrated yet." << std::endl;
                continue;
            }
            saveCalibration(CALIBRATION_FILE, cameraMatrix, distCoeffs, reprojError);
        }
    }

    if (capture.isOpened()) {
        capture.release();
    }
    cv::destroyAllWindows();
    return 0;
}
