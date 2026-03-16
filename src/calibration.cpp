/**
 * @file calibration.cpp
 * @brief Main program for camera calibration (Tasks 1-3).
 *
 * Opens a live webcam feed and allows the user to detect a checkerboard target,
 * collect calibration frames, run camera calibration, and save/load the result.
 *
 * Key bindings:
 *   s - Save current corners for calibration (minimum 5 frames required)
 *   c - Run camera calibration with the saved frames
 *   w - Write calibration to data/calibration.yml
 *   q - Quit
 *
 * @author Joseph Defendre
 */

#include "calibration_utils.h"
#include <iostream>
#include <string>
#include <vector>
#include <filesystem>

/** Path where calibration images are stored. */
static const std::string ASSETS_DIR = "assets/";

/** Path where calibration YAML is stored. */
static const std::string CALIBRATION_FILE = "data/calibration.yml";

/** Minimum number of frames required before calibration can run. */
static const int MIN_CALIBRATION_FRAMES = 5;

/**
 * @brief Entry point for the calibration program.
 * @return 0 on success, 1 on failure.
 */
int main()
{
    // Open the default webcam
    cv::VideoCapture capture(0);
    if (!capture.isOpened()) {
        std::cerr << "Error: Could not open webcam." << std::endl;
        return 1;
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

    int savedImageCount = 0;
    int frameCount = 0;

    std::cout << "Camera Calibration - Tasks 1-3" << std::endl;
    std::cout << "  s - Save frame corners for calibration" << std::endl;
    std::cout << "  c - Calibrate camera (need >= " << MIN_CALIBRATION_FRAMES << " frames)" << std::endl;
    std::cout << "  w - Write calibration to " << CALIBRATION_FILE << std::endl;
    std::cout << "  q - Quit" << std::endl;

    cv::Mat frame;
    while (true) {
        capture >> frame;
        if (frame.empty()) {
            std::cerr << "Error: Empty frame from webcam." << std::endl;
            break;
        }
        frameCount++;

        // Detect checkerboard corners in the current frame
        std::vector<cv::Point2f> corners;
        bool found = detectCheckerboard(frame, corners);

        // Draw detected corners on the display frame
        cv::Mat displayFrame = frame.clone();
        cv::drawChessboardCorners(displayFrame, CHECKERBOARD_SIZE, corners, found);

        // Overlay status text
        std::string frameText = "Frame: " + std::to_string(frameCount);
        std::string savedText = "Saved: " + std::to_string(savedImageCount) +
                                "/" + std::to_string(MIN_CALIBRATION_FRAMES);
        std::string statusText = found ? "Checkerboard DETECTED" : "Checkerboard not found";

        cv::putText(displayFrame, frameText, cv::Point(10, 25),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
        cv::putText(displayFrame, savedText, cv::Point(10, 55),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
        cv::putText(displayFrame, statusText, cv::Point(10, 85),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7,
                    found ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255), 2);

        if (calibrated) {
            std::string convergenceText = "Reprojection Error: " +
                                          std::to_string(reprojError);
            cv::putText(displayFrame, convergenceText, cv::Point(10, 115),
                        cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 200, 0), 2);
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
            // Save current frame's corners for calibration
            if (!found) {
                std::cout << "Cannot save: checkerboard not detected in this frame." << std::endl;
                continue;
            }

            std::vector<cv::Vec3f> worldPoints = generateWorldPoints();
            pointList.push_back(worldPoints);
            cornerList.push_back(corners);
            savedImageCount++;

            // Save the calibration image to assets/
            std::string imagePath = ASSETS_DIR + "calibration_" +
                                    std::to_string(savedImageCount) + ".png";
            cv::imwrite(imagePath, frame);
            std::cout << "Saved calibration frame " << savedImageCount
                      << " -> " << imagePath << std::endl;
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

            distCoeffs = cv::Mat::zeros(8, 1, CV_64FC1);

            std::vector<cv::Mat> rvecs, tvecs;

            reprojError = cv::calibrateCamera(pointList, cornerList,
                                              cv::Size(cols, rows),
                                              cameraMatrix, distCoeffs,
                                              rvecs, tvecs,
                                              cv::CALIB_FIX_ASPECT_RATIO);

            calibrated = true;

            std::cout << "\n=== Calibration Results ===" << std::endl;
            std::cout << "Camera Matrix:\n" << cameraMatrix << std::endl;
            std::cout << "Distortion Coefficients:\n" << distCoeffs.t() << std::endl;
            std::cout << "Reprojection Error: " << reprojError << std::endl;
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

    capture.release();
    cv::destroyAllWindows();
    return 0;
}
