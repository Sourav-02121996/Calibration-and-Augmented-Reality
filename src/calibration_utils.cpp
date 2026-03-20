/**
 * @file calibration_utils.cpp
 *
 * Authors: Joseph Defendre,
 *          Sourav Das
 *
 * Date: March 16, 2026
 *
 * @brief Implementation of camera calibration utility functions for checkerboard
 *        detection, world-point generation, and calibration I/O.
 */

#include "calibration_utils.h"
#include <algorithm>
#include <iostream>

/**
 * @brief Detects checkerboard corners in a frame and refines them to sub-pixel accuracy.
 * @param frame Input BGR image.
 * @param corners Output vector of detected corner positions.
 * @return true if the checkerboard was found, false otherwise.
 */
bool detectCheckerboard(const cv::Mat &frame, std::vector<cv::Point2f> &corners)
{
    corners.clear();

    // Convert to grayscale for corner detection.
    cv::Mat gray;
    if (frame.channels() == 1) {
        gray = frame;
    } else {
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    }

    // Run the expensive checkerboard search on a downscaled image first to
    // keep the live preview responsive on high-resolution webcam frames.
    static const int kMaxDetectionDimension = 960;
    double detectionScale = 1.0;
    cv::Mat detectionGray = gray;
    int maxDimension = std::max(gray.cols, gray.rows);
    if (maxDimension > kMaxDetectionDimension) {
        detectionScale = static_cast<double>(kMaxDetectionDimension) /
                         static_cast<double>(maxDimension);
        cv::resize(gray, detectionGray, cv::Size(), detectionScale,
                   detectionScale, cv::INTER_AREA);
    }

    // Attempt a quick check first, then retry without FAST_CHECK for frames
    // where the board is visible but the quick rejection is too aggressive.
    int searchFlags = cv::CALIB_CB_ADAPTIVE_THRESH |
                      cv::CALIB_CB_NORMALIZE_IMAGE;
    bool found = cv::findChessboardCorners(detectionGray, CHECKERBOARD_SIZE, corners,
                                           searchFlags | cv::CALIB_CB_FAST_CHECK);
    if (!found) {
        found = cv::findChessboardCorners(detectionGray, CHECKERBOARD_SIZE, corners,
                                          searchFlags);
    }

    if (found) {
        if (detectionScale != 1.0) {
            for (cv::Point2f &corner : corners) {
                corner.x /= static_cast<float>(detectionScale);
                corner.y /= static_cast<float>(detectionScale);
            }
        }

        // Refine corner locations to sub-pixel accuracy.
        cv::Size winSize(11, 11);
        cv::Size zeroZone(-1, -1);
        cv::TermCriteria criteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT,
                                  30, 0.001);
        cv::cornerSubPix(gray, corners, winSize, zeroZone, criteria);
    }

    return found;
}

/**
 * @brief Generates the 3D world coordinates for the checkerboard corners.
 *
 * Produces points (0,0,0), (1,0,0), ..., (8,0,0), (0,1,0), ..., (8,5,0)
 * with unit square spacing and z = 0.
 *
 * @return Vector of 3D points with z=0, unit square spacing.
 */
std::vector<cv::Vec3f> generateWorldPoints()
{
    std::vector<cv::Vec3f> worldPoints;
    worldPoints.reserve(CHECKERBOARD_SIZE.width * CHECKERBOARD_SIZE.height);

    for (int row = 0; row < CHECKERBOARD_SIZE.height; row++) {
        for (int col = 0; col < CHECKERBOARD_SIZE.width; col++) {
            worldPoints.emplace_back(static_cast<float>(col),
                                     static_cast<float>(row),
                                     0.0f);
        }
    }

    return worldPoints;
}

/**
 * @brief Saves camera calibration parameters to a YAML file.
 * @param filename Output file path.
 * @param cameraMatrix The 3x3 intrinsic camera matrix.
 * @param distCoeffs Distortion coefficients.
 * @param reprojError The overall reprojection error.
 */
void saveCalibration(const std::string &filename, const cv::Mat &cameraMatrix,
                     const cv::Mat &distCoeffs, double reprojError)
{
    cv::FileStorage fs(filename, cv::FileStorage::WRITE);
    if (!fs.isOpened()) {
        std::cerr << "Error: Could not open " << filename << " for writing." << std::endl;
        return;
    }

    fs << "camera_matrix" << cameraMatrix;
    fs << "distortion_coefficients" << distCoeffs;
    fs << "reprojection_error" << reprojError;

    fs.release();
    std::cout << "Calibration saved to " << filename << std::endl;
}

/**
 * @brief Saves one selected calibration image and its 2D/3D correspondences.
 * @param filename Output YAML file path.
 * @param imagePath Path to the saved calibration image.
 * @param corners Detected 2D checkerboard corners for this sample.
 * @param worldPoints Corresponding 3D checkerboard corner coordinates.
 * @return true if writing succeeded, false otherwise.
 */
bool saveCalibrationSample(const std::string &filename,
                           const std::string &imagePath,
                           const std::vector<cv::Point2f> &corners,
                           const std::vector<cv::Vec3f> &worldPoints)
{
    cv::FileStorage fs(filename, cv::FileStorage::WRITE);
    if (!fs.isOpened()) {
        std::cerr << "Error: Could not open " << filename
                  << " for writing." << std::endl;
        return false;
    }

    fs << "image_path" << imagePath;
    fs << "corner_count" << static_cast<int>(corners.size());
    fs << "corners" << corners;
    fs << "world_points" << worldPoints;
    fs.release();
    return true;
}

/**
 * @brief Loads camera calibration parameters from a YAML file.
 * @param filename Input file path.
 * @param cameraMatrix Output 3x3 intrinsic camera matrix.
 * @param distCoeffs Output distortion coefficients.
 * @return true if loading succeeded, false otherwise.
 */
bool loadCalibration(const std::string &filename, cv::Mat &cameraMatrix,
                     cv::Mat &distCoeffs)
{
    cv::FileStorage fs(filename, cv::FileStorage::READ);
    if (!fs.isOpened()) {
        std::cerr << "Error: Could not open " << filename << " for reading." << std::endl;
        return false;
    }

    fs["camera_matrix"] >> cameraMatrix;
    fs["distortion_coefficients"] >> distCoeffs;

    fs.release();
    std::cout << "Calibration loaded from " << filename << std::endl;
    return true;
}
