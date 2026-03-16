/**
 * @file calibration_utils.cpp
 * @brief Implementation of camera calibration utility functions for checkerboard
 *        detection, world-point generation, and calibration I/O.
 * @author Joseph Defendre
 */

#include "calibration_utils.h"
#include <iostream>

/**
 * @brief Detects checkerboard corners in a frame and refines them to sub-pixel accuracy.
 * @param frame Input BGR image.
 * @param corners Output vector of detected corner positions.
 * @return true if the checkerboard was found, false otherwise.
 */
bool detectCheckerboard(const cv::Mat &frame, std::vector<cv::Point2f> &corners)
{
    // Convert to grayscale for corner detection
    cv::Mat gray;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);

    // Attempt to find the internal corners of the checkerboard
    bool found = cv::findChessboardCorners(gray, CHECKERBOARD_SIZE, corners,
                                           cv::CALIB_CB_ADAPTIVE_THRESH |
                                           cv::CALIB_CB_NORMALIZE_IMAGE |
                                           cv::CALIB_CB_FAST_CHECK);

    if (found) {
        // Refine corner locations to sub-pixel accuracy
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
