/**
 * @file calibration_utils.h
 * @brief Utility functions for camera calibration I/O and checkerboard detection.
 * @author Joseph Defendre
 */
#pragma once
#include <string>
#include <vector>
#include "opencv2/opencv.hpp"

/** Number of internal corners in the checkerboard (columns x rows). */
static const cv::Size CHECKERBOARD_SIZE(9, 6);

/**
 * @brief Detects checkerboard corners in a frame and refines them to sub-pixel accuracy.
 * @param frame Input BGR image.
 * @param corners Output vector of detected corner positions.
 * @return true if the checkerboard was found, false otherwise.
 */
bool detectCheckerboard(const cv::Mat &frame, std::vector<cv::Point2f> &corners);

/**
 * @brief Generates the 3D world coordinates for the checkerboard corners.
 * @return Vector of 3D points with z=0, unit square spacing.
 */
std::vector<cv::Vec3f> generateWorldPoints();

/**
 * @brief Saves camera calibration parameters to a YAML file.
 * @param filename Output file path.
 * @param cameraMatrix The 3x3 intrinsic camera matrix.
 * @param distCoeffs Distortion coefficients.
 * @param reprojError The overall reprojection error.
 */
void saveCalibration(const std::string &filename, const cv::Mat &cameraMatrix,
                     const cv::Mat &distCoeffs, double reprojError);

/**
 * @brief Loads camera calibration parameters from a YAML file.
 * @param filename Input file path.
 * @param cameraMatrix Output 3x3 intrinsic camera matrix.
 * @param distCoeffs Output distortion coefficients.
 * @return true if loading succeeded, false otherwise.
 */
bool loadCalibration(const std::string &filename, cv::Mat &cameraMatrix,
                     cv::Mat &distCoeffs);
