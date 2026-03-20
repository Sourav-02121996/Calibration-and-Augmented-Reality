/**
 * @file virtual_object.h
 * @brief Functions for drawing 3D virtual objects projected onto the image plane.
 * @author Joseph Defendre,Sourav Das
 */
#pragma once
#include <vector>
#include "opencv2/opencv.hpp"

/**
 * @brief Draws 3D coordinate axes at the checkerboard origin.
 * @param frame Input/output BGR image.
 * @param rvec Rotation vector from solvePnP.
 * @param tvec Translation vector from solvePnP.
 * @param cameraMatrix 3x3 intrinsic camera matrix.
 * @param distCoeffs Distortion coefficients.
 */
void drawAxes(cv::Mat &frame, const cv::Mat &rvec, const cv::Mat &tvec,
              const cv::Mat &cameraMatrix, const cv::Mat &distCoeffs);

/**
 * @brief Draws a projected outline around the checkerboard target.
 * @param frame Input/output BGR image.
 * @param rvec Rotation vector from solvePnP.
 * @param tvec Translation vector from solvePnP.
 * @param cameraMatrix 3x3 intrinsic camera matrix.
 * @param distCoeffs Distortion coefficients.
 */
void drawProjectedBoardOutline(cv::Mat &frame, const cv::Mat &rvec,
                               const cv::Mat &tvec,
                               const cv::Mat &cameraMatrix,
                               const cv::Mat &distCoeffs);

/**
 * @brief Draws a multi-colored 3D house structure floating above the checkerboard.
 * @param frame Input/output BGR image.
 * @param rvec Rotation vector from solvePnP.
 * @param tvec Translation vector from solvePnP.
 * @param cameraMatrix 3x3 intrinsic camera matrix.
 * @param distCoeffs Distortion coefficients.
 */
void drawVirtualObject(cv::Mat &frame, const cv::Mat &rvec, const cv::Mat &tvec,
                       const cv::Mat &cameraMatrix, const cv::Mat &distCoeffs);
