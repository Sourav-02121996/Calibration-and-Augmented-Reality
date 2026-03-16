/**
 * @file virtual_object.cpp
 * @brief Implementation of 3D virtual object drawing functions for AR overlay.
 * @author Joseph Defendre
 *
 * Projects 3D geometry onto the image plane using the camera's intrinsic
 * parameters and the board-to-camera pose obtained from solvePnP.
 */
#include "virtual_object.h"

/**
 * @brief Draws 3D coordinate axes at the checkerboard origin.
 *
 * X axis (red) points along the board's column direction,
 * Y axis (green) points along the row direction, and
 * Z axis (blue) points upward from the board surface (negative Z in the
 * world frame where the board lies in the z=0 plane).
 *
 * @param frame Input/output BGR image.
 * @param rvec Rotation vector from solvePnP.
 * @param tvec Translation vector from solvePnP.
 * @param cameraMatrix 3x3 intrinsic camera matrix.
 * @param distCoeffs Distortion coefficients.
 */
void drawAxes(cv::Mat &frame, const cv::Mat &rvec, const cv::Mat &tvec,
              const cv::Mat &cameraMatrix, const cv::Mat &distCoeffs) {
    // Define 3D axis endpoints: origin and three axis tips
    static const float kAxisLength = 3.0f;
    std::vector<cv::Vec3f> axisPoints = {
        {0.0f, 0.0f,  0.0f},              // origin
        {kAxisLength, 0.0f,  0.0f},        // X-axis tip
        {0.0f, kAxisLength,  0.0f},        // Y-axis tip
        {0.0f, 0.0f, -kAxisLength}         // Z-axis tip (up from board)
    };

    // Project 3D points to 2D image coordinates
    std::vector<cv::Point2f> imagePoints;
    cv::projectPoints(axisPoints, rvec, tvec, cameraMatrix, distCoeffs,
                      imagePoints);

    // Draw each axis as a colored line from the origin
    static const int kThickness = 3;
    cv::Point origin = imagePoints[0];
    cv::line(frame, origin, imagePoints[1], cv::Scalar(0, 0, 255), kThickness);   // X = red
    cv::line(frame, origin, imagePoints[2], cv::Scalar(0, 255, 0), kThickness);   // Y = green
    cv::line(frame, origin, imagePoints[3], cv::Scalar(255, 0, 0), kThickness);   // Z = blue
}

/**
 * @brief Draws a multi-colored 3D house structure floating above the checkerboard.
 *
 * The house is centered around column 4, row 2.5 of the checkerboard grid.
 * It consists of:
 *   - A rectangular base at z = -1 (slightly above the board surface)
 *   - A rectangular top at z = -3
 *   - Four vertical pillars connecting base to top
 *   - A triangular roof peaking at z = -4.5
 *   - A door outline on the front face
 *   - A chimney on the roof
 *
 * The structure is intentionally asymmetric (off-center chimney, door on one
 * face only) so the viewer can easily judge orientation.
 *
 * @param frame Input/output BGR image.
 * @param rvec Rotation vector from solvePnP.
 * @param tvec Translation vector from solvePnP.
 * @param cameraMatrix 3x3 intrinsic camera matrix.
 * @param distCoeffs Distortion coefficients.
 */
void drawVirtualObject(cv::Mat &frame, const cv::Mat &rvec, const cv::Mat &tvec,
                       const cv::Mat &cameraMatrix, const cv::Mat &distCoeffs) {
    // ---- Define all 3D points for the house ----
    // House centre: column 4, row 2.5 on the checkerboard grid
    // Half-widths: 1.5 in X, 1.0 in Y

    // Base rectangle at z = -1 (just above board)
    static const float kBaseZ = -1.0f;
    static const float kTopZ  = -3.0f;
    static const float kRoofZ = -4.5f;

    // Base corners (index 0-3)
    //   0 --- 1
    //   |     |
    //   3 --- 2
    std::vector<cv::Vec3f> pts = {
        {2.5f, 1.5f, kBaseZ},   // 0  front-left  base
        {5.5f, 1.5f, kBaseZ},   // 1  front-right base
        {5.5f, 3.5f, kBaseZ},   // 2  back-right  base
        {2.5f, 3.5f, kBaseZ},   // 3  back-left   base

        // Top corners (index 4-7), same XY as base
        {2.5f, 1.5f, kTopZ},    // 4  front-left  top
        {5.5f, 1.5f, kTopZ},    // 5  front-right top
        {5.5f, 3.5f, kTopZ},    // 6  back-right  top
        {2.5f, 3.5f, kTopZ},    // 7  back-left   top

        // Roof ridge (index 8-9): runs along Y at the center X
        {4.0f, 1.5f, kRoofZ},   // 8  front ridge
        {4.0f, 3.5f, kRoofZ},   // 9  back ridge

        // Door on the front face (index 10-13)
        {3.2f, 1.5f, kBaseZ},   // 10 door bottom-left
        {3.8f, 1.5f, kBaseZ},   // 11 door bottom-right
        {3.8f, 1.5f, -2.2f},    // 12 door top-right
        {3.2f, 1.5f, -2.2f},    // 13 door top-left

        // Chimney (index 14-17): four vertical edges on the roof, right side
        {4.8f, 2.0f, kTopZ},    // 14 chimney base bottom-left
        {5.2f, 2.0f, kTopZ},    // 15 chimney base bottom-right
        {5.2f, 2.4f, kTopZ},    // 16 chimney base back-right
        {4.8f, 2.4f, kTopZ},    // 17 chimney base back-left

        {4.8f, 2.0f, -4.2f},    // 18 chimney top front-left
        {5.2f, 2.0f, -4.2f},    // 19 chimney top front-right
        {5.2f, 2.4f, -4.2f},    // 20 chimney top back-right
        {4.8f, 2.4f, -4.2f}     // 21 chimney top back-left
    };

    // Project all 3D points to the image plane in one call
    std::vector<cv::Point2f> ip;  // image points
    cv::projectPoints(pts, rvec, tvec, cameraMatrix, distCoeffs, ip);

    // Helper: convert Point2f to Point for drawing
    auto pt = [&ip](int idx) -> cv::Point { return ip[idx]; };

    static const int kThick = 2;

    // ---- Walls (blue) ----
    static const cv::Scalar kWallColor(255, 120, 0);  // blue-ish

    // Base rectangle
    cv::line(frame, pt(0), pt(1), kWallColor, kThick);
    cv::line(frame, pt(1), pt(2), kWallColor, kThick);
    cv::line(frame, pt(2), pt(3), kWallColor, kThick);
    cv::line(frame, pt(3), pt(0), kWallColor, kThick);

    // Top rectangle
    cv::line(frame, pt(4), pt(5), kWallColor, kThick);
    cv::line(frame, pt(5), pt(6), kWallColor, kThick);
    cv::line(frame, pt(6), pt(7), kWallColor, kThick);
    cv::line(frame, pt(7), pt(4), kWallColor, kThick);

    // Vertical pillars
    cv::line(frame, pt(0), pt(4), kWallColor, kThick);
    cv::line(frame, pt(1), pt(5), kWallColor, kThick);
    cv::line(frame, pt(2), pt(6), kWallColor, kThick);
    cv::line(frame, pt(3), pt(7), kWallColor, kThick);

    // ---- Roof (red) ----
    static const cv::Scalar kRoofColor(0, 0, 255);

    // Front triangle
    cv::line(frame, pt(4), pt(8), kRoofColor, kThick);
    cv::line(frame, pt(5), pt(8), kRoofColor, kThick);

    // Back triangle
    cv::line(frame, pt(7), pt(9), kRoofColor, kThick);
    cv::line(frame, pt(6), pt(9), kRoofColor, kThick);

    // Ridge line
    cv::line(frame, pt(8), pt(9), kRoofColor, kThick);

    // Side roof edges
    cv::line(frame, pt(4), pt(7), kRoofColor, kThick);
    cv::line(frame, pt(5), pt(6), kRoofColor, kThick);

    // ---- Door (green) ----
    static const cv::Scalar kDoorColor(0, 200, 0);

    cv::line(frame, pt(10), pt(11), kDoorColor, kThick);
    cv::line(frame, pt(11), pt(12), kDoorColor, kThick);
    cv::line(frame, pt(12), pt(13), kDoorColor, kThick);
    cv::line(frame, pt(13), pt(10), kDoorColor, kThick);

    // ---- Chimney (yellow) ----
    static const cv::Scalar kChimneyColor(0, 220, 255);

    // Bottom rectangle
    cv::line(frame, pt(14), pt(15), kChimneyColor, kThick);
    cv::line(frame, pt(15), pt(16), kChimneyColor, kThick);
    cv::line(frame, pt(16), pt(17), kChimneyColor, kThick);
    cv::line(frame, pt(17), pt(14), kChimneyColor, kThick);

    // Top rectangle
    cv::line(frame, pt(18), pt(19), kChimneyColor, kThick);
    cv::line(frame, pt(19), pt(20), kChimneyColor, kThick);
    cv::line(frame, pt(20), pt(21), kChimneyColor, kThick);
    cv::line(frame, pt(21), pt(18), kChimneyColor, kThick);

    // Vertical edges
    cv::line(frame, pt(14), pt(18), kChimneyColor, kThick);
    cv::line(frame, pt(15), pt(19), kChimneyColor, kThick);
    cv::line(frame, pt(16), pt(20), kChimneyColor, kThick);
    cv::line(frame, pt(17), pt(21), kChimneyColor, kThick);
}
