/**
 * @file virtual_object.cpp
 *
 * Authors: Joseph Defendre,
 *          Sourav Das
 *
 * Date: March 16, 2026
 *
 * @brief Implementation of 3D virtual object drawing functions for AR overlay.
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
 * @brief Projects a rectangle slightly outside the checkerboard boundary.
 *
 * The four 3D points lie on the board plane (z = 0) and surround the
 * 9x6 internal-corner grid. This provides an explicit Task 5 visualization
 * of reprojected target corners in addition to the 3D axes.
 */
void drawProjectedBoardOutline(cv::Mat &frame, const cv::Mat &rvec,
                               const cv::Mat &tvec,
                               const cv::Mat &cameraMatrix,
                               const cv::Mat &distCoeffs) {
    std::vector<cv::Vec3f> boardOutlinePoints = {
        {-0.5f, -0.5f, 0.0f},
        {8.5f, -0.5f, 0.0f},
        {8.5f,  5.5f, 0.0f},
        {-0.5f,  5.5f, 0.0f}
    };

    std::vector<cv::Point2f> projectedPoints;
    cv::projectPoints(boardOutlinePoints, rvec, tvec, cameraMatrix, distCoeffs,
                      projectedPoints);

    static const cv::Scalar kOutlineColor(255, 255, 0);
    static const int kLineThickness = 2;
    static const int kCornerRadius = 5;

    for (int i = 0; i < 4; ++i) {
        cv::line(frame, projectedPoints[i], projectedPoints[(i + 1) % 4],
                 kOutlineColor, kLineThickness);
        cv::circle(frame, projectedPoints[i], kCornerRadius,
                   kOutlineColor, cv::FILLED);
    }
}

/**
 * @brief Draws a multi-colored 3D rocket structure floating above the checkerboard.
 *
 * The object is centered near column 4, row 2.5 of the checkerboard grid and
 * consists of:
 *   - A blue rectangular rocket body
 *   - A red nose cone
 *   - Yellow fins near the base
 *   - A green diamond-shaped window on the front face
 *   - A cyan service pod mounted on one side
 *
 * The service pod and unequal fins make the object asymmetric so its
 * orientation is easy to verify while debugging.
 *
 * @param frame Input/output BGR image.
 * @param rvec Rotation vector from solvePnP.
 * @param tvec Translation vector from solvePnP.
 * @param cameraMatrix 3x3 intrinsic camera matrix.
 * @param distCoeffs Distortion coefficients.
 */
void drawVirtualObject(cv::Mat &frame, const cv::Mat &rvec, const cv::Mat &tvec,
                       const cv::Mat &cameraMatrix, const cv::Mat &distCoeffs) {
    // ---- Define all 3D points for the rocket ----
    static const float kBaseZ = -1.0f;
    static const float kBodyTopZ = -4.0f;
    static const float kNoseTipZ = -5.6f;

    std::vector<cv::Vec3f> pts = {
        // Rocket body base rectangle (0-3)
        {3.35f, 1.90f, kBaseZ},     // 0 front-left base
        {4.65f, 1.90f, kBaseZ},     // 1 front-right base
        {4.65f, 3.10f, kBaseZ},     // 2 back-right base
        {3.35f, 3.10f, kBaseZ},     // 3 back-left base

        // Rocket body top rectangle (4-7)
        {3.35f, 1.90f, kBodyTopZ},  // 4 front-left top
        {4.65f, 1.90f, kBodyTopZ},  // 5 front-right top
        {4.65f, 3.10f, kBodyTopZ},  // 6 back-right top
        {3.35f, 3.10f, kBodyTopZ},  // 7 back-left top

        // Nose cone tip and shoulder center points (8-10)
        {4.00f, 2.50f, kNoseTipZ},  // 8 nose tip
        {4.00f, 1.90f, -4.7f},      // 9 front shoulder
        {4.00f, 3.10f, -4.7f},      // 10 back shoulder

        // Left fin (11-13)
        {3.35f, 2.10f, -1.0f},      // 11 fin root upper
        {2.80f, 2.00f, -0.4f},      // 12 fin outer tip
        {3.35f, 2.55f, -0.8f},      // 13 fin root rear

        // Right fin, slightly different size for asymmetry (14-16)
        {4.65f, 2.95f, -1.0f},      // 14 fin root upper
        {5.25f, 3.05f, -0.2f},      // 15 fin outer tip
        {4.65f, 2.40f, -0.75f},     // 16 fin root front

        // Front window diamond (17-20)
        {4.00f, 1.90f, -2.15f},     // 17 bottom
        {4.28f, 1.90f, -2.55f},     // 18 right
        {4.00f, 1.90f, -2.95f},     // 19 top
        {3.72f, 1.90f, -2.55f},     // 20 left

        // Side service pod on the right side (21-28)
        {4.65f, 2.35f, -2.2f},      // 21 pod body inner front low
        {5.30f, 2.35f, -2.2f},      // 22 pod body outer front low
        {5.30f, 2.85f, -2.2f},      // 23 pod body outer back low
        {4.65f, 2.85f, -2.2f},      // 24 pod body inner back low
        {4.65f, 2.35f, -3.0f},      // 25 pod body inner front high
        {5.30f, 2.35f, -3.0f},      // 26 pod body outer front high
        {5.30f, 2.85f, -3.0f},      // 27 pod body outer back high
        {4.65f, 2.85f, -3.0f}       // 28 pod body inner back high
    };

    // Project all 3D points to the image plane in one call
    std::vector<cv::Point2f> ip;  // image points
    cv::projectPoints(pts, rvec, tvec, cameraMatrix, distCoeffs, ip);

    // Helper: convert Point2f to Point for drawing
    auto pt = [&ip](int idx) -> cv::Point { return ip[idx]; };

    static const int kThick = 2;

    // ---- Rocket body (blue) ----
    static const cv::Scalar kBodyColor(255, 120, 0);
    cv::line(frame, pt(0), pt(1), kBodyColor, kThick);
    cv::line(frame, pt(1), pt(2), kBodyColor, kThick);
    cv::line(frame, pt(2), pt(3), kBodyColor, kThick);
    cv::line(frame, pt(3), pt(0), kBodyColor, kThick);

    cv::line(frame, pt(4), pt(5), kBodyColor, kThick);
    cv::line(frame, pt(5), pt(6), kBodyColor, kThick);
    cv::line(frame, pt(6), pt(7), kBodyColor, kThick);
    cv::line(frame, pt(7), pt(4), kBodyColor, kThick);

    cv::line(frame, pt(0), pt(4), kBodyColor, kThick);
    cv::line(frame, pt(1), pt(5), kBodyColor, kThick);
    cv::line(frame, pt(2), pt(6), kBodyColor, kThick);
    cv::line(frame, pt(3), pt(7), kBodyColor, kThick);

    // ---- Nose cone (red) ----
    static const cv::Scalar kNoseColor(0, 0, 255);
    cv::line(frame, pt(4), pt(8), kNoseColor, kThick);
    cv::line(frame, pt(5), pt(8), kNoseColor, kThick);
    cv::line(frame, pt(6), pt(8), kNoseColor, kThick);
    cv::line(frame, pt(7), pt(8), kNoseColor, kThick);
    cv::line(frame, pt(4), pt(9), kNoseColor, kThick);
    cv::line(frame, pt(5), pt(9), kNoseColor, kThick);
    cv::line(frame, pt(7), pt(10), kNoseColor, kThick);
    cv::line(frame, pt(6), pt(10), kNoseColor, kThick);

    // ---- Fins (yellow) ----
    static const cv::Scalar kFinColor(0, 220, 255);
    cv::line(frame, pt(11), pt(12), kFinColor, kThick);
    cv::line(frame, pt(12), pt(13), kFinColor, kThick);
    cv::line(frame, pt(13), pt(11), kFinColor, kThick);

    cv::line(frame, pt(14), pt(15), kFinColor, kThick);
    cv::line(frame, pt(15), pt(16), kFinColor, kThick);
    cv::line(frame, pt(16), pt(14), kFinColor, kThick);

    // ---- Window (green) ----
    static const cv::Scalar kWindowColor(0, 200, 0);
    cv::line(frame, pt(17), pt(18), kWindowColor, kThick);
    cv::line(frame, pt(18), pt(19), kWindowColor, kThick);
    cv::line(frame, pt(19), pt(20), kWindowColor, kThick);
    cv::line(frame, pt(20), pt(17), kWindowColor, kThick);

    // ---- Side pod (cyan) ----
    static const cv::Scalar kPodColor(255, 255, 0);
    cv::line(frame, pt(21), pt(22), kPodColor, kThick);
    cv::line(frame, pt(22), pt(23), kPodColor, kThick);
    cv::line(frame, pt(23), pt(24), kPodColor, kThick);
    cv::line(frame, pt(24), pt(21), kPodColor, kThick);

    cv::line(frame, pt(25), pt(26), kPodColor, kThick);
    cv::line(frame, pt(26), pt(27), kPodColor, kThick);
    cv::line(frame, pt(27), pt(28), kPodColor, kThick);
    cv::line(frame, pt(28), pt(25), kPodColor, kThick);

    cv::line(frame, pt(21), pt(25), kPodColor, kThick);
    cv::line(frame, pt(22), pt(26), kPodColor, kThick);
    cv::line(frame, pt(23), pt(27), kPodColor, kThick);
    cv::line(frame, pt(24), pt(28), kPodColor, kThick);
}
