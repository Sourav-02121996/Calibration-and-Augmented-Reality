/**
 * @file feature_ar.cpp
 *
 * Authors: Joseph Defendre,
 *          Sourav Das
 *
 * Date: March 16, 2026
 *
 * @brief ORB feature-point tracking and image-target AR for project extensions.
 *
 * Uses a planar reference image as the tracking target. The checkerboard-based
 * camera calibration from Task 3 supplies the intrinsic parameters, while ORB
 * keypoints/descriptors acquire the target and optical flow maintains the
 * target corners frame-to-frame. The resulting 4 corner correspondences define
 * a non-checkerboard target plane onto which virtual content can be attached.
 */
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "calibration_utils.h"
#include "virtual_object.h"

namespace {

/** Path to the intrinsic calibration produced by the checkerboard workflow. */
static const std::string kCalibrationPath = "data/calibration.yml";

/** Default non-checkerboard image target used for the extension demo. */
static const std::string kDefaultReferencePath = "assets/new_target.jpg";

/** Optional checkerboard reference that can still be used in feature_ar. */
static const std::string kCheckerboardReferencePath = "checkerboard.png";

/** Window title for the live AR preview. */
static const std::string kWindowName = "Feature AR (Image Target)";

/** HUD / overlay colours. */
static const cv::Scalar kGreen(0, 255, 0);
static const cv::Scalar kRed(0, 0, 255);
static const cv::Scalar kYellow(0, 255, 255);
static const cv::Scalar kCyan(255, 255, 0);

/** ORB and tracking thresholds tuned for live webcam use. */
static const int kOrbFeatureCount = 3000;
static const float kLoweRatio = 0.82f;
static const int kMinGoodMatches = 12;
static const int kMinHomographyInliers = 10;
static const float kTargetWidthUnits = 8.0f;
static const double kPoseSmoothingAlpha = 0.22;
static const double kCornerSmoothingAlpha = 0.25;
static const int kTrackingHoldFrames = 30;
static const double kOpticalFlowMaxError = 20.0;
static const double kMinTargetArea = 2500.0;

/**
 * @brief Describes the current scene input source.
 *
 * The program can read either from a live webcam, a single image, or a video
 * file. This struct stores whichever source was opened plus a human-readable
 * label for HUD / logging output.
 */
struct SceneSource {
    bool useStaticImage = false;
    std::string label;
    cv::Mat staticImage;
    cv::VideoCapture capture;
};

/**
 * @brief Represents one planar reference target that feature_ar can track.
 *
 * Each reference stores the loaded image, ORB features extracted from that
 * image, and the 2D image corners that define the target plane. For the
 * checkerboard fallback, the image is also tagged so the program can switch to
 * chessboard-corner detection instead of descriptor matching.
 */
struct ReferenceTarget {
    std::string path;
    bool isCheckerboard = false;
    cv::Mat image;
    cv::Mat gray;
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
    float targetHeightUnits = 0.0f;
    std::vector<cv::Point2f> imageCorners;
};

/**
 * @brief Generates a timestamped filename for saving screenshots.
 * @return Path inside assets/ using the current local time.
 */
std::string generateScreenshotFilename() {
    std::time_t now = std::time(nullptr);
    std::tm *localTime = std::localtime(&now);

    std::ostringstream oss;
    oss << "assets/feature_ar_"
        << std::put_time(localTime, "%Y%m%d_%H%M%S")
        << ".png";
    return oss.str();
}

/**
 * @brief Formats a 3-vector cv::Mat as "[x, y, z]".
 * @param vec Input column or row vector.
 * @return Formatted string with 3 decimal places.
 */
std::string formatVec3(const cv::Mat &vec) {
    cv::Mat rowVec = vec.reshape(1, 1);

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3)
        << "[" << rowVec.at<double>(0, 0)
        << ", " << rowVec.at<double>(0, 1)
        << ", " << rowVec.at<double>(0, 2) << "]";
    return oss.str();
}

/**
 * @brief Opens either the live webcam, a still image, or a video file.
 * @param scenePath Empty for webcam, otherwise an image/video path.
 * @param source Output structure describing the chosen source.
 * @return true on success, false if the input source could not be opened.
 */
bool openSceneSource(const std::string &scenePath, SceneSource &source) {
    if (scenePath.empty()) {
        source.label = "default webcam";
        source.capture.open(0);
        if (!source.capture.isOpened()) {
            return false;
        }
        source.capture.set(cv::CAP_PROP_BUFFERSIZE, 1);
        source.capture.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
        source.capture.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
        source.capture.set(cv::CAP_PROP_FPS, 30);
        return true;
    }

    cv::Mat staticImage = cv::imread(scenePath);
    if (!staticImage.empty()) {
        source.useStaticImage = true;
        source.label = scenePath;
        source.staticImage = staticImage;
        return true;
    }

    source.label = scenePath;
    source.capture.open(scenePath);
    if (!source.capture.isOpened()) {
        return false;
    }
    return true;
}

/**
 * @brief Builds the 3D plane corners for an image target in world units.
 *
 * The target width is fixed to kTargetWidthUnits and the height is scaled to
 * match the image aspect ratio. These four corners are used for pose recovery.
 *
 * @param targetHeightUnits Height of the target plane in world units.
 * @return Four 3D corners ordered clockwise from the top-left corner.
 */
std::vector<cv::Point3f> buildReferencePlaneCorners(float targetHeightUnits) {
    return {
        {0.0f, 0.0f, 0.0f},
        {kTargetWidthUnits, 0.0f, 0.0f},
        {kTargetWidthUnits, targetHeightUnits, 0.0f},
        {0.0f, targetHeightUnits, 0.0f}
    };
}

/**
 * @brief Draws the projected boundary of the active image target.
 *
 * This provides a visual confirmation that the target plane being estimated by
 * solvePnP is aligned with the real image in the frame.
 *
 * @param frame Input/output BGR frame.
 * @param rvec Rotation vector for the target pose.
 * @param tvec Translation vector for the target pose.
 * @param cameraMatrix Camera intrinsic matrix.
 * @param distCoeffs Lens distortion coefficients.
 * @param targetHeightUnits Height of the target plane in world units.
 */
void drawProjectedTargetOutline(cv::Mat &frame, const cv::Mat &rvec,
                                const cv::Mat &tvec,
                                const cv::Mat &cameraMatrix,
                                const cv::Mat &distCoeffs,
                                float targetHeightUnits) {
    std::vector<cv::Point3f> targetCorners =
        buildReferencePlaneCorners(targetHeightUnits);
    std::vector<cv::Point2f> projectedCorners;
    cv::projectPoints(targetCorners, rvec, tvec, cameraMatrix, distCoeffs,
                      projectedCorners);

    static const int kLineThickness = 2;
    static const int kCornerRadius = 5;

    for (int i = 0; i < 4; ++i) {
        cv::line(frame, projectedCorners[i],
                 projectedCorners[(i + 1) % 4], kCyan, kLineThickness);
        cv::circle(frame, projectedCorners[i], kCornerRadius, kCyan,
                   cv::FILLED, cv::LINE_AA);
    }
}

/**
 * @brief Draws the currently tracked 2D points into the display frame.
 * @param frame Input/output BGR frame.
 * @param points Tracked 2D image points.
 */
void drawTrackedPoints(cv::Mat &frame,
                       const std::vector<cv::Point2f> &points) {
    static const int kRadius = 4;
    for (const cv::Point2f &point : points) {
        cv::circle(frame, point, kRadius, kGreen, cv::FILLED, cv::LINE_AA);
    }
}

/**
 * @brief Exponentially smooths a pose vector across frames.
 *
 * A small amount of temporal smoothing reduces jitter in the projected rocket
 * while still allowing the pose to respond to camera motion.
 *
 * @param previousVec Previous smoothed vector.
 * @param currentVec Newly estimated vector.
 * @param alpha Blend factor in [0, 1].
 * @return Smoothed vector in CV_64F format.
 */
cv::Mat smoothPoseVector(const cv::Mat &previousVec,
                         const cv::Mat &currentVec,
                         double alpha) {
    if (previousVec.empty()) {
        return currentVec.clone();
    }

    cv::Mat previous64;
    cv::Mat current64;
    previousVec.convertTo(previous64, CV_64F);
    currentVec.convertTo(current64, CV_64F);

    return previous64 * (1.0 - alpha) + current64 * alpha;
}

/**
 * @brief Smooths a 4-corner target polygon across frames.
 * @param previousCorners Previous smoothed corners.
 * @param currentCorners Newly estimated corners.
 * @param alpha Blend factor in [0, 1].
 * @return Smoothed 2D corner set.
 */
std::vector<cv::Point2f> smoothCornerSet(
    const std::vector<cv::Point2f> &previousCorners,
    const std::vector<cv::Point2f> &currentCorners,
    double alpha) {
    if (previousCorners.size() != currentCorners.size()) {
        return currentCorners;
    }

    std::vector<cv::Point2f> smoothedCorners;
    smoothedCorners.reserve(currentCorners.size());
    for (size_t i = 0; i < currentCorners.size(); ++i) {
        const cv::Point2f &previous = previousCorners[i];
        const cv::Point2f &current = currentCorners[i];
        smoothedCorners.emplace_back(
            static_cast<float>(previous.x * (1.0 - alpha) + current.x * alpha),
            static_cast<float>(previous.y * (1.0 - alpha) + current.y * alpha));
    }
    return smoothedCorners;
}

/**
 * @brief Validates a candidate quadrilateral for image-target tracking.
 *
 * The target corners should remain near the frame, define a convex polygon,
 * and have a reasonable area. This rejects obviously bad homographies or
 * optical-flow updates before they are fed into pose estimation.
 *
 * @param corners Candidate 4-corner polygon.
 * @param frameSize Current image size.
 * @return true if the quadrilateral is plausible, false otherwise.
 */
bool areCornersUsable(const std::vector<cv::Point2f> &corners,
                      const cv::Size &frameSize) {
    if (corners.size() != 4) {
        return false;
    }

    for (const cv::Point2f &corner : corners) {
        if (corner.x < -40.0f || corner.y < -40.0f ||
            corner.x > frameSize.width + 40.0f ||
            corner.y > frameSize.height + 40.0f) {
            return false;
        }
    }

    if (!cv::isContourConvex(corners)) {
        return false;
    }

    return std::abs(cv::contourArea(corners)) >= kMinTargetArea;
}

/**
 * @brief Tracks the four target corners from one frame to the next with LK.
 *
 * After ORB or checkerboard acquisition, optical flow is used to keep the
 * target locked frame-to-frame without requiring full descriptor matching each
 * time. This is the main mechanism used to reduce repeated reacquisition.
 *
 * @param previousGray Previous grayscale frame.
 * @param currentGray Current grayscale frame.
 * @param previousCorners Previously tracked target corners.
 * @param trackedCorners Output corner positions in the current frame.
 * @return true if all four corners were tracked successfully.
 */
bool trackCornersOpticalFlow(const cv::Mat &previousGray,
                             const cv::Mat &currentGray,
                             const std::vector<cv::Point2f> &previousCorners,
                             std::vector<cv::Point2f> &trackedCorners) {
    if (previousGray.empty() || currentGray.empty() || previousCorners.size() != 4) {
        return false;
    }

    std::vector<unsigned char> status;
    std::vector<float> errors;
    cv::calcOpticalFlowPyrLK(previousGray, currentGray, previousCorners,
                             trackedCorners, status, errors,
                             cv::Size(21, 21), 3,
                             cv::TermCriteria(cv::TermCriteria::COUNT |
                                              cv::TermCriteria::EPS,
                                              30, 0.01));

    if (trackedCorners.size() != 4 || status.size() != 4 || errors.size() != 4) {
        return false;
    }

    for (size_t i = 0; i < 4; ++i) {
        if (!status[i] || errors[i] > kOpticalFlowMaxError) {
            return false;
        }
    }

    return true;
}

/**
 * @brief Loads and preprocesses one reference target image.
 *
 * This function reads the target image, extracts ORB features, computes the
 * target plane aspect ratio in world units, and stores the 2D image corners
 * that define the planar reference rectangle.
 *
 * @param path Path to the reference image.
 * @param orb Shared ORB detector/descriptor extractor.
 * @param target Output reference-target structure.
 * @return true if the target was loaded and contains enough trackable features.
 */
bool loadReferenceTarget(const std::string &path,
                         const cv::Ptr<cv::ORB> &orb,
                         ReferenceTarget &target) {
    target = ReferenceTarget{};
    target.path = path;
    target.isCheckerboard =
        std::filesystem::path(path).filename() == "checkerboard.png";
    target.image = cv::imread(path);
    if (target.image.empty()) {
        return false;
    }

    cv::cvtColor(target.image, target.gray, cv::COLOR_BGR2GRAY);
    orb->detectAndCompute(target.gray, cv::noArray(), target.keypoints,
                          target.descriptors);
    if (target.descriptors.empty() || target.keypoints.size() < 4) {
        return false;
    }

    const float referenceScale =
        static_cast<float>(target.image.cols) / kTargetWidthUnits;
    target.targetHeightUnits =
        static_cast<float>(target.image.rows) / referenceScale;

    target.imageCorners = {
        {0.0f, 0.0f},
        {static_cast<float>(target.image.cols - 1), 0.0f},
        {static_cast<float>(target.image.cols - 1),
         static_cast<float>(target.image.rows - 1)},
        {0.0f, static_cast<float>(target.image.rows - 1)}
    };

    return true;
}

}  // namespace

/**
 * @brief Entry point for feature-based / image-target AR.
 *
 * Behavior:
 *   - `./feature_ar` uses assets/new_target.jpg with the live webcam
 *   - `./feature_ar <image>` uses a specific reference image with the webcam
 *   - `./feature_ar <image> <scene>` uses a specific reference + scene file
 *   - `./feature_ar --auto` tries both the default image target and the
 *     checkerboard reference
 *
 * @return 0 on success, 1 on failure.
 */
int main(int argc, char *argv[]) {
    bool autoReferenceMode = false;
    std::string referencePath;
    std::string scenePath;

    if (argc > 1) {
        std::string firstArg = argv[1];
        if (firstArg == "--auto") {
            autoReferenceMode = true;
            if (argc > 2) {
                scenePath = argv[2];
            }
        } else {
            referencePath = firstArg;
            if (argc > 2) {
                scenePath = argv[2];
            }
        }
    }

    cv::Mat cameraMatrix, distCoeffs;
    if (!loadCalibration(kCalibrationPath, cameraMatrix, distCoeffs)) {
        std::cerr << "Error: could not load calibration from "
                  << kCalibrationPath << std::endl;
        return 1;
    }

    SceneSource sceneSource;
    if (!openSceneSource(scenePath, sceneSource)) {
        std::cerr << "Error: could not open scene input: "
                  << (scenePath.empty() ? std::string("default webcam")
                                        : scenePath)
                  << std::endl;
        return 1;
    }

    std::filesystem::create_directories("assets");

    cv::Ptr<cv::ORB> orb = cv::ORB::create(kOrbFeatureCount);
    std::vector<std::string> referencePaths;
    if (autoReferenceMode) {
        referencePaths.push_back(kDefaultReferencePath);
        referencePaths.push_back(kCheckerboardReferencePath);
    } else if (!referencePath.empty()) {
        referencePaths.push_back(referencePath);
    } else {
        referencePaths.push_back(kDefaultReferencePath);
    }

    std::vector<ReferenceTarget> referenceTargets;
    for (const std::string &path : referencePaths) {
        ReferenceTarget target;
        if (!loadReferenceTarget(path, orb, target)) {
            std::cerr << "Error: could not load usable reference target image: "
                      << path << std::endl;
            return 1;
        }
        referenceTargets.push_back(std::move(target));
    }
    if (referenceTargets.empty()) {
        std::cerr << "Error: no usable reference targets loaded." << std::endl;
        return 1;
    }

    cv::BFMatcher matcher(cv::NORM_HAMMING, false);

    std::cout << "Feature AR (ORB) - image-target / non-checkerboard AR"
              << std::endl;
    std::cout << "  calibration: " << kCalibrationPath << std::endl;
    if (autoReferenceMode) {
        std::cout << "  reference targets: " << kDefaultReferencePath
                  << ", " << kCheckerboardReferencePath << std::endl;
    } else if (!referencePath.empty()) {
        std::cout << "  reference target: " << referencePath << std::endl;
    } else {
        std::cout << "  reference target: " << kDefaultReferencePath
                  << std::endl;
    }
    std::cout << "  scene input: " << sceneSource.label << std::endl;
    for (const ReferenceTarget &target : referenceTargets) {
        std::cout << "  target: " << target.path
                  << "  features: " << target.keypoints.size()
                  << "  size: " << kTargetWidthUnits << " x "
                  << target.targetHeightUnits << std::endl;
    }
    std::cout << "  s - save screenshot" << std::endl;
    std::cout << "  q - quit" << std::endl;

    // Persistent state for frame-to-frame tracking and smoothing.
    cv::Mat frame;
    int frameIndex = 0;
    bool lastTrackingOk = false;
    cv::Mat smoothedRvec;
    cv::Mat smoothedTvec;
    std::vector<cv::Point2f> smoothedTargetCorners;
    cv::Mat previousGray;
    int activeReferenceIndex = -1;
    int framesSinceReliablePose = kTrackingHoldFrames + 1;
    while (true) {
        ++frameIndex;
        if (sceneSource.useStaticImage) {
            frame = sceneSource.staticImage.clone();
        } else {
            sceneSource.capture >> frame;
        }

        if (frame.empty()) {
            std::cerr << "Warning: empty frame received." << std::endl;
            break;
        }

        // Work on a clone so the original frame remains untouched if we need it
        // for further processing or screenshot export.
        cv::Mat displayFrame = frame.clone();

        cv::Mat frameGray;
        cv::cvtColor(frame, frameGray, cv::COLOR_BGR2GRAY);

        std::vector<cv::KeyPoint> frameKeypoints;
        cv::Mat frameDescriptors;
        orb->detectAndCompute(frameGray, cv::noArray(), frameKeypoints,
                              frameDescriptors);

        int goodMatchCount = 0;
        int homographyInlierCount = 0;
        int poseInlierCount = 0;
        bool trackingOk = false;
        bool poseVisible = false;
        std::vector<cv::Point2f> currentTargetCorners;
        std::vector<cv::Point2f> currentTrackedPoints;
        int currentReferenceIndex = activeReferenceIndex;
        bool currentReferenceIsCheckerboard = false;
        bool usedCheckerboardDetection = false;

        // First, try to continue tracking from the prior frame with optical
        // flow. This is cheaper and more stable than re-running ORB every frame.
        bool opticalFlowTracked = false;
        if (lastTrackingOk && !previousGray.empty() &&
            smoothedTargetCorners.size() == 4 &&
            activeReferenceIndex >= 0 &&
            !referenceTargets[activeReferenceIndex].isCheckerboard) {
            std::vector<cv::Point2f> trackedCorners;
            opticalFlowTracked = trackCornersOpticalFlow(previousGray, frameGray,
                                                         smoothedTargetCorners,
                                                         trackedCorners) &&
                                 areCornersUsable(trackedCorners, frame.size());
            if (opticalFlowTracked) {
                currentTargetCorners = smoothCornerSet(smoothedTargetCorners,
                                                       trackedCorners,
                                                       kCornerSmoothingAlpha);
                currentTrackedPoints = currentTargetCorners;
                homographyInlierCount = 4;
                goodMatchCount = 4;
            }
        }

        // If optical flow did not maintain the target, try explicit
        // checkerboard detection for checkerboard.png. A checkerboard is highly
        // repetitive, so direct corner extraction is more reliable than ORB.
        if (!opticalFlowTracked) {
            int checkerboardIndex = -1;
            for (size_t i = 0; i < referenceTargets.size(); ++i) {
                if (referenceTargets[i].isCheckerboard) {
                    checkerboardIndex = static_cast<int>(i);
                    break;
                }
            }

            if (checkerboardIndex >= 0) {
                std::vector<cv::Point2f> checkerboardCorners;
                if (detectCheckerboard(frame, checkerboardCorners)) {
                    currentReferenceIndex = checkerboardIndex;
                    currentReferenceIsCheckerboard = true;
                    usedCheckerboardDetection = true;
                    currentTargetCorners = checkerboardCorners;
                    currentTrackedPoints = checkerboardCorners;
                    goodMatchCount = static_cast<int>(checkerboardCorners.size());
                    homographyInlierCount = static_cast<int>(checkerboardCorners.size());
                }
            }
        }

        // If the target is not the checkerboard, reacquire it using ORB
        // descriptors, a ratio test, and homography estimation.
        if (!opticalFlowTracked &&
            !currentReferenceIsCheckerboard &&
            !frameDescriptors.empty() && frameKeypoints.size() >= 4) {
            int bestReferenceIndex = -1;
            int bestGoodMatchCount = 0;
            int bestHomographyInlierCount = 0;
            std::vector<cv::Point2f> bestTargetCorners;
            std::vector<cv::Point2f> bestTrackedPoints;

            for (size_t targetIndex = 0; targetIndex < referenceTargets.size(); ++targetIndex) {
                const ReferenceTarget &target = referenceTargets[targetIndex];
                if (target.isCheckerboard) {
                    continue;
                }
                std::vector<std::vector<cv::DMatch>> knnMatches;
                matcher.knnMatch(target.descriptors, frameDescriptors,
                                 knnMatches, 2);

                std::vector<cv::DMatch> goodMatches;
                goodMatches.reserve(knnMatches.size());
                for (const std::vector<cv::DMatch> &pair : knnMatches) {
                    if (pair.size() < 2) {
                        continue;
                    }
                    if (pair[0].distance < kLoweRatio * pair[1].distance) {
                        goodMatches.push_back(pair[0]);
                    }
                }

                if (static_cast<int>(goodMatches.size()) < kMinGoodMatches) {
                    continue;
                }

                std::vector<cv::Point2f> referencePoints;
                std::vector<cv::Point2f> framePoints;
                referencePoints.reserve(goodMatches.size());
                framePoints.reserve(goodMatches.size());

                for (const cv::DMatch &match : goodMatches) {
                    referencePoints.push_back(target.keypoints[match.queryIdx].pt);
                    framePoints.push_back(frameKeypoints[match.trainIdx].pt);
                }

                std::vector<unsigned char> homographyMask;
                cv::Mat homography = cv::findHomography(referencePoints,
                                                        framePoints,
                                                        cv::RANSAC, 3.0,
                                                        homographyMask);
                if (homography.empty()) {
                    continue;
                }

                std::vector<cv::Point2f> projectedTargetCorners;
                cv::perspectiveTransform(target.imageCorners,
                                         projectedTargetCorners,
                                         homography);

                if (lastTrackingOk &&
                    static_cast<int>(targetIndex) == activeReferenceIndex &&
                    smoothedTargetCorners.size() == projectedTargetCorners.size()) {
                    projectedTargetCorners = smoothCornerSet(
                        smoothedTargetCorners, projectedTargetCorners,
                        kCornerSmoothingAlpha);
                }

                std::vector<cv::Point2f> homographyInlierPoints;
                int targetHomographyInlierCount = 0;
                homographyInlierPoints.reserve(referencePoints.size());
                for (size_t i = 0; i < homographyMask.size(); ++i) {
                    if (!homographyMask[i]) {
                        continue;
                    }
                    ++targetHomographyInlierCount;
                    homographyInlierPoints.push_back(framePoints[i]);
                }

                if (targetHomographyInlierCount < kMinHomographyInliers ||
                    projectedTargetCorners.size() != 4 ||
                    !areCornersUsable(projectedTargetCorners, frame.size())) {
                    continue;
                }

                if (targetHomographyInlierCount > bestHomographyInlierCount) {
                    bestReferenceIndex = static_cast<int>(targetIndex);
                    bestGoodMatchCount = static_cast<int>(goodMatches.size());
                    bestHomographyInlierCount = targetHomographyInlierCount;
                    bestTargetCorners = projectedTargetCorners;
                    bestTrackedPoints = homographyInlierPoints;
                }
            }

            if (bestReferenceIndex >= 0) {
                currentReferenceIndex = bestReferenceIndex;
                currentReferenceIsCheckerboard =
                    referenceTargets[bestReferenceIndex].isCheckerboard;
                goodMatchCount = bestGoodMatchCount;
                homographyInlierCount = bestHomographyInlierCount;
                currentTargetCorners = bestTargetCorners;
                currentTrackedPoints = bestTrackedPoints;
            }
        }

        // For generic planar image targets, estimate pose from the 4 outer
        // image corners after acquisition / tracking.
        if (currentTargetCorners.size() == 4 && currentReferenceIndex >= 0) {
            cv::Mat rvec, tvec;
            const ReferenceTarget &activeTarget =
                referenceTargets[currentReferenceIndex];
            std::vector<cv::Point3f> planeCorners =
                buildReferencePlaneCorners(activeTarget.targetHeightUnits);
            bool usePoseGuess = lastTrackingOk &&
                                !smoothedRvec.empty() &&
                                !smoothedTvec.empty();
            if (usePoseGuess) {
                rvec = smoothedRvec.clone();
                tvec = smoothedTvec.clone();
            }

            bool poseFound = cv::solvePnP(
                planeCorners, currentTargetCorners,
                cameraMatrix, distCoeffs, rvec, tvec,
                usePoseGuess, cv::SOLVEPNP_ITERATIVE);

            if (poseFound) {
                poseInlierCount = std::max(homographyInlierCount,
                                           static_cast<int>(currentTrackedPoints.size()));

                smoothedRvec = smoothPoseVector(
                    smoothedRvec, rvec, kPoseSmoothingAlpha);
                smoothedTvec = smoothPoseVector(
                    smoothedTvec, tvec, kPoseSmoothingAlpha);
                smoothedTargetCorners = currentTargetCorners;
                activeReferenceIndex = currentReferenceIndex;
                framesSinceReliablePose = 0;

                trackingOk = true;
                poseVisible = true;

                drawTrackedPoints(displayFrame, currentTrackedPoints);
                drawProjectedTargetOutline(displayFrame,
                                           smoothedRvec,
                                           smoothedTvec,
                                           cameraMatrix,
                                           distCoeffs,
                                           activeTarget.targetHeightUnits);
                drawAxes(displayFrame, smoothedRvec,
                         smoothedTvec, cameraMatrix,
                         distCoeffs);
                drawVirtualObject(displayFrame, smoothedRvec,
                                  smoothedTvec,
                                  cameraMatrix, distCoeffs);

                if (!lastTrackingOk || frameIndex % 15 == 0) {
                    std::cout << "mode: "
                              << (opticalFlowTracked ? "lk" : "orb")
                              << " target: " << activeTarget.path
                              << " matches: " << goodMatchCount
                              << " homography_inliers: "
                              << homographyInlierCount
                              << " pnp_inliers: "
                              << poseInlierCount
                              << " rvec: "
                              << formatVec3(smoothedRvec)
                              << " tvec: "
                              << formatVec3(smoothedTvec)
                              << std::endl;
                }
            }
        }

        // For checkerboard targets, estimate pose from the full internal-corner
        // grid. This gives a stronger pose than using only the outer image box.
        if (currentReferenceIsCheckerboard &&
            currentTargetCorners.size() ==
                static_cast<size_t>(CHECKERBOARD_SIZE.width *
                                    CHECKERBOARD_SIZE.height) &&
            currentReferenceIndex >= 0) {
            cv::Mat rvec, tvec;
            std::vector<cv::Vec3f> checkerboardWorldPoints = generateWorldPoints();
            bool usePoseGuess = lastTrackingOk &&
                                activeReferenceIndex == currentReferenceIndex &&
                                !smoothedRvec.empty() &&
                                !smoothedTvec.empty();
            if (usePoseGuess) {
                rvec = smoothedRvec.clone();
                tvec = smoothedTvec.clone();
            }

            bool poseFound = cv::solvePnP(
                checkerboardWorldPoints, currentTargetCorners,
                cameraMatrix, distCoeffs, rvec, tvec,
                usePoseGuess, cv::SOLVEPNP_ITERATIVE);

            if (poseFound) {
                poseInlierCount = static_cast<int>(currentTrackedPoints.size());
                smoothedRvec = smoothPoseVector(
                    smoothedRvec, rvec, kPoseSmoothingAlpha);
                smoothedTvec = smoothPoseVector(
                    smoothedTvec, tvec, kPoseSmoothingAlpha);
                framesSinceReliablePose = 0;

                trackingOk = true;
                poseVisible = true;
                activeReferenceIndex = currentReferenceIndex;

                drawTrackedPoints(displayFrame, currentTrackedPoints);
                drawProjectedBoardOutline(displayFrame, smoothedRvec,
                                          smoothedTvec, cameraMatrix,
                                          distCoeffs);
                drawAxes(displayFrame, smoothedRvec,
                         smoothedTvec, cameraMatrix,
                         distCoeffs);
                drawVirtualObject(displayFrame, smoothedRvec,
                                  smoothedTvec,
                                  cameraMatrix, distCoeffs);

                if (!lastTrackingOk || frameIndex % 15 == 0) {
                    std::cout << "mode: chessboard"
                              << " target: "
                              << referenceTargets[currentReferenceIndex].path
                              << " matches: " << goodMatchCount
                              << " homography_inliers: "
                              << homographyInlierCount
                              << " pnp_inliers: "
                              << poseInlierCount
                              << " rvec: "
                              << formatVec3(smoothedRvec)
                              << " tvec: "
                              << formatVec3(smoothedTvec)
                              << std::endl;
                }
            }
        }

        // If we temporarily lose the target, keep drawing the previous pose for
        // a short number of frames instead of immediately making the rocket
        // disappear.
        if (!poseVisible && !smoothedRvec.empty() && !smoothedTvec.empty() &&
            framesSinceReliablePose < kTrackingHoldFrames) {
            ++framesSinceReliablePose;
            poseVisible = true;

            if (activeReferenceIndex >= 0 &&
                referenceTargets[activeReferenceIndex].isCheckerboard) {
                drawProjectedBoardOutline(displayFrame, smoothedRvec,
                                          smoothedTvec, cameraMatrix,
                                          distCoeffs);
            } else {
                drawProjectedTargetOutline(displayFrame, smoothedRvec,
                                           smoothedTvec, cameraMatrix,
                                           distCoeffs,
                                           activeReferenceIndex >= 0
                                               ? referenceTargets[activeReferenceIndex].targetHeightUnits
                                               : referenceTargets.front().targetHeightUnits);
            }
            drawAxes(displayFrame, smoothedRvec, smoothedTvec, cameraMatrix,
                     distCoeffs);
            drawVirtualObject(displayFrame, smoothedRvec, smoothedTvec,
                              cameraMatrix, distCoeffs);
        }

        cv::putText(displayFrame,
                    trackingOk ? (usedCheckerboardDetection
                                      ? "Target TRACKED (checkerboard)"
                                      : "Target TRACKED (ORB)")
                               : (poseVisible ? "Tracking hold" : "Target not tracked"),
                    cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.8,
                    poseVisible ? kGreen : kRed, 2);
        cv::putText(displayFrame,
                    "Reference: " +
                        (activeReferenceIndex >= 0
                             ? referenceTargets[activeReferenceIndex].path
                             : (referenceTargets.size() == 1
                                    ? referenceTargets.front().path
                                    : std::string("auto"))),
                    cv::Point(10, 60), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    kYellow, 2);
        cv::putText(displayFrame,
                    "Matches/Inliers/PnP: " +
                        std::to_string(goodMatchCount) + "/" +
                        std::to_string(homographyInlierCount) + "/" +
                        std::to_string(poseInlierCount),
                    cv::Point(10, 90), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    poseVisible ? kYellow : kRed, 2);
        cv::putText(displayFrame,
                    "Targets loaded: " +
                        std::to_string(referenceTargets.size()),
                    cv::Point(10, 120), cv::FONT_HERSHEY_SIMPLEX, 0.55,
                    kYellow, 2);
        cv::putText(displayFrame,
                    "Hold frames left: " +
                        std::to_string(std::max(0, kTrackingHoldFrames -
                                                   framesSinceReliablePose)),
                    cv::Point(10, 150), cv::FONT_HERSHEY_SIMPLEX, 0.55,
                    kYellow, 2);
        cv::putText(displayFrame,
                    "[s] save  [q] quit",
                    cv::Point(10, 180), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    kYellow, 2);

        // Once the hold window expires, fully clear the tracked state.
        if (!poseVisible) {
            smoothedRvec.release();
            smoothedTvec.release();
            smoothedTargetCorners.clear();
            activeReferenceIndex = -1;
            framesSinceReliablePose = kTrackingHoldFrames + 1;
        }

        lastTrackingOk = trackingOk;
        previousGray = frameGray.clone();

        cv::imshow(kWindowName, displayFrame);

        int key = cv::waitKey(sceneSource.useStaticImage ? 30 : 1) & 0xFF;
        if (key == 'q') {
            break;
        } else if (key == 's') {
            std::string filename = generateScreenshotFilename();
            cv::imwrite(filename, displayFrame);
            std::cout << "Screenshot saved to " << filename << std::endl;
        }
    }

    if (sceneSource.capture.isOpened()) {
        sceneSource.capture.release();
    }
    cv::destroyAllWindows();
    return 0;
}
