/**
 * @file harris.cpp
 *
 * Authors: Joseph Defendre,
 *          Sourav Das
 *
 * Date: March 16, 2026
 *
 * @brief Standalone Harris corner feature detection program with interactive controls.
 *
 * Captures live webcam frames, computes the Harris corner response,
 * and overlays detected corners on the display.  The user can adjust
 * the detection threshold, block size, and aperture size at runtime.
 */
#include <iostream>
#include <string>
#include <vector>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include "opencv2/opencv.hpp"

/// Default Harris response threshold (range 50-250).
static const int DEFAULT_THRESHOLD  = 150;
static const int THRESHOLD_MIN      = 50;
static const int THRESHOLD_MAX      = 250;
static const int THRESHOLD_STEP     = 10;

/// Harris free parameter (commonly 0.04).
static const double HARRIS_K = 0.04;

/// Corner circle drawing radius and thickness.
static const int CORNER_RADIUS    = 5;
static const int CORNER_THICKNESS = 2;

/// Colour used to draw detected corners (green).
static const cv::Scalar CORNER_COLOUR(0, 255, 0);

/// Colour used for HUD text (neon green).
static const cv::Scalar HUD_COLOUR(57, 255, 20);

/// HUD font parameters.
static const int    HUD_FONT      = cv::FONT_HERSHEY_SIMPLEX;
static const double HUD_SCALE     = 0.55;
static const int    HUD_THICKNESS = 1;
static const int    HUD_LINE_HEIGHT = 22;

/// Allowed block sizes and aperture sizes for cycling.
static const std::vector<int> BLOCK_SIZES   = {3, 5, 7};
static const std::vector<int> KSIZE_OPTIONS = {3, 5, 7};

/** Maximum width used for static-image display. */
static const int MAX_STATIC_DISPLAY_WIDTH = 1280;

/**
 * @brief Generates a timestamped filename for saving screenshots.
 * @return A string of the form "assets/harris_YYYYMMDD_HHMMSS.png".
 */
static std::string generateScreenshotPath() {
    std::time_t now = std::time(nullptr);
    std::tm *ltm = std::localtime(&now);

    std::ostringstream oss;
    oss << "assets/harris_"
        << (1900 + ltm->tm_year)
        << std::setfill('0') << std::setw(2) << (1 + ltm->tm_mon)
        << std::setw(2) << ltm->tm_mday << "_"
        << std::setw(2) << ltm->tm_hour
        << std::setw(2) << ltm->tm_min
        << std::setw(2) << ltm->tm_sec
        << ".png";
    return oss.str();
}

/**
 * @brief Finds the next value in a cyclic list.
 * @param options  The ordered list of allowed values.
 * @param current  The current value.
 * @return The next value in the cycle (wraps around).
 */
static int cycleValue(const std::vector<int> &options, int current) {
    for (size_t i = 0; i < options.size(); ++i) {
        if (options[i] == current) {
            return options[(i + 1) % options.size()];
        }
    }
    return options[0];
}

/**
 * @brief Draws a simple heads-up display with detection parameters.
 * @param frame       The image on which to draw.
 * @param threshold   Current Harris threshold value.
 * @param blockSize   Current block size.
 * @param ksize       Current aperture (Sobel) size.
 * @param cornerCount Number of corners detected in this frame.
 */
static void drawHUD(cv::Mat &frame, int threshold, int blockSize,
                    int ksize, int cornerCount, bool useStaticImage) {
    int y = 25;
    auto put = [&](const std::string &text) {
        cv::putText(frame, text, cv::Point(10, y),
                    HUD_FONT, HUD_SCALE, HUD_COLOUR, HUD_THICKNESS,
                    cv::LINE_AA);
        y += HUD_LINE_HEIGHT;
    };

    put("Threshold: " + std::to_string(threshold) + "  [+/-]");
    put("Block size: " + std::to_string(blockSize) + "  [b]");
    put("Ksize: " + std::to_string(ksize) + "  [k]");
    put("Corners: " + std::to_string(cornerCount));
    if (useStaticImage) {
        put("Input: static image");
    }
    put("[s] save  [q] quit");
}

/**
 * @brief Resizes a static image for easier on-screen viewing.
 * @param image Input image.
 * @return Either the original image or a downscaled copy.
 */
static cv::Mat resizeForDisplay(const cv::Mat &image) {
    if (image.cols <= MAX_STATIC_DISPLAY_WIDTH) {
        return image.clone();
    }

    double scale = static_cast<double>(MAX_STATIC_DISPLAY_WIDTH) /
                   static_cast<double>(image.cols);
    cv::Mat resized;
    cv::resize(image, resized, cv::Size(), scale, scale, cv::INTER_AREA);
    return resized;
}

/**
 * @brief Computes Harris corners and overlays local maxima on the frame.
 * @param frame Input/output BGR image.
 * @param threshold Threshold in normalized Harris response space.
 * @param blockSize Harris block size.
 * @param ksize Sobel aperture size.
 * @return Number of detected feature points.
 */
static int renderHarrisDetections(cv::Mat &frame, int threshold,
                                  int blockSize, int ksize) {
    cv::Mat gray, harrisResponse, harrisNorm, dilatedResponse;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);

    harrisResponse = cv::Mat::zeros(gray.size(), CV_32FC1);
    cv::cornerHarris(gray, harrisResponse, blockSize, ksize, HARRIS_K);

    cv::normalize(harrisResponse, harrisNorm, 0, 255, cv::NORM_MINMAX,
                  CV_32FC1);
    cv::dilate(harrisNorm, dilatedResponse, cv::Mat());

    int cornerCount = 0;
    for (int r = 1; r < harrisNorm.rows - 1; ++r) {
        for (int c = 1; c < harrisNorm.cols - 1; ++c) {
            float response = harrisNorm.at<float>(r, c);
            bool isLocalMaximum =
                response == dilatedResponse.at<float>(r, c);

            if (response > threshold && isLocalMaximum) {
                cv::circle(frame, cv::Point(c, r),
                           CORNER_RADIUS, CORNER_COLOUR, CORNER_THICKNESS,
                           cv::LINE_AA);
                ++cornerCount;
            }
        }
    }

    return cornerCount;
}

/**
 * @brief Programme entry point.
 * @return 0 on normal exit, 1 on camera failure.
 */
int main(int argc, char *argv[]) {
    bool useStaticImage = argc > 1;
    std::string imagePath;
    cv::Mat staticImage;
    cv::VideoCapture camera;

    if (useStaticImage) {
        imagePath = argv[1];
        staticImage = cv::imread(imagePath);
        if (staticImage.empty()) {
            std::cerr << "Error: could not load image: " << imagePath
                      << std::endl;
            return 1;
        }
        staticImage = resizeForDisplay(staticImage);
    } else {
        camera.open(0);
        if (!camera.isOpened()) {
            std::cerr << "Error: could not open webcam." << std::endl;
            return 1;
        }
        camera.set(cv::CAP_PROP_BUFFERSIZE, 1);
        camera.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
        camera.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
        camera.set(cv::CAP_PROP_FPS, 30);
    }

    std::filesystem::create_directories("assets");

    int threshold = DEFAULT_THRESHOLD;
    int blockSize = BLOCK_SIZES[0];
    int ksize     = KSIZE_OPTIONS[0];

    cv::Mat frame;

    std::cout << "Harris Corner Detector" << std::endl;
    if (useStaticImage) {
        std::cout << "  input image: " << imagePath << std::endl;
    } else {
        std::cout << "  input: default webcam" << std::endl;
    }
    std::cout << "  +/-  adjust threshold" << std::endl;
    std::cout << "  b    cycle block size" << std::endl;
    std::cout << "  k    cycle aperture size" << std::endl;
    std::cout << "  s    save screenshot" << std::endl;
    std::cout << "  q    quit" << std::endl;

    while (true) {
        if (useStaticImage) {
            frame = staticImage.clone();
        } else {
            camera >> frame;
        }
        if (frame.empty()) {
            std::cerr << "Warning: blank frame grabbed." << std::endl;
            break;
        }

        int cornerCount = renderHarrisDetections(frame, threshold,
                                                 blockSize, ksize);

        // Overlay HUD information.
        drawHUD(frame, threshold, blockSize, ksize, cornerCount,
                useStaticImage);

        cv::imshow("Harris Corner Detector", frame);

        // Process keyboard input (wait ~30 ms per frame).
        int key = cv::waitKey(30) & 0xFF;
        if (key == 'q') {
            break;
        } else if (key == '+' || key == '=') {
            threshold = std::min(threshold + THRESHOLD_STEP, THRESHOLD_MAX);
            std::cout << "Threshold: " << threshold << std::endl;
        } else if (key == '-' || key == '_') {
            threshold = std::max(threshold - THRESHOLD_STEP, THRESHOLD_MIN);
            std::cout << "Threshold: " << threshold << std::endl;
        } else if (key == 'b') {
            blockSize = cycleValue(BLOCK_SIZES, blockSize);
            std::cout << "Block size: " << blockSize << std::endl;
        } else if (key == 'k') {
            ksize = cycleValue(KSIZE_OPTIONS, ksize);
            std::cout << "Ksize: " << ksize << std::endl;
        } else if (key == 's') {
            std::string path = generateScreenshotPath();
            if (cv::imwrite(path, frame)) {
                std::cout << "Screenshot saved: " << path << std::endl;
            } else {
                std::cerr << "Error: failed to save screenshot." << std::endl;
            }
        }
    }

    if (camera.isOpened()) {
        camera.release();
    }
    cv::destroyAllWindows();
    return 0;
}
