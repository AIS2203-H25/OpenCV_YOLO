#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

#include "common.hpp"

using namespace cv;
using namespace dnn;


int main() {
    // Load YOLO config and weights
    std::string modelConfiguration = "data/yolov7-tiny.cfg";
    std::string modelWeights = "data/yolov7-tiny.weights";

    Net net = readNetFromDarknet(modelConfiguration, modelWeights);
    net.setPreferableBackend(DNN_BACKEND_OPENCV);
    net.setPreferableTarget(DNN_TARGET_CPU);

    VideoCapture cap(0);

    std::string windowName{"YOLO Object Detection"};
    namedWindow(windowName);

    Mat frame, blob;

    float confThreshold = 0.5f;
    float nmsThreshold = 0.4f;
    BoxDrawer drawer(confThreshold, nmsThreshold);

    Size size(640, 640);
    while (cap.read(frame)) {
        // Create a 4D blob from the frame
        blobFromImage(frame, blob, 1 / 255.0, size, {}, true, false);
        net.setInput(blob);

        // Run forward pass
        std::vector<Mat> outs;
        net.forward(outs);

        const Mat& out = outs.front();

        // Post-process detections
        std::vector<int> classIds;
        std::vector<float> confidences;
        std::vector<Rect> boxes;

        for (int i = 0; i < out.rows; ++i) {
            Mat scores = out.row(i).colRange(5, out.cols);
            Point classIdPoint;
            double confidence;
            minMaxLoc(scores, nullptr, &confidence, nullptr, &classIdPoint);
            if (confidence > confThreshold) {
                // Extract bounding box coordinates
                float centerX = out.at<float>(i, 0) * frame.cols;
                float centerY = out.at<float>(i, 1) * frame.rows;
                float width = out.at<float>(i, 2) * frame.cols;
                float height = out.at<float>(i, 3) * frame.rows;

                // Calculate top-left corner of the bounding box
                int x = static_cast<int>(centerX - 0.5 * width);
                int y = static_cast<int>(centerY - 0.5 * height);
                int w = static_cast<int>(width);
                int h = static_cast<int>(height);

                classIds.push_back(classIdPoint.x);
                confidences.emplace_back(static_cast<float>(confidence));
                boxes.emplace_back(x, y, w, h);
            }
        }

        drawer.draw(frame, classIds, confidences, boxes);

        // Display the frame
        imshow(windowName, frame);

        // Break if the user presses 'q' or exits app
        const auto key = waitKey(1) == 'q';
        if (windowClosed(windowName) || key) {
            break;
        }
    }

    return 0;
}
