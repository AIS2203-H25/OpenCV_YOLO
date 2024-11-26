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

    // Load the COCO class names
    std::string classesFile = "data/coco.names";
    std::vector<std::string> classNames = getClassNames(classesFile);

    VideoCapture cap(0);

    std::string windowName{"YOLO Object Detection"};
    namedWindow(windowName);

    Mat frame, blob;

    Size size(640, 640);
    while (cap.read(frame)) {
        // Create a 4D blob from the frame
        blobFromImage(frame, blob, 1 / 255.0, size, {}, true, false);
        net.setInput(blob);

        // Run forward pass
        std::vector<Mat> outs;
        net.forward(outs);

        // Post-process detections
        std::vector<int> classIds;
        std::vector<float> confidences;
        std::vector<Rect> boxes;
        float confThreshold = 0.5f;
        float nmsThreshold = 0.4f;

        for (const auto &out: outs) {
            auto data = reinterpret_cast<float *>(out.data);
            for (int j = 0; j < out.rows; ++j, data += out.cols) {
                Mat scores = out.row(j).colRange(5, out.cols);
                Point classIdPoint;
                double confidence;
                minMaxLoc(scores, nullptr, &confidence, nullptr, &classIdPoint);
                if (confidence > confThreshold) {
                    int centerX = static_cast<int>(data[0] * frame.cols);
                    int centerY = static_cast<int>(data[1] * frame.rows);
                    int width = static_cast<int>(data[2] * frame.cols);
                    int height = static_cast<int>(data[3] * frame.rows);
                    int left = centerX - width / 2;
                    int top = centerY - height / 2;
                    classIds.push_back(classIdPoint.x);
                    confidences.emplace_back(static_cast<float>(confidence));
                    boxes.emplace_back(left, top, width, height);
                }
            }
        }

        // Non-maximum suppression to remove redundant overlapping boxes
        std::vector<int> indices;
        NMSBoxes(boxes, confidences, confThreshold, nmsThreshold, indices);

        for (int idx: indices) {
            Rect box = boxes[idx];
            drawPred(classIds[idx], confidences[idx], box.x, box.y, box.x + box.width, box.y + box.height, frame,
                     classNames);
        }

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
