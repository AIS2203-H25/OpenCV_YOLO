#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <fstream>
#include <format>

using namespace cv;
using namespace dnn;

namespace {
    bool windowClosed(const std::string &windowTitle) {
        return getWindowProperty(windowTitle, WND_PROP_VISIBLE) < 1;
    }

    // Function to get class names
    std::vector<std::string> getClassNames(const std::string &classFile) {
        std::vector<std::string> classNames;
        std::ifstream ifs(classFile.c_str());
        std::string line;
        while (getline(ifs, line)) {
            classNames.emplace_back(line);
        }
        return classNames;
    }

    // Function to draw bounding boxes
    void drawPred(int classId, float conf, int left, int top, int right, int bottom, Mat &frame,
                  const std::vector<std::string> &classNames) {
        rectangle(frame, Point(left, top), Point(right, bottom), Scalar(255, 178, 50), 3);

        std::string label = std::format("{:.2f}", conf);
        if (!classNames.empty()) {
            CV_Assert(classId < classNames.size());
            label = classNames[classId] + ": " + label;
        }

        int baseLine;
        const auto labelSize = getTextSize(label, FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
        top = max(top, labelSize.height);
        rectangle(frame, Point(left, top - labelSize.height),
                  Point(left + labelSize.width, top + baseLine), Scalar::all(255), FILLED);
        putText(frame, label, Point(left, top), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 0), 1);
    }
}

int main() {
    // Load YOLO config and weights
    std::string modelConfiguration = "data/yolov7-tiny.cfg";
    std::string modelWeights = "data/yolov7-tiny.weights";

    Net net = readNetFromONNX("data/yolo11n.onnx");
    net.setPreferableBackend(DNN_BACKEND_OPENCV);
    net.setPreferableTarget(DNN_TARGET_CPU);

    // Load the COCO class names
    std::string classesFile = "data/coco.names";
    std::vector<std::string> classNames = getClassNames(classesFile);

    // Open video capture (from camera or video file)
    VideoCapture cap(0); // 0 for webcam, or pass a video file path

    std::string windowName{"YOLO Object Detection"};
    namedWindow(windowName);

    Mat frame, blob;

    Size size(640, 640);
    while (cap.read(frame)) {
        cv::Mat originalImage = frame.clone();
        int height = originalImage.rows;
        int width = originalImage.cols;
        int length = std::max(height, width);
        cv::Mat image = cv::Mat::zeros(length, length, CV_8UC3);
        originalImage.copyTo(image(cv::Rect(0, 0, width, height)));

        // Create a 4D blob from the frame
        blobFromImage(image, blob, 1 / 255.0, size, {}, true, false);
        net.setInput(blob);

        // Run forward pass
        std::vector<Mat> outs;
        net.forward(outs);

        // Extract the first output and reshape if necessary
        cv::Mat output = outs[0];

        // If output is not 2D, reshape it (e.g., for YOLO, it may be 3D: [1, N, M])
        if (output.dims > 2) {
            output = output.reshape(1, output.size[1]); // Flatten to 2D if required
        }

        // Transpose if needed (verify first)
        cv::Mat transposedOutput = output.t(); // Transpose output for processing
        int rows = transposedOutput.rows;


        // Post-process detections
        std::vector<int> classIds;
        std::vector<float> confidences;
        std::vector<Rect> boxes;
        float confThreshold = 0.5f;
        float nmsThreshold = 0.4f;

        for (int i = 0; i < rows; ++i) {
            // auto data = reinterpret_cast<float *>(outs.data);
            // for (int j = 0; j < out.rows; ++j, data += out.cols) {
            Mat scores = transposedOutput.row(i).colRange(4, transposedOutput.cols);
            Point classIdPoint;
            double confidence;
            minMaxLoc(scores, nullptr, &confidence, nullptr, &classIdPoint);
            if (confidence > confThreshold && confidence < 100) {
                // Extract bounding box coordinates
                float centerX = transposedOutput.at<float>(i, 0);
                float centerY = transposedOutput.at<float>(i, 1);
                float width = transposedOutput.at<float>(i, 2);
                float height = transposedOutput.at<float>(i, 3);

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
