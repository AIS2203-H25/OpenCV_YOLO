#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

#include "common.hpp"

using namespace cv;
using namespace dnn;


int main() {
    Net net = readNetFromONNX("data/yolo11n.onnx");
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
        int height = frame.rows;
        int width = frame.cols;
        int length = std::max(height, width);
        cv::Mat image = cv::Mat::zeros(length, length, CV_8UC3);
        frame.copyTo(image(cv::Rect(0, 0, width, height)));

        // Create a 4D blob from the frame
        blobFromImage(image, blob, 1 / 255.0, size, {}, true, false);
        net.setInput(blob);

        // Run forward pass
        std::vector<Mat> outs;
        net.forward(outs);

        // Extract the first output and reshape if necessary
        Mat output = outs.front();

        // If output is not 2D, reshape it (e.g., for YOLO, it may be 3D: [1, N, M])
        if (output.dims > 2) {
            output = output.reshape(1, output.size[1]); // Flatten to 2D if required
        }

        // Transpose if needed (verify first)
        const cv::Mat &transposedOutput = output.t(); // Transpose output for processing
        int rows = transposedOutput.rows;


        // Post-process detections
        std::vector<int> classIds;
        std::vector<float> confidences;
        std::vector<Rect> boxes;


        for (int i = 0; i < rows; ++i) {
            Mat scores = transposedOutput.row(i).colRange(4, transposedOutput.cols);
            Point classIdPoint;
            double confidence;
            minMaxLoc(scores, nullptr, &confidence, nullptr, &classIdPoint);
            if (confidence > confThreshold) {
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
