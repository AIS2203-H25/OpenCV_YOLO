#ifndef COMMON_HPP
#define COMMON_HPP

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

#include <fstream>
#include <format>


inline bool windowClosed(const std::string &windowTitle) {
    return getWindowProperty(windowTitle, cv::WND_PROP_VISIBLE) < 1;
}


class BoxDrawer {
public:
    BoxDrawer(float confThreshold, float nmsThreshold)
        : confThreshold(confThreshold),
          nmsThreshold(nmsThreshold),
          classNames(getClassNames("data/coco.names")) {
    }

    void draw(cv::Mat &frame, const std::vector<int> &classIds,
              const std::vector<float> &confidences,
              const std::vector<cv::Rect> &boxes) const {
        // Non-maximum suppression to remove redundant overlapping boxes
        std::vector<int> indices;
        cv::dnn::NMSBoxes(boxes, confidences, confThreshold, nmsThreshold, indices);

        for (const int idx: indices) {
            const cv::Rect &box = boxes[idx];
            drawPred(classIds[idx], confidences[idx], box.x, box.y, box.x + box.width, box.y + box.height, frame,
                     classNames);
        }
    }

private:
    float confThreshold;
    float nmsThreshold;
    std::vector<std::string> classNames;

    static void drawPred(int classId, float conf, int left, int top, int right, int bottom, cv::Mat &frame,
                         const std::vector<std::string> &classNames) {
        rectangle(frame, cv::Point(left, top), cv::Point(right, bottom), cv::Scalar(255, 178, 50), 3);

        std::string label = std::format("{:.2f}", conf);
        if (!classNames.empty()) {
            CV_Assert(classId < classNames.size());
            label = classNames[classId] + ": " + label;
        }

        int baseLine;
        const auto labelSize = getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
        top = cv::max(top, labelSize.height);
        rectangle(frame, cv::Point(left, top - labelSize.height),
                  cv::Point(left + labelSize.width, top + baseLine), cv::Scalar::all(255), cv::FILLED);
        putText(frame, label, cv::Point(left, top), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
    }

    static std::vector<std::string> getClassNames(const std::string &classFile) {
        std::vector<std::string> classNames;
        std::ifstream ifs(classFile.c_str());
        std::string line;
        while (getline(ifs, line)) {
            classNames.emplace_back(line);
        }

        return classNames;
    }
};


#endif //COMMON_HPP
