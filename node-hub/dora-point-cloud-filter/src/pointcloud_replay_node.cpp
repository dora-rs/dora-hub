#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

extern "C" {
#include "node_api.h"
}

#include "point_cloud_filter/pointcloud_codec.hpp"

// 雷达离线回放源：读取 PCD / XYZI 文本 / XYZI 二进制点云文件，按固定频率重复
// 发布到 `pointcloud`，替代真实雷达，使 `dora run` 一条命令即可跑通滤波链。
//
// 用法：pointcloud_replay <cloud.pcd|cloud.txt|cloud.bin> [rate_hz] [loops]
//
// 时间戳按 rate_hz 递增（相邻帧间隔 1/rate_hz 秒），因此时域门控的判定完全由
// 消息时间戳决定，与 dora 的投递抖动无关，验收结果可复现。
namespace {

constexpr const char* kPointCloudTopic = "pointcloud";
constexpr double kBaseTimestamp = 1735689600.0;
constexpr double kDefaultRateHz = 10.0;
constexpr int kDefaultLoops = 3;

void printUsage() {
    std::cout << "usage: pointcloud_replay <cloud.pcd|cloud.txt|cloud.bin> [rate_hz] [loops]\n";
}

std::string lowercaseExtension(const std::string& path) {
    std::string extension = std::filesystem::path(path).extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char character) {
                       return static_cast<char>(std::tolower(character));
                   });
    return extension;
}

bool loadCloud(const std::string& path, point_cloud_filter::PointCloudFrame& frame,
               std::string& error) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        error = "cannot open " + path;
        return false;
    }

    const std::string extension = lowercaseExtension(path);
    if (extension == ".pcd") {
        return point_cloud_filter::loadPcd(file, kBaseTimestamp, "lidar", frame, error);
    }
    if (extension == ".bin") {
        const std::vector<char> data((std::istreambuf_iterator<char>(file)),
                                     std::istreambuf_iterator<char>());
        frame.header.frame_id = "lidar";
        return point_cloud_filter::decodeXyzi(data.data(), data.size(), frame);
    }
    return point_cloud_filter::loadXyziText(file, kBaseTimestamp, "lidar", frame, error);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        printUsage();
        return 1;
    }

    const std::string input_path = argv[1];
    const double rate_hz = argc > 2 ? std::max(0.1, std::atof(argv[2])) : kDefaultRateHz;
    const int loops = argc > 3 ? std::max(1, std::atoi(argv[3])) : kDefaultLoops;

    point_cloud_filter::PointCloudFrame frame;
    std::string error;
    if (!loadCloud(input_path, frame, error)) {
        std::cerr << "[pointcloud_replay] " << input_path << ": " << error << std::endl;
        return 1;
    }

    void* dora_context = init_dora_context_from_env();
    if (dora_context == nullptr) {
        std::cerr << "[pointcloud_replay] Failed to initialize dora context" << std::endl;
        return 1;
    }

    const double period_s = 1.0 / rate_hz;
    const auto period = std::chrono::microseconds(
        static_cast<long long>(1000000.0 * period_s));
    std::cout << "[pointcloud_replay] file=" << input_path << " points=" << frame.points.size()
              << " rate=" << rate_hz << "Hz loops=" << loops << std::endl;

    for (int loop = 0; loop < loops; ++loop) {
        frame.header.timestamp = kBaseTimestamp + static_cast<double>(loop) * period_s;
        const std::vector<char> data = point_cloud_filter::encodeXyzi(frame);
        if (dora_send_output(dora_context, kPointCloudTopic, std::strlen(kPointCloudTopic),
                             data.data(), data.size()) != 0) {
            std::cerr << "[pointcloud_replay] Failed to publish loop " << loop << std::endl;
            break;
        }
        std::cout << "[pointcloud_replay] loop " << loop + 1 << "/" << loops
                  << " timestamp=" << frame.header.timestamp << std::endl;
        std::this_thread::sleep_for(period);
    }

    free_dora_context(dora_context);
    return 0;
}
