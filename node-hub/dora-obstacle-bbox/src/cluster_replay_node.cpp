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

#include "obstacle_bbox/cluster_frame.hpp"

// 离线点簇回放源：读取带簇编号的文本 / 二进制点簇文件，按固定频率重复发布到
// `clustered_pointcloud`，替代 euclidean_cluster（数据格式与它的输出逐字节相同），
// 使 `dora run` 一条命令即可跑通包围盒估计。
//
// 用法：cluster_replay <clusters.txt|clusters.bin> [rate_hz] [loops]
namespace {

constexpr const char* kOutputTopic = "clustered_pointcloud";
constexpr double kBaseTimestamp = 1735689600.0;
constexpr double kDefaultRateHz = 10.0;
constexpr int kDefaultLoops = 3;

void printUsage() {
    std::cout << "usage: cluster_replay <clusters.txt|clusters.bin> [rate_hz] [loops]\n";
}

std::string lowercaseExtension(const std::string& path) {
    std::string extension = std::filesystem::path(path).extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char character) {
                       return static_cast<char>(std::tolower(character));
                   });
    return extension;
}

bool loadClusters(const std::string& path, std::vector<obstacle_bbox::PointXYZC>& points,
                  std::string& error) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        error = "cannot open " + path;
        return false;
    }

    if (lowercaseExtension(path) == ".bin") {
        const std::vector<char> data((std::istreambuf_iterator<char>(file)),
                                     std::istreambuf_iterator<char>());
        double timestamp = 0.0;
        return obstacle_bbox::decodeClusterFrame(data.data(), data.size(), timestamp, points);
    }
    return obstacle_bbox::loadClusterText(file, points, error);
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

    std::vector<obstacle_bbox::PointXYZC> points;
    std::string error;
    if (!loadClusters(input_path, points, error)) {
        std::cerr << "[cluster_replay] " << input_path << ": "
                  << (error.empty() ? "invalid cluster frame" : error) << std::endl;
        return 1;
    }

    int max_label = -1;
    for (const obstacle_bbox::PointXYZC& point : points) {
        max_label = std::max(max_label, static_cast<int>(point.cluster));
    }

    void* dora_context = init_dora_context_from_env();
    if (dora_context == nullptr) {
        std::cerr << "[cluster_replay] Failed to initialize dora context" << std::endl;
        return 1;
    }

    const auto period =
        std::chrono::microseconds(static_cast<long long>(1000000.0 / rate_hz));
    std::cout << "[cluster_replay] file=" << input_path << " points=" << points.size()
              << " clusters=" << (max_label + 1) << " rate=" << rate_hz << "Hz loops=" << loops
              << std::endl;

    for (int loop = 0; loop < loops; ++loop) {
        const double timestamp = kBaseTimestamp + static_cast<double>(loop) * 0.1;
        const std::vector<char> data = obstacle_bbox::encodeClusterFrame(timestamp, points);
        if (dora_send_output(dora_context, kOutputTopic, std::strlen(kOutputTopic), data.data(),
                             data.size()) != 0) {
            std::cerr << "[cluster_replay] Failed to publish loop " << loop << std::endl;
            break;
        }
        std::cout << "[cluster_replay] loop " << loop + 1 << "/" << loops
                  << " timestamp=" << timestamp << std::endl;
        std::this_thread::sleep_for(period);
    }

    free_dora_context(dora_context);
    return 0;
}
