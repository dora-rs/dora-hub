#include "obstacle_bbox/obstacle_json.hpp"

#include <cmath>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <string>

#include "obstacle_bbox/obb.hpp"

namespace obstacle_bbox {

namespace {

void writeFloat(std::ostream& out, float value) {
    if (!std::isfinite(value)) {
        out << '0';
        return;
    }
    out << std::setprecision(9) << value;
}

void writeDouble(std::ostream& out, double value) {
    if (!std::isfinite(value)) {
        out << '0';
        return;
    }
    out << std::setprecision(17) << value;
}

void writeJsonString(std::ostream& out, const std::string& value) {
    out << '"';
    for (const char character : value) {
        switch (character) {
            case '"':
                out << "\\\"";
                break;
            case '\\':
                out << "\\\\";
                break;
            case '\n':
                out << "\\n";
                break;
            case '\r':
                out << "\\r";
                break;
            case '\t':
                out << "\\t";
                break;
            default:
                out << character;
                break;
        }
    }
    out << '"';
}

void writeHeader(std::ostream& out, const Header& header) {
    out << "  \"header\": {\"frame_id\": ";
    writeJsonString(out, header.frame_id);
    out << ", \"timestamp\": ";
    writeDouble(out, header.timestamp);
    out << "},\n";
}

void writeVec3(std::ostream& out, const Vec3f& value) {
    out << "{\"x\": ";
    writeFloat(out, value.x);
    out << ", \"y\": ";
    writeFloat(out, value.y);
    out << ", \"z\": ";
    writeFloat(out, value.z);
    out << '}';
}

void writeFloatArray(std::ostream& out, const Vec3f (&points)[8], char component) {
    out << '[';
    for (std::size_t i = 0; i < 8; ++i) {
        if (i > 0) {
            out << ", ";
        }
        if (component == 'x') {
            writeFloat(out, points[i].x);
        } else if (component == 'y') {
            writeFloat(out, points[i].y);
        } else {
            writeFloat(out, points[i].z);
        }
    }
    out << ']';
}

}  // namespace

std::string obstacleListToJson(const ObstacleList& list) {
    std::ostringstream out;
    out << "{\n";
    out << "  \"version\": \"" << kObstacleListSchemaVersion << "\",\n";
    out << "  \"schema\": \"dora_nav.obstacle_list\",\n";
    out << "  \"units\": {\"length\": \"m\", \"angle\": \"rad\", \"time\": \"s\"},\n";
    writeHeader(out, list.header);
    out << "  \"count\": " << list.obstacles.size() << ",\n";
    out << "  \"obstacles\": [";
    for (std::size_t i = 0; i < list.obstacles.size(); ++i) {
        const Obstacle& obstacle = list.obstacles[i];
        const OrientedBox& box = obstacle.box;
        const Quaternion orientation = yawToQuaternion(box.yaw);
        const float radius = 0.5F * std::sqrt(box.dimensions.x * box.dimensions.x +
                                             box.dimensions.y * box.dimensions.y);

        out << (i == 0 ? "\n" : ",\n");
        out << "    {\n";
        out << "      \"id\": \"obstacle_" << obstacle.cluster_id << "\",\n";
        out << "      \"cluster_id\": " << obstacle.cluster_id << ",\n";
        out << "      \"shape\": \"box\",\n";
        out << "      \"dimensions\": ";
        writeVec3(out, box.dimensions);
        out << ",\n";
        out << "      \"pose\": {\n";
        out << "        \"frame_id\": ";
        writeJsonString(out, list.header.frame_id);
        out << ",\n        \"position\": ";
        writeVec3(out, box.center);
        out << ",\n        \"orientation\": {\"x\": ";
        writeDouble(out, orientation.x);
        out << ", \"y\": ";
        writeDouble(out, orientation.y);
        out << ", \"z\": ";
        writeDouble(out, orientation.z);
        out << ", \"w\": ";
        writeDouble(out, orientation.w);
        out << "},\n        \"yaw\": ";
        writeFloat(out, box.yaw);
        out << "\n      },\n";

        out << "      \"footprint\": [";
        for (std::size_t corner = 0; corner < 4; ++corner) {
            if (corner > 0) {
                out << ", ";
            }
            out << "{\"x\": ";
            writeFloat(out, box.footprint[corner].x);
            out << ", \"y\": ";
            writeFloat(out, box.footprint[corner].y);
            out << '}';
        }
        out << "],\n";

        out << "      \"bbox_corners\": {\"x\": ";
        writeFloatArray(out, box.corners, 'x');
        out << ", \"y\": ";
        writeFloatArray(out, box.corners, 'y');
        out << ", \"z\": ";
        writeFloatArray(out, box.corners, 'z');
        out << "},\n";
        out << "      \"centroid\": ";
        writeVec3(out, obstacle.centroid);
        out << ",\n      \"radius\": ";
        writeFloat(out, radius);
        out << ",\n";

        const Quality& quality = obstacle.quality;
        out << "      \"quality\": {\n";
        out << "        \"point_count\": " << quality.point_count << ",\n";
        out << "        \"fill_ratio\": ";
        writeFloat(out, quality.fill_ratio);
        out << ",\n        \"score\": ";
        writeFloat(out, quality.score);
        out << ",\n        \"status\": \"" << (quality.valid() ? "valid" : "degraded")
            << "\",\n";
        out << "        \"flags\": [";
        bool first_flag = true;
        auto writeFlag = [&out, &first_flag](const char* flag) {
            out << (first_flag ? "\"" : ", \"") << flag << '"';
            first_flag = false;
        };
        if (quality.sparse) {
            writeFlag("sparse");
        }
        if (quality.truncated) {
            writeFlag("truncated");
        }
        if (quality.degenerate_yaw) {
            writeFlag("degenerate_yaw");
        }
        if (quality.thin) {
            writeFlag("thin");
        }
        out << "]\n";
        out << "      }\n";
        out << "    }";
    }
    if (!list.obstacles.empty()) {
        out << "\n  ";
    }
    out << "]\n}\n";
    return out.str();
}

std::string statsToJson(const Header& header, const FrameStats& stats, double total_ms) {
    std::ostringstream out;
    out << "{\n";
    out << "  \"version\": \"" << kObstacleListSchemaVersion << "\",\n";
    writeHeader(out, header);
    out << "  \"input_points\": " << stats.input_points << ",\n";
    out << "  \"invalid_points\": " << stats.invalid_points << ",\n";
    out << "  \"filtered_range_points\": " << stats.filtered_range_points << ",\n";
    out << "  \"clusters\": " << stats.clusters << ",\n";
    out << "  \"obstacles\": " << stats.obstacles << ",\n";
    out << "  \"filtered_small_clusters\": " << stats.filtered_small_clusters << ",\n";
    out << "  \"filtered_size_clusters\": " << stats.filtered_size_clusters << ",\n";
    out << "  \"sparse\": " << stats.sparse << ",\n";
    out << "  \"truncated\": " << stats.truncated << ",\n";
    out << "  \"degenerate_yaw\": " << stats.degenerate_yaw << ",\n";
    out << "  \"thin\": " << stats.thin << ",\n";
    out << "  \"obb_ms\": ";
    writeDouble(out, stats.obb_ms);
    out << ",\n  \"total_ms\": ";
    writeDouble(out, total_ms);
    out << "\n}\n";
    return out.str();
}

}  // namespace obstacle_bbox
