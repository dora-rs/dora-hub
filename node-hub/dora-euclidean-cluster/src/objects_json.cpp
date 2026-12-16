#include "euclidean_cluster/objects_json.hpp"

#include <cmath>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <string>

namespace euclidean_cluster {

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

void writePointArray(std::ostream& out, const Vec3f (&points)[8], char component) {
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

std::string objectsToJson(const CloudHeader& header,
                          const std::vector<LidarRawObject>& objects) {
    std::ostringstream out;
    out << "{\n";
    out << "  \"version\": \"" << kObjectsSchemaVersion << "\",\n";
    out << "  \"header\": {\"frame_id\": ";
    writeJsonString(out, header.frame_id);
    out << ", \"timestamp\": ";
    writeDouble(out, header.timestamp);
    out << "},\n";
    out << "  \"objs\": [";
    for (std::size_t i = 0; i < objects.size(); ++i) {
        const LidarRawObject& object = objects[i];
        out << (i == 0 ? "\n" : ",\n");
        out << "    {\n";
        out << "      \"bbox_point\": {\"x\": ";
        writePointArray(out, object.corners, 'x');
        out << ", \"y\": ";
        writePointArray(out, object.corners, 'y');
        out << ", \"z\": ";
        writePointArray(out, object.corners, 'z');
        out << "},\n";
        out << "      \"lwh\": {\"x\": ";
        writeFloat(out, object.lwh.x);
        out << ", \"y\": ";
        writeFloat(out, object.lwh.y);
        out << ", \"z\": ";
        writeFloat(out, object.lwh.z);
        out << "},\n";
        out << "      \"x_pos\": ";
        writeFloat(out, object.position.x);
        out << ",\n      \"y_pos\": ";
        writeFloat(out, object.position.y);
        out << ",\n      \"z_pos\": ";
        writeFloat(out, object.position.z);
        out << "\n    }";
    }
    if (!objects.empty()) {
        out << "\n  ";
    }
    out << "]\n}\n";
    return out.str();
}

}  // namespace euclidean_cluster
