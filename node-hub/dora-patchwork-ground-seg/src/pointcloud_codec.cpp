#include "ground_segmentation/pointcloud_codec.hpp"

#include <cmath>
#include <cstring>
#include <istream>
#include <sstream>
#include <string>
#include <vector>

namespace ground_segmentation {

bool decodeXyzi(const char *data, std::size_t data_len, PointCloudFrame &out) {
    if (data == nullptr || data_len < kPointCloudHeaderSize) {
        return false;
    }

    double timestamp = 0.0;
    std::uint32_t point_count = 0;
    std::memcpy(&timestamp, data, sizeof(timestamp));
    std::memcpy(&point_count, data + sizeof(timestamp), sizeof(point_count));
    if (!std::isfinite(timestamp)) {
        return false;
    }

    const std::uint64_t expected_len = static_cast<std::uint64_t>(kPointCloudHeaderSize) +
                                       static_cast<std::uint64_t>(point_count) *
                                           kPointCloudPointSize;
    if (expected_len != static_cast<std::uint64_t>(data_len)) {
        return false;
    }

    out.header.timestamp = timestamp;
    out.points.resize(point_count);
    for (std::uint32_t i = 0; i < point_count; ++i) {
        const char *point_data = data + kPointCloudHeaderSize + i * kPointCloudPointSize;
        std::memcpy(&out.points[i], point_data, kPointCloudPointSize);
    }
    return true;
}

std::vector<char> encodeXyzi(const PointCloudFrame &frame) {
    const std::uint32_t point_count = static_cast<std::uint32_t>(frame.points.size());
    std::vector<char> buffer(kPointCloudHeaderSize +
                                 static_cast<std::size_t>(point_count) * kPointCloudPointSize,
                             '\0');
    std::memcpy(buffer.data(), &frame.header.timestamp, sizeof(frame.header.timestamp));
    std::memcpy(buffer.data() + sizeof(frame.header.timestamp), &point_count,
                sizeof(point_count));
    for (std::size_t i = 0; i < frame.points.size(); ++i) {
        std::memcpy(buffer.data() + kPointCloudHeaderSize + i * kPointCloudPointSize,
                    &frame.points[i], kPointCloudPointSize);
    }
    return buffer;
}

bool loadXyziText(std::istream &input, double timestamp, const std::string &frame_id,
                  PointCloudFrame &out, std::string &error) {
    if (!std::isfinite(timestamp)) {
        error = "timestamp must be finite";
        return false;
    }

    PointCloudFrame frame;
    frame.header.frame_id = frame_id;
    frame.header.timestamp = timestamp;

    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        if (line_number == 1 && line.size() >= 3 && line.compare(0, 3, "\xEF\xBB\xBF") == 0) {
            line.erase(0, 3);  // 跳过 UTF-8 BOM
        }
        const std::size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos || line[first] == '#') {
            continue;
        }

        std::istringstream values(line);
        PointXYZI point;
        if (!(values >> point.x >> point.y >> point.z)) {
            error = "line " + std::to_string(line_number) +
                    ": expected at least three numbers (x y z)";
            return false;
        }
        values >> std::ws;
        if (!values.eof()) {
            if (!(values >> point.intensity)) {
                error = "line " + std::to_string(line_number) + ": invalid intensity";
                return false;
            }
        }
        frame.points.push_back(point);
    }

    out = std::move(frame);
    error.clear();
    return true;
}

namespace {

struct PcdField {
    std::string name;
    int size{4};
    std::string type{"F"};
};

bool parsePcdHeader(std::istream &input, std::vector<PcdField> &fields, std::size_t &point_count,
                    std::string &data_type, std::string &error) {
    fields.clear();
    std::vector<int> sizes;
    std::vector<std::string> types;
    std::size_t width = 0;
    std::size_t height = 1;
    std::size_t points = 0;
    bool has_points = false;

    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::istringstream header_line(line);
        std::string key;
        header_line >> key;
        if (key == "FIELDS") {
            std::string name;
            std::vector<std::string> names;
            while (header_line >> name) {
                names.push_back(name);
            }
            fields.clear();
            for (const std::string &field_name : names) {
                fields.push_back(PcdField{field_name, 4, "F"});
            }
        } else if (key == "SIZE") {
            sizes.clear();
            int value = 0;
            while (header_line >> value) {
                sizes.push_back(value);
            }
        } else if (key == "TYPE") {
            types.clear();
            std::string value;
            while (header_line >> value) {
                types.push_back(value);
            }
        } else if (key == "COUNT") {
            int value = 0;
            while (header_line >> value) {
                if (value != 1) {
                    error = "PCD COUNT other than 1 is not supported";
                    return false;
                }
            }
        } else if (key == "WIDTH") {
            header_line >> width;
        } else if (key == "HEIGHT") {
            header_line >> height;
        } else if (key == "POINTS") {
            header_line >> points;
            has_points = true;
        } else if (key == "DATA") {
            header_line >> data_type;
            break;
        }
    }

    if (fields.empty()) {
        error = "PCD header has no FIELDS";
        return false;
    }
    if (data_type != "ascii" && data_type != "binary") {
        error = "unsupported PCD DATA type: " + data_type;
        return false;
    }
    if (sizes.size() != fields.size() || types.size() != fields.size()) {
        error = "PCD SIZE/TYPE do not match FIELDS";
        return false;
    }
    for (std::size_t i = 0; i < fields.size(); ++i) {
        if (sizes[i] != 4 || types[i] != "F") {
            error = "only float32 PCD fields are supported";
            return false;
        }
        fields[i].size = sizes[i];
        fields[i].type = types[i];
    }

    point_count = has_points ? points : width * height;
    return true;
}

int findField(const std::vector<PcdField> &fields, const std::string &name) {
    for (std::size_t i = 0; i < fields.size(); ++i) {
        if (fields[i].name == name) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

}  // namespace

bool loadPcd(std::istream &input, double timestamp, const std::string &frame_id,
             PointCloudFrame &out, std::string &error) {
    if (!std::isfinite(timestamp)) {
        error = "timestamp must be finite";
        return false;
    }

    std::vector<PcdField> fields;
    std::size_t point_count = 0;
    std::string data_type;
    if (!parsePcdHeader(input, fields, point_count, data_type, error)) {
        return false;
    }

    const int x_index = findField(fields, "x");
    const int y_index = findField(fields, "y");
    const int z_index = findField(fields, "z");
    const int intensity_index = findField(fields, "intensity");
    if (x_index < 0 || y_index < 0 || z_index < 0) {
        error = "PCD requires x, y, z fields";
        return false;
    }

    PointCloudFrame frame;
    frame.header.frame_id = frame_id;
    frame.header.timestamp = timestamp;
    frame.points.reserve(point_count);

    if (data_type == "ascii") {
        std::string line;
        while (frame.points.size() < point_count && std::getline(input, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.empty() || line[0] == '#') {
                continue;
            }
            std::istringstream values(line);
            std::vector<float> row(fields.size(), 0.0F);
            bool ok = true;
            for (std::size_t i = 0; i < fields.size(); ++i) {
                if (!(values >> row[i])) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                error = "invalid PCD ascii row";
                return false;
            }
            PointXYZI point;
            point.x = row[static_cast<std::size_t>(x_index)];
            point.y = row[static_cast<std::size_t>(y_index)];
            point.z = row[static_cast<std::size_t>(z_index)];
            point.intensity =
                intensity_index >= 0 ? row[static_cast<std::size_t>(intensity_index)] : 0.0F;
            frame.points.push_back(point);
        }
    } else {
        const std::size_t point_step = fields.size() * sizeof(float);
        std::vector<char> raw(point_count * point_step);
        if (!input.read(raw.data(), static_cast<std::streamsize>(raw.size()))) {
            error = "truncated PCD binary payload";
            return false;
        }
        frame.points.resize(point_count);
        for (std::size_t i = 0; i < point_count; ++i) {
            const char *row = raw.data() + i * point_step;
            auto field_at = [row](int index) {
                float value = 0.0F;
                std::memcpy(&value, row + static_cast<std::size_t>(index) * sizeof(float),
                            sizeof(float));
                return value;
            };
            PointXYZI point;
            point.x = field_at(x_index);
            point.y = field_at(y_index);
            point.z = field_at(z_index);
            point.intensity = intensity_index >= 0 ? field_at(intensity_index) : 0.0F;
            frame.points[i] = point;
        }
    }

    if (frame.points.size() != point_count) {
        error = "PCD point count mismatch";
        return false;
    }

    out = std::move(frame);
    error.clear();
    return true;
}

}  // namespace ground_segmentation
