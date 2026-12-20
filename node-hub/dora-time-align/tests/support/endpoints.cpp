#include "transport.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace {

using namespace dora_time_align;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check_arrow(const arrow::Status& status) {
    if (!status.ok()) throw std::runtime_error(status.ToString());
}

template<class Integer, class Float>
void append_le(std::string& data, Float value) {
    static_assert(std::numeric_limits<Float>::is_iec559 && sizeof(Integer) == sizeof(Float));
    Integer bits{};
    std::memcpy(&bits, &value, sizeof(bits));
    for (std::size_t i = 0; i < sizeof(bits); ++i) {
        data.push_back(static_cast<char>((bits >> (8 * i)) & 255));
    }
}

std::string points() {
    std::string bytes;
    for (const float value : {1.0f, 2.0f, -3.0f, 4.0f}) append_le<std::uint32_t>(bytes, value);
    return bytes;
}

std::string imu() {
    std::string bytes;
    for (const double value : {0.1, 0.2, 0.3, 1.0, 2.0, 9.81}) append_le<std::uint64_t>(bytes, value);
    return bytes;
}

std::shared_ptr<arrow::Array> cloud(bool empty) {
    arrow::LargeBinaryBuilder points_builder;
    arrow::UInt32Builder width;
    arrow::UInt32Builder height;
    check_arrow(points_builder.Append(empty ? std::string{} : points()));
    check_arrow(width.Append(empty ? 0 : 1));
    check_arrow(height.Append(1));
    auto points_array = points_builder.Finish().ValueOrDie();
    auto width_array = width.Finish().ValueOrDie();
    auto height_array = height.Finish().ValueOrDie();
    auto type = std::static_pointer_cast<arrow::StructType>(cloud_type());
    // 有点的样本故意换序并收紧字段的可空性。
    auto result = empty
        ? arrow::StructArray::Make({points_array, width_array, height_array}, type->fields())
        : arrow::StructArray::Make({height_array, points_array, width_array},
            {arrow::field("height", arrow::uint32(), false), arrow::field("points", arrow::large_binary()),
             arrow::field("width", arrow::uint32(), false)});
    check_arrow(result.status());
    return std::move(result).ValueOrDie();
}

const std::string pixels{"\x11\x22\x33", 3};
constexpr std::int64_t image_prefix = 4096;

void send_sample(DoraNode& node, Port port, std::int64_t stamp, std::int64_t seq, bool empty = false) {
    auto metadata = new_metadata();
    Header header{stamp, name(port), port == Port::cloud ? "zeta" : "alpha", seq,
                  Validity::ok, {}, std::string("sensor")};
    write_header(*metadata, header);
    metadata->set_string("sample_id", std::string(name(port)) + "-" + std::to_string(seq));
    metadata->set_int("set_seq", 999);
    metadata->set_int("dt_ns", 999);
    std::shared_ptr<arrow::Array> data;
    switch (port) {
        case Port::cloud:
            data = cloud(empty);
            break;
        case Port::image:
            metadata->set_int("width", 1);
            metadata->set_int("height", 1);
            metadata->set_string("encoding", "bgr8");
            metadata->set_float("exposure", 1.25);
            data = bytes_array(std::string(image_prefix, 'x') + pixels + std::string(4096, 'y'))
                       ->Slice(image_prefix, pixels.size());
            check(data->offset() == image_prefix, "图像源切片偏移错误");
            break;
        case Port::imu:
            data = bytes_array(imu());
            break;
    }
    send_arrow(node.send_output, name(port), *data, std::move(metadata));
}

void source(DoraNode& node, bool three) {
    const auto ref = three ? Port::image : Port::cloud;
    const auto aux = three ? Port::cloud : Port::image;
    const auto ms = ns_per_ms;
    const auto t = clocks().unix_ns - 100 * ms;
    if (three) send_sample(node, ref, t - 60 * ms, 1);
    send_sample(node, aux, t + 8 * ms, 10);
    send_sample(node, ref, t, three ? 2 : 1, !three);
    send_sample(node, aux, t - 2 * ms, 11);
    if (three) send_sample(node, Port::imu, t + ms, 12);
    send_sample(node, ref, t + 60 * ms, three ? 3 : 2, !three);
}

std::string read_bytes(const arrow::Array& array) {
    check(array.type_id() == arrow::Type::UINT8, "期望 Arrow UInt8");
    const auto& value = static_cast<const arrow::UInt8Array&>(array);
    if (!value.length()) return {};
    return {reinterpret_cast<const char*>(value.raw_values()), static_cast<std::size_t>(value.length())};
}

bool has_key(const Metadata& metadata, std::string_view key) {
    for (const auto& item : metadata.list_keys()) {
        if (std::string_view(item.data(), item.size()) == key) return true;
    }
    return false;
}

void check_member(const ArrowInput& input, bool three, std::int64_t seq) {
    const auto& meta = *input.metadata;
    const auto& array = *input.array;
    const auto port = port_from_name(input.id).value();
    const auto ref = three ? Port::image : Port::cloud;
    const auto ref_stamp = meta.get_int("ref_stamp_ns");
    const bool paired = seq == (three ? 2 : 1);
    const bool present = paired || port == ref;
    check(meta.get_bool("present") == present, "present 不符合预期");
    check(meta.get_int("header_seq") == seq, "端口 Header 序号出错");
    check(meta.get_int("stamp_ns") == ref_stamp - (paired ? 2 * ns_per_ms : 0), "组时间出错");
    check(std::string(meta.get_str("source")) == (paired ? "alpha+zeta" : three ? "alpha" : "zeta"),
          "组来源排序或去重出错");
    const auto validity = std::string(meta.get_str("validity"));
    check(paired ? validity == "ok" : validity == "unpaired" ||
          (three && seq == 1 && validity == "missing"), "组状态出错");
    check(has_key(meta, "reason") != paired, "组原因出错");
    if (!present) {
        check(std::string(meta.get_str("frame_id")) == "none" && !has_key(meta, "input_stamp_ns"),
              "缺席事件 Header 出错");
        check(array.length() == 0, "占位数组长度出错");
        check(port == Port::cloud ? array.type()->Equals(cloud_type(), /*check_metadata=*/true) : array.type_id() == arrow::Type::UINT8,
              "占位数组类型出错");
        return;
    }

    const auto input_seq = port == ref ? seq : port == Port::imu ? 12 : 11;
    const auto dt = (port == ref ? 0 : port == Port::imu ? 1 : -2) * ns_per_ms;
    check(meta.get_int("input_header_seq") == input_seq, "原序号或最近邻选择错误");
    check(meta.get_int("input_stamp_ns") == ref_stamp + dt && meta.get_int("dt_ns") == dt,
          "原时间或偏差出错");
    check(std::string(meta.get_str("frame_id")) == name(port) &&
          std::string(meta.get_str("child_frame")) == "sensor", "坐标系出错");
    check(std::string(meta.get_str("sample_id")) == input.id + "-" + std::to_string(input_seq), "样本 ID 出错");
    if (port == Port::cloud) {
        check(array.type()->Equals(cloud_type(), /*check_metadata=*/true) && array.length() == 1, "真实点云类型或行数出错");
        const auto& cloud_array = static_cast<const arrow::StructArray&>(array);
        auto raw = std::static_pointer_cast<arrow::LargeBinaryArray>(cloud_array.field(0));
        const auto width = std::static_pointer_cast<arrow::UInt32Array>(cloud_array.field(1));
        const auto height = std::static_pointer_cast<arrow::UInt32Array>(cloud_array.field(2));
        check(raw->GetView(0) == (three ? points() : std::string{}) &&
              width->Value(0) == (three ? 1 : 0) && height->Value(0) == 1, "点云载荷出错");
    } else if (port == Port::image) {
        check(read_bytes(array) == pixels && meta.get_int("width") == 1 && meta.get_int("height") == 1 &&
              std::string(meta.get_str("encoding")) == "bgr8" && meta.get_float("exposure") == 1.25,
              "像素或相机元数据出错");
    } else {
        check(read_bytes(array) == imu(), "IMU 字节出错");
    }
}

void merge_offsets(Deviations& result, const nlohmann::json& serialized) {
    const auto bins = serialized.at("bins").get<decltype(result.bins)>();
    const auto count = serialized.at("count").get<std::uint64_t>();
    check(count == std::accumulate(bins.begin(), bins.end(), std::uint64_t{0}), "诊断直方图桶计数之和错误");
    if (count == 0) {
        check(serialized.at("min").is_null() && serialized.at("max").is_null(), "诊断空区间沿用了偏差极值");
        return;
    }
    const auto min = serialized.at("min").get<std::int64_t>();
    const auto max = serialized.at("max").get<std::int64_t>();
    result.min_ns = result.count ? std::min(result.min_ns, min) : min;
    result.max_ns = result.count ? std::max(result.max_ns, max) : max;
    result.count += count;
    for (std::size_t i = 0; i < bins.size(); ++i) result.bins[i] += bins[i];
}

void check_offsets(const Deviations& actual, const Deviations& expected) {
    check(actual.count == expected.count && actual.min_ns == expected.min_ns &&
          actual.max_ns == expected.max_ns && actual.bins == expected.bins, "实际诊断偏差不符");
}

void sink(DoraNode& node, bool three) {
    const std::int64_t groups = three ? 3 : 2;
    const std::set<std::int64_t> source_images = three ? std::set<std::int64_t>{1, 2, 3}
                                                      : std::set<std::int64_t>{10, 11};
    std::set<std::pair<std::int64_t, std::string>> outputs;
    std::array<std::optional<std::int64_t>, 3> ref_stamps;
    std::array<std::optional<std::string>, 3> group_states;
    std::map<std::string, std::int64_t> diagnostic_states;
    std::array<Deviations, ports.size()> diagnostic_offsets{};
    std::int64_t references = 0;
    std::int64_t decided = 0;
    std::int64_t complete = 0;
    const nlohmann::json expected_config{
        {"reference", three ? "image" : "cloud"}, {"window_ns", 20'000'000},
        {"max_age_ns", 1'000'000'000}, {"max_wait_ns", 40'000'000},
        {"diag_every_ns", 1'000'000'000}, {"unique", true}, {"queue", 16}, {"queue_bytes", 67'108'864}
    };
    std::set<std::int64_t> raw_images;
    std::int64_t imported_offset = 0;
    std::uint64_t raw_charge = 0;
    std::uint64_t node_charge = 0;
    int final_diagnostics = 0;
    bool finished = false;
    nlohmann::json last_diagnostic;
    for (;;) {
        auto event = next_event_timeout(node.events, 3000);
        const auto type = event_type(event);
        if (type == DoraEventType::AllInputsClosed) break;
        if (type == DoraEventType::InputClosed || type == DoraEventType::Unknown) continue;
        if (type == DoraEventType::Stop && finished) break;
        if (type != DoraEventType::Input) {
            throw std::runtime_error("示例未正常接收，Dora 事件类型值 " +
                                     std::to_string(static_cast<int>(type)));
        }
        auto input = receive_arrow(std::move(event));
        if (!input.error.empty()) throw std::runtime_error(input.error);
        if (input.id == "diag") {
            last_diagnostic = nlohmann::json::parse(read_bytes(*input.array));
            check(last_diagnostic.at("config") == expected_config, "实际诊断配置或时间单位错误");
            const auto& streams = last_diagnostic.at("streams");
            check(streams.size() == (three ? 3U : 2U), "诊断输入路数错误");
            for (const auto port : ports) {
                if (port == Port::imu && !three) continue;
                merge_offsets(diagnostic_offsets[index(port)], streams.at(name(port)).at("dt_ns"));
            }
            std::int64_t interval_groups = 0;
            for (const auto& state : last_diagnostic.at("groups_by_state").items()) {
                const auto count = state.value().get<std::int64_t>();
                interval_groups += count;
                if (count) diagnostic_states[state.key()] += count;
            }
            check(last_diagnostic.at("decided") == interval_groups, "诊断组状态统计与组数不符");
            references += last_diagnostic.at("valid_references").get<std::int64_t>();
            decided += interval_groups;
            complete += last_diagnostic.at("delivery").at("complete").get<std::int64_t>();
            const auto& totals = last_diagnostic.at("totals");
            check(totals.at("valid_references") == references && totals.at("decided") == decided &&
                  totals.at("delivery").at("complete") == complete, "实际诊断累计计数不连续");
            node_charge = std::max(node_charge, streams.at("image").at("peak_retained_bytes").get<std::uint64_t>());
            if (last_diagnostic.at("run_state") != "running") ++final_diagnostics;
            if (last_diagnostic.at("run_state") == "finished") {
                finished = references == groups && decided == groups && complete == groups;
            }
        } else if (input.id == "raw_image") {
            check(read_bytes(*input.array) == pixels, "SDK 导入切片的内容错误");
            check(raw_images.insert(input.metadata->get_int("header_seq")).second, "原始图像重复");
            imported_offset = std::max(imported_offset, input.array->offset());
            auto root = input.array->data()->buffers.at(1);
            while (root->parent()) root = root->parent();
            const auto decoded = decode(Port::image, std::move(input), clocks());
            check(decoded.rejection == Rejection::none, "SDK 导入切片未通过解码");
            check(decoded.sample.retained_bytes >= static_cast<std::uint64_t>(root->capacity()),
                  "SDK 可见的图像根缓冲未计费");
            raw_charge = std::max(raw_charge, decoded.sample.retained_bytes);
        } else {
            const auto seq = input.metadata->get_int("set_seq");
            check(seq >= 1 && seq <= groups && outputs.emplace(seq, input.id).second, "组号出错或重复");
            const auto stamp = input.metadata->get_int("ref_stamp_ns");
            auto& expected = ref_stamps[seq - 1];
            check(!expected || *expected == stamp, "同组参考时间不一致");
            expected = stamp;
            const auto validity = std::string(input.metadata->get_str("validity"));
            auto& state = group_states[seq - 1];
            check(!state || *state == validity, "同组状态不一致");
            state = validity;
            check_member(input, three, seq);
        }
    }
    const auto expected = static_cast<std::size_t>(groups) * (three ? 3 : 2);
    if (outputs.size() != expected || !finished) {
        throw std::runtime_error("示例收到 " + std::to_string(outputs.size()) + "/" +
                                 std::to_string(expected) + " 条数据，最后一条诊断 " +
                                 last_diagnostic.dump());
    }
    check(final_diagnostics == 1, "尾段诊断次数错误");
    std::map<std::string, std::int64_t> expected_states;
    for (std::int64_t i = 0; i < groups; ++i) {
        const auto& state = group_states[i].value();
        ++expected_states[state == "ok" ? "paired" : state];
    }
    check(diagnostic_states == expected_states, "实际诊断组状态计数与输出组不符");
    const Deviations reference{static_cast<std::uint64_t>(groups), 0, 0, {0, 0, static_cast<std::uint64_t>(groups), 0, 0}};
    const Deviations earlier{1, -2 * ns_per_ms, -2 * ns_per_ms, {1, 0, 0, 0, 0}};
    check_offsets(diagnostic_offsets[index(Port::cloud)], three ? earlier : reference);
    check_offsets(diagnostic_offsets[index(Port::image)], three ? reference : earlier);
    if (three) check_offsets(diagnostic_offsets[index(Port::imu)], {1, ns_per_ms, ns_per_ms, {0, 0, 0, 1, 0}});
    check(raw_images == source_images && raw_charge == node_charge && node_charge > 0,
          "真实 SDK 图像输入 ID 或节点留存字节计费不一致");
    std::cout << (three ? "三路" : "双路") << "示例通过，收到 " << groups
              << " 组及单条尾段诊断。图像源偏移 " << image_prefix << "，SDK 导入偏移 "
              << imported_offset << "，样本最高计费 " << node_charge << " 字节。诊断配置、组计数和偏差统计一致。\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 3, "用法 dora-time-align-example source|check two|three");
        const std::string_view mode = argv[1];
        const std::string_view streams = argv[2];
        check(streams == "two" || streams == "three", "未知的流数量模式");
        auto node = init_dora_node();
        if (mode == "source") source(node, streams == "three");
        else if (mode == "check") sink(node, streams == "three");
        else throw std::invalid_argument("未知的端点模式");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "dora-time-align-example: " << error.what() << '\n';
        return 1;
    }
}
