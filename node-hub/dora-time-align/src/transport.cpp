#include "transport.hpp"

#include <arrow/buffer.h>
#include <arrow/c/bridge.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace dora_time_align {
namespace {

struct Handles {
    ArrowArray array{};
    ArrowSchema schema{};

    Handles() = default;
    Handles(const Handles&) = delete;
    Handles& operator=(const Handles&) = delete;
    ~Handles() {
        if (array.release) array.release(&array);
        if (schema.release) schema.release(&schema);
    }

    std::uint8_t* array_ptr() { return reinterpret_cast<std::uint8_t*>(&array); }
    std::uint8_t* schema_ptr() { return reinterpret_cast<std::uint8_t*>(&schema); }
};

struct Payload {
    std::shared_ptr<arrow::Array> array;
    rust::Box<Metadata> metadata;
};

void checked(const arrow::Status& status) {
    if (!status.ok()) throw std::runtime_error(status.ToString());
}

template<class T>
T checked(arrow::Result<T> result) {
    checked(result.status());
    return std::move(result).ValueOrDie();
}

bool has_key(const rust::Vec<rust::String>& keys, std::string_view name) {
    return std::any_of(keys.begin(), keys.end(), [name](const rust::String& key) {
        return std::string_view(key.data(), key.size()) == name;
    });
}

void require_type(const Metadata& meta, const char* key, MetadataValueType type) {
    if (meta.type(key) != type) throw std::invalid_argument(std::string(key) + " 类型错误");
}

std::int64_t integer(const Metadata& meta, const char* key) {
    require_type(meta, key, MetadataValueType::Integer);
    return meta.get_int(key);
}

std::string string_value(const Metadata& meta, const char* key) {
    require_type(meta, key, MetadataValueType::String);
    return std::string(meta.get_str(key));
}

Header read_header(const Metadata& meta, const rust::Vec<rust::String>& keys) {
    Header header;
    header.stamp_ns = integer(meta, "stamp_ns");
    header.frame_id = string_value(meta, "frame_id");
    header.source = string_value(meta, "source");
    header.seq = integer(meta, "header_seq");
    const auto validity = validity_from_name(string_value(meta, "validity"));
    if (header.stamp_ns <= 0) throw std::invalid_argument("stamp_ns 必须为正");
    if (header.frame_id.empty()) throw std::invalid_argument("frame_id 不能为空");
    if (header.source.empty()) throw std::invalid_argument("source 不能为空");
    if (header.seq < 0) throw std::invalid_argument("header_seq 必须非负");
    if (!validity) throw std::invalid_argument("validity 非法");
    header.validity = *validity;
    if (header.validity != Validity::ok) {
        header.reason = string_value(meta, "reason");
        if (header.reason.empty()) throw std::invalid_argument("降级 Header 的 reason 不能为空");
    }
    if (has_key(keys, "child_frame")) header.child_frame = string_value(meta, "child_frame");
    return header;
}

void check_size(std::uint64_t width, std::uint64_t height, std::uint64_t stride,
                std::int64_t length, const char* description) {
    const auto limit = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    if ((height && width > limit / stride / height) ||
        (height ? width * height * stride : 0) != static_cast<std::uint64_t>(length)) {
        throw std::invalid_argument(description);
    }
}

std::shared_ptr<arrow::Array> normalize_payload(
    Port port, const std::shared_ptr<arrow::Array>& value, const Metadata& meta) {
    if (!value) throw std::invalid_argument("缺少 Arrow 数组");
    const auto& array = *value;
    checked(array.Validate());
    if (port == Port::cloud) {
        if (array.type_id() != arrow::Type::STRUCT || array.length() != 1 || array.null_count()) {
            throw std::invalid_argument("cloud 需要单行非空 Struct");
        }
        const auto& cloud = static_cast<const arrow::StructArray&>(array);
        if (cloud.num_fields() != 3) throw std::invalid_argument("cloud 需要三个字段");
        const auto field = [&](const char* name, arrow::Type::type expected) {
            const auto value = cloud.GetFieldByName(name);
            if (!value || value->type_id() != expected || value->null_count()) {
                throw std::invalid_argument(std::string("cloud 字段的名称、类型或有效性错误 ") + name);
            }
            return value;
        };
        const auto points = std::static_pointer_cast<arrow::LargeBinaryArray>(field("points", arrow::Type::LARGE_BINARY));
        const auto width = std::static_pointer_cast<arrow::UInt32Array>(field("width", arrow::Type::UINT32));
        const auto height = std::static_pointer_cast<arrow::UInt32Array>(field("height", arrow::Type::UINT32));
        check_size(width->Value(0), height->Value(0), 16, points->value_length(0), "cloud 点数与字节数不一致或溢出");
        const auto type = std::static_pointer_cast<arrow::StructType>(cloud_type());
        if (array.type()->Equals(type, /*check_metadata=*/true)) return value;
        return checked(arrow::StructArray::Make({points, width, height}, type->fields()));
    }
    if (array.type_id() != arrow::Type::UINT8 || array.null_count()) {
        throw std::invalid_argument("需要无空值的 Arrow UInt8 数组");
    }
    if (port == Port::imu) {
        if (array.length() != 48) throw std::invalid_argument("imu v1 需要 48 字节");
        return value;
    }
    const auto width = integer(meta, "width");
    const auto height = integer(meta, "height");
    const auto encoding = string_value(meta, "encoding");
    if (width <= 0 || height <= 0 || (encoding != "rgb8" && encoding != "bgr8")) {
        throw std::invalid_argument("image 要求正 width、height 和 rgb8 或 bgr8 encoding");
    }
    check_size(width, height, 3, array.length(), "image 尺寸与字节数不一致或溢出");
    return value;
}

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b) {
    const auto limit = std::numeric_limits<std::uint64_t>::max();
    return b > limit - a ? limit : a + b;
}

std::uint64_t buffer_bytes(const arrow::ArrayData& data, std::set<const arrow::Buffer*>& seen) {
    std::uint64_t size = 0;
    for (auto buffer : data.buffers) {
        if (!buffer) continue;
        while (buffer->parent()) buffer = buffer->parent();
        if (seen.insert(buffer.get()).second) size = checked_add(size, buffer->capacity());
    }
    for (const auto& child : data.child_data) size = checked_add(size, buffer_bytes(*child, seen));
    return size;
}

const Payload& payload(const Member& member) {
    return *static_cast<const Payload*>(member.input.value().payload.get());
}

void copy_parameter(const Metadata& from, Metadata& to, const rust::String& key) {
    switch (from.type(key)) {
        case MetadataValueType::Bool: to.set_bool(key, from.get_bool(key)); break;
        case MetadataValueType::Integer: to.set_int(key, from.get_int(key)); break;
        case MetadataValueType::Float: to.set_float(key, from.get_float(key)); break;
        case MetadataValueType::String: to.set_string(key, from.get_str(key)); break;
        case MetadataValueType::ListInt: to.set_list_int(key, from.get_list_int(key)); break;
        case MetadataValueType::ListFloat: to.set_list_float(key, from.get_list_float(key)); break;
        case MetadataValueType::ListString: to.set_list_string(key, from.get_list_string(key)); break;
        case MetadataValueType::Timestamp: to.set_timestamp(key, from.get_timestamp(key)); break;
    }
}

}  // namespace

Clocks clocks() {
    using namespace std::chrono;
    return {duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count(),
            duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count()};
}

ArrowInput receive_arrow(rust::Box<DoraEvent> event) {
    Handles handles;
    auto input = event_as_arrow_input_with_info(std::move(event), handles.array_ptr(), handles.schema_ptr());
    ArrowInput message{std::string(input.id), std::move(input.metadata), {}, std::string(input.error)};
    if (!message.error.empty()) return message;
    auto imported = arrow::ImportArray(&handles.array, &handles.schema);
    if (imported.ok()) message.array = std::move(imported).ValueOrDie();
    else message.error = imported.status().ToString();
    return message;
}

void send_arrow(rust::Box<OutputSender>& sender, const char* port,
                const arrow::Array& array, rust::Box<Metadata> metadata) {
    Handles handles;
    checked(arrow::ExportArray(array, &handles.array, &handles.schema));
    auto result = send_arrow_output(sender, port, handles.array_ptr(), handles.schema_ptr(), std::move(metadata));
    // SDK 在失败路径也会取走句柄，并将原结构清零。
    if (!result.error.empty()) throw std::runtime_error(std::string(result.error));
}

Input decode(Port port, ArrowInput message, Clocks now) {
    Input input{port, {}, Rejection::bad_payload, std::move(message.error)};
    if (!input.detail.empty()) return input;

    auto& metadata = *message.metadata;
    const auto keys = metadata.list_keys();
    input.rejection = Rejection::bad_header;
    std::shared_ptr<arrow::Array> normalized;
    try {
        if (has_key(keys, "present")) {
            require_type(metadata, "present", MetadataValueType::Bool);
            if (!metadata.get_bool("present")) {
                input.rejection = Rejection::placeholder;
                return input;
            }
        }
        input.sample.header = read_header(metadata, keys);
        if (input.sample.header.stamp_ns > now.unix_ns) {
            input.rejection = Rejection::future_stamp;
            return input;
        }
        input.rejection = Rejection::bad_payload;
        normalized = normalize_payload(port, message.array, metadata);
    } catch (const std::exception& error) {
        input.detail = error.what();
        return input;
    }

    std::set<const arrow::Buffer*> seen;
    const auto& header = input.sample.header;
    auto bytes = buffer_bytes(*message.array->data(), seen);
    if (normalized != message.array) bytes = checked_add(bytes, buffer_bytes(*normalized->data(), seen));
    // Arrow 缓冲按保留容量计，元数据按其表示及 Header 副本估计。
    bytes = checked_add(bytes, metadata.to_json().size());
    for (const auto* str : {&header.frame_id, &header.source, &header.reason}) {
        bytes = checked_add(bytes, str->capacity());
    }
    if (header.child_frame) bytes = checked_add(bytes, header.child_frame->capacity());
    input.sample.retained_bytes = bytes;
    input.sample.payload = std::make_shared<Payload>(Payload{std::move(normalized), std::move(message.metadata)});
    input.rejection = Rejection::none;
    return input;
}

std::shared_ptr<arrow::DataType> cloud_type() {
    static const auto type = arrow::struct_({
        arrow::field("points", arrow::large_binary()),
        arrow::field("width", arrow::uint32()),
        arrow::field("height", arrow::uint32())
    });
    return type;
}

std::shared_ptr<arrow::Array> empty_payload(Port port) {
    if (port == Port::cloud) return checked(arrow::MakeArrayOfNull(cloud_type(), 0));
    return bytes_array({});
}

std::shared_ptr<arrow::Array> bytes_array(const std::string& bytes) {
    auto buffer = arrow::Buffer::FromString(bytes);
    return std::make_shared<arrow::UInt8Array>(buffer->size(), buffer);
}

const arrow::Array& member_array(const Member& member) {
    return *payload(member).array;
}

void write_header(Metadata& meta, const Header& header) {
    meta.set_int("stamp_ns", header.stamp_ns);
    meta.set_string("frame_id", header.frame_id);
    meta.set_string("source", header.source);
    meta.set_int("header_seq", header.seq);
    meta.set_string("validity", name(header.validity));
    if (header.validity != Validity::ok) meta.set_string("reason", header.reason);
    if (header.child_frame) meta.set_string("child_frame", *header.child_frame);
}

rust::Box<Metadata> member_metadata(const Group& group, const Member& member) {
    static const std::set<std::string> reserved{
        "stamp_ns", "frame_id", "source", "header_seq", "validity", "reason", "child_frame",
        "set_seq", "ref_stamp_ns", "present", "input_stamp_ns", "input_source", "input_header_seq",
        "input_validity", "input_reason", "dt_ns"
    };
    auto meta = new_metadata();
    if (member.input) {
        const auto& original = *payload(member).metadata;
        const auto keys = original.list_keys();
        for (const auto& key : keys) {
            if (!reserved.count(std::string(key))) copy_parameter(original, *meta, key);
        }
        const auto& header = member.input->header;
        meta->set_int("input_stamp_ns", header.stamp_ns);
        meta->set_string("input_source", header.source);
        meta->set_int("input_header_seq", header.seq);
        meta->set_string("input_validity", name(header.validity));
        if (has_key(keys, "reason") && original.type("reason") == MetadataValueType::String) {
            meta->set_string("input_reason", original.get_str("reason"));
        }
        meta->set_int("dt_ns", member.dt_ns);
    }
    write_header(*meta, member.header);
    meta->set_bool("present", member.input.has_value());
    meta->set_int("set_seq", group.set_seq);
    meta->set_int("ref_stamp_ns", group.ref_stamp_ns);
    return meta;
}

}  // namespace dora_time_align
