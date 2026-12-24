#include "test_support.hpp"
#include "transport.hpp"

#include <memory>
#include <string>
#include <utility>

namespace {

using namespace dora_time_align;

void arrow_validation() {
    const auto input = [](Port port, std::shared_ptr<arrow::Array> data, bool present = true) {
        auto meta = new_metadata();
        write_header(*meta, Header{100, "sensor", "sensor", 0, Validity::ok, {}, {}});
        meta->set_bool("present", present);
        meta->set_int("width", 1);
        meta->set_int("height", 1);
        meta->set_string("encoding", "rgb8");
        return decode(port, ArrowInput{name(port), std::move(meta), std::move(data), {}}, {200, 0});
    };
    CHECK(input(Port::imu, bytes_array(std::string(47, 'a'))).rejection == Rejection::bad_payload);
    CHECK(input(Port::imu, bytes_array(std::string(49, 'a'))).rejection == Rejection::bad_payload);
    CHECK(input(Port::imu, bytes_array(std::string(48, 'a'))).rejection == Rejection::none);
    CHECK(input(Port::image, bytes_array(std::string(4, 'b'))).rejection == Rejection::bad_payload);
    auto sliced = input(Port::image, bytes_array(std::string(4096, 's'))->Slice(1, 3));
    CHECK(sliced.rejection == Rejection::none && sliced.sample.retained_bytes >= 4096);
    CHECK(input(Port::cloud, empty_payload(Port::cloud), false).rejection == Rejection::placeholder);
    CHECK(input(Port::cloud, empty_payload(Port::cloud)).rejection == Rejection::bad_payload);
    arrow::LargeBinaryBuilder points;
    arrow::UInt32Builder dims;
    CHECK(points.Append("").ok() && dims.Append(0).ok());
    const auto points_array = points.Finish().ValueOrDie();
    const auto dim_array = dims.Finish().ValueOrDie();
    auto fields = arrow::StructArray::Make({dim_array, points_array, dim_array},
                                           {"width", "points", "height"}).ValueOrDie();
    CHECK(input(Port::cloud, fields).rejection == Rejection::none);
    auto wrong_types = arrow::StructArray::Make({dim_array, points_array, dim_array},
                                                {"points", "width", "height"}).ValueOrDie();
    CHECK(input(Port::cloud, wrong_types).rejection == Rejection::bad_payload);
}

void canonical_point_cloud() {
    auto meta = new_metadata();
    write_header(*meta, Header{100, "sensor", "sensor", 10, Validity::ok, {}, {}});
    arrow::LargeBinaryBuilder points;
    arrow::UInt32Builder width;
    arrow::UInt32Builder height;
    const std::string logical(32, 'p');
    CHECK(points.Append("").ok() && points.Append(logical).ok());
    CHECK(width.Append(0).ok() && width.Append(1).ok());
    CHECK(height.Append(0).ok() && height.Append(2).ok());
    const auto points_array = std::static_pointer_cast<arrow::LargeBinaryArray>(points.Finish().ValueOrDie());
    auto cloud = arrow::StructArray::Make(
        {height.Finish().ValueOrDie(), points_array, width.Finish().ValueOrDie()},
        {arrow::field("height", arrow::uint32(), false), arrow::field("points", arrow::large_binary()),
         arrow::field("width", arrow::uint32(), false)}).ValueOrDie();
    auto input = decode(Port::cloud, ArrowInput{"cloud", std::move(meta), cloud->Slice(1, 1), {}}, {200, 0});
    CHECK(input.rejection == Rejection::none);
    Member member;
    member.input = std::move(input.sample);
    const auto& output = static_cast<const arrow::StructArray&>(member_array(member));
    const auto placeholder = empty_payload(Port::cloud);
    CHECK(placeholder->length() == 0 && output.length() == 1);
    CHECK(output.type()->Equals(placeholder->type(), /*check_metadata=*/true));
    const auto result = std::static_pointer_cast<arrow::LargeBinaryArray>(output.field(0));
    CHECK(result->GetView(0) == logical);
    CHECK(result->value_data()->data() == points_array->value_data()->data());
    CHECK(std::static_pointer_cast<arrow::UInt32Array>(output.field(1))->Value(0) == 1);
    CHECK(std::static_pointer_cast<arrow::UInt32Array>(output.field(2))->Value(0) == 2);
}

}  // namespace

int main() {
    arrow_validation();
    canonical_point_cloud();
}
