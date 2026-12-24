#pragma once

#include "dora_time_align/aligner.hpp"

#include <arrow/api.h>
#include <dora-node-api.h>

namespace dora_time_align {

struct ArrowInput {
    std::string id;
    rust::Box<Metadata> metadata;
    std::shared_ptr<arrow::Array> array;
    std::string error;
};

Clocks clocks();
ArrowInput receive_arrow(rust::Box<DoraEvent> event);
void send_arrow(rust::Box<OutputSender>& sender, const char* port,
                const arrow::Array& array, rust::Box<Metadata> metadata);
Input decode(Port port, ArrowInput message, Clocks now);
std::shared_ptr<arrow::DataType> cloud_type();
std::shared_ptr<arrow::Array> empty_payload(Port port);
std::shared_ptr<arrow::Array> bytes_array(const std::string& bytes);
const arrow::Array& member_array(const Member& member);
rust::Box<Metadata> member_metadata(const Group& group, const Member& member);
void write_header(Metadata& meta, const Header& header);

}  // namespace dora_time_align
