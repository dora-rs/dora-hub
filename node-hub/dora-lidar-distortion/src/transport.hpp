#pragma once
#include "dora_lidar_distortion/core.hpp"
#include <arrow/api.h>
#include <dora-node-api.h>
#include <nlohmann/json.hpp>

namespace distortion {
using Json = nlohmann::json;
using Array = std::shared_ptr<arrow::Array>;
using Meta = rust::Box<Metadata>;
struct Input {
    std::string port;
    Meta meta;
    Array data;
};
Config settings();
void wiring(const Json &);
Input receive(rust::Box<DoraEvent>);
void send(DoraNode &, std::string, const Array &, Meta);
void checked(DoraResult);
Meta header(const Key &);
Array encode(const Cloud &);
Cloud decode(const arrow::Array &, size_t limit);
Array bytes(const uint8_t *, size_t);
void accept(Queue &, const Input &, Ns arrival);
} // namespace distortion
