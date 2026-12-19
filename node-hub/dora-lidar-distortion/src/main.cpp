#include "events.hpp"
#include <iostream>
#include <utility>

using namespace distortion;
int main() try {
    auto node = init_dora_node();
    wiring(Json::parse(std::string(node_config_json(node.send_output))));
    run_node(sdk_stream(node), settings(), [&](std::string port, const Array &data, Meta m) {
        send(node, std::move(port), data, std::move(m));
    });
    return 0;
} catch (const std::exception &e) {
    std::cerr << "dora-lidar-distortion: " << e.what() << std::endl;
    return 1;
}
