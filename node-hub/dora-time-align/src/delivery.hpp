#pragma once

#include "dora_time_align/aligner.hpp"

#include <exception>
#include <string>

namespace dora_time_align {

struct Delivery {
    std::uint64_t complete{};
    std::uint64_t partial_failure{};
    std::uint64_t total_failure{};
    std::uint64_t cancelled{};
};

template<class Send, class Report>
bool deliver(const std::vector<Group>& groups, Delivery& stats, Send send, Report report) {
    for (std::size_t i = 0; i < groups.size(); ++i) {
        const auto& group = groups[i];
        std::vector<std::string> succeeded;
        std::vector<std::string> failed;
        for (const auto port : ports) {
            const auto& member = group.members[index(port)];
            if (!member) continue;
            try {
                send(group, port, *member);
                succeeded.emplace_back(name(port));
            } catch (const std::exception& error) {
                failed.emplace_back(std::string(name(port)) + "=" + error.what());
            }
        }
        if (failed.empty()) {
            ++stats.complete;
            continue;
        }
        if (succeeded.empty()) ++stats.total_failure;
        else ++stats.partial_failure;
        stats.cancelled += groups.size() - i - 1;
        report(group.set_seq, succeeded, failed);
        return false;
    }
    return true;
}

}  // namespace dora_time_align
