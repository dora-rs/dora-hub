cmake_minimum_required(VERSION 3.16)
project(DoraEuclideanCluster VERSION 1.0.0)

# ── 全局编译设置 ──────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type: Debug/Release/RelWithDebInfo" FORCE)
endif()

if(MSVC)
    add_compile_options(/W4)
else()
    add_compile_options(-Wall -Wextra)
endif()

# ── dora SDK（节点运行时唯一依赖；核心库本身不依赖它）──
set(DORA_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/third_party/dora CACHE PATH
    "dora C node API (lib/libdora_node_api_c.a + include/node_api.h); override with -DDORA_ROOT=<dir>")
set(DORA_INCLUDE_DIR ${DORA_ROOT}/include)
set(DORA_NODE_API_LIB ${DORA_ROOT}/lib/libdora_node_api_c.a)
# 官方 Windows 资产里的静态库叫 dora_node_api_c.lib，名字不同但同样可链接。
if(NOT EXISTS ${DORA_NODE_API_LIB} AND EXISTS ${DORA_ROOT}/lib/dora_node_api_c.lib)
    set(DORA_NODE_API_LIB ${DORA_ROOT}/lib/dora_node_api_c.lib)
endif()

find_package(Threads REQUIRED)

option(BUILD_DORA_NODE "Build dora node targets (requires the dora C API)" ON)
option(BUILD_DEV_TESTS "Build developer-only unit tests (not an acceptance path)" OFF)

if(BUILD_DEV_TESTS)
    enable_testing()
endif()

message(STATUS "")
message(STATUS "========== dora-euclidean-cluster Build Configuration ==========")
message(STATUS "Build type   : ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ standard : ${CMAKE_CXX_STANDARD}")
message(STATUS "dora SDK     : ${DORA_ROOT}")
message(STATUS "dora targets : ${BUILD_DORA_NODE}")
message(STATUS "dev tests    : ${BUILD_DEV_TESTS} (not acceptance)")
message(STATUS "===============================================================")
message(STATUS "")

# ── 核心库：纯 C++17，无第三方依赖，算法与原始 euclidean_cluster 一致 ──
add_library(euclidean_cluster_core STATIC
    src/bounding_box.cpp
    src/objects_json.cpp
    src/pipeline.cpp
    src/pointcloud_codec.cpp
    src/polar_grid_cluster.cpp
)
target_include_directories(euclidean_cluster_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

find_package(nlohmann_json 3.2 QUIET)

function(add_euclidean_cluster_dora_node target)
    add_executable(${target} ${ARGN})
    target_include_directories(${target} PRIVATE ${DORA_INCLUDE_DIR})
    target_link_libraries(${target} PRIVATE
        euclidean_cluster_core
        ${DORA_NODE_API_LIB}
        Threads::Threads
        ${CMAKE_DL_LIBS}
    )
endfunction()

# dora 是唯一的运行与验收环境；缺少 dora C API 时构建直接失败。
if(BUILD_DORA_NODE)
    if(NOT EXISTS ${DORA_NODE_API_LIB} OR NOT EXISTS ${DORA_INCLUDE_DIR}/node_api.h)
        message(FATAL_ERROR
            "dora C API not found under ${DORA_ROOT}.\n"
            "Expected ${DORA_ROOT}/include/node_api.h and "
            "${DORA_ROOT}/lib/libdora_node_api_c.a (or dora_node_api_c.lib), "
            "or pass -DDORA_ROOT=<dir>.\n"
            "See README 'Build' for how to obtain the SDK.")
    endif()
    if(NOT nlohmann_json_FOUND)
        message(FATAL_ERROR
            "euclidean_cluster_node needs nlohmann_json (apt install nlohmann-json3-dev)")
    endif()

    # 节点：pointcloud → LidarRawObject / clustered_pointcloud
    add_euclidean_cluster_dora_node(euclidean_cluster_node src/euclidean_cluster_node.cpp)
    target_link_libraries(euclidean_cluster_node PRIVATE nlohmann_json::nlohmann_json)

    # 雷达离线回放源与输出汇：PCD/XYZI 文件 → 聚类 → 结果落盘与 dora 内校验。
    add_euclidean_cluster_dora_node(pointcloud_replay src/pointcloud_replay_node.cpp)
    add_euclidean_cluster_dora_node(object_sink src/object_sink_node.cpp)
    target_link_libraries(object_sink PRIVATE nlohmann_json::nlohmann_json)
endif()

# 仅开发自检，不作为验收路径（dora-hub CI 也不跑）。
if(BUILD_DEV_TESTS)
    add_subdirectory(unit-tests)
endif()
