cmake_minimum_required(VERSION 3.16)
project(DoraObstacleBbox VERSION 1.0.0)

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

message(STATUS "")
message(STATUS "========== dora-obstacle-bbox Build Configuration ==========")
message(STATUS "Build type   : ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ standard : ${CMAKE_CXX_STANDARD}")
message(STATUS "dora SDK     : ${DORA_ROOT}")
message(STATUS "dora targets : ${BUILD_DORA_NODE}")
message(STATUS "===========================================================")
message(STATUS "")

# ── 核心库：纯 C++17，无第三方依赖（算法 + JSON 序列化 + 点簇编解码）──
add_library(obstacle_bbox_core STATIC
    src/cluster_frame.cpp
    src/obb.cpp
    src/obstacle_json.cpp
    src/pipeline.cpp
)
target_include_directories(obstacle_bbox_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

find_package(nlohmann_json 3.2 QUIET)

function(add_obstacle_bbox_dora_node target)
    add_executable(${target} ${ARGN})
    target_include_directories(${target} PRIVATE ${DORA_INCLUDE_DIR})
    target_link_libraries(${target} PRIVATE
        obstacle_bbox_core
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
            "obstacle_bbox_node needs nlohmann_json (apt install nlohmann-json3-dev)")
    endif()

    # 节点：clustered_pointcloud → ObstacleList / obstacle_bbox_info
    add_obstacle_bbox_dora_node(obstacle_bbox_node src/obstacle_bbox_node.cpp)
    target_link_libraries(obstacle_bbox_node PRIVATE nlohmann_json::nlohmann_json)

    # 点簇离线回放源与输出汇：文本/二进制点簇 → 包围盒 → 落盘与 dora 内校验。
    add_obstacle_bbox_dora_node(cluster_replay src/cluster_replay_node.cpp)
    add_obstacle_bbox_dora_node(obstacle_sink src/obstacle_sink_node.cpp)
    target_link_libraries(obstacle_sink PRIVATE nlohmann_json::nlohmann_json)
endif()
