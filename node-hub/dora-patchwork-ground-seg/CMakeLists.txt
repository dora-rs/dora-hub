cmake_minimum_required(VERSION 3.16)
project(DoraPatchworkGroundSeg VERSION 1.0.0)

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
# 开发自检：只构建核心库与回归测试，不需要 dora SDK（cmake-nodes CI 跑的就是这一部分）。
option(BUILD_DEV_TESTS "Build developer unit tests (core library only, no dora SDK)" OFF)

message(STATUS "")
message(STATUS "========== dora-patchwork-ground-seg Build Configuration ==========")
message(STATUS "Build type   : ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ standard : ${CMAKE_CXX_STANDARD}")
message(STATUS "dora SDK     : ${DORA_ROOT}")
message(STATUS "dora targets : ${BUILD_DORA_NODE}")
message(STATUS "===================================================================")
message(STATUS "")

# ── 核心库：Patchwork++ 封装 + 点云编解码（不依赖 dora）──
#
# include/patchworkpp 是上游 C++ 核心（含一处上游缺陷修复，见 README“与上游的差异”），
# include/compat 是 PCL / boost::format 的最小兼容层（不引入真实 PCL 与 Boost），
# include/ground_segmentation 是本节点自己的 dora 侧代码。

find_package(nlohmann_json 3.2 QUIET)

# Eigen 是 header-only：优先用发行版的 Eigen3 配置，其次在常见 include 前缀下找 Eigen/Dense。
find_package(Eigen3 3.3 QUIET NO_MODULE)
if(Eigen3_FOUND AND EIGEN3_INCLUDE_DIR)
    set(GROUND_SEGMENTATION_EIGEN_INCLUDE ${EIGEN3_INCLUDE_DIR})
else()
    set(GROUND_SEGMENTATION_EIGEN_HINTS ${EIGEN3_INCLUDE_DIR} $ENV{EIGEN3_INCLUDE_DIR})
    foreach(prefix ${CMAKE_PREFIX_PATH})
        list(APPEND GROUND_SEGMENTATION_EIGEN_HINTS ${prefix}/include)
    endforeach()
    find_path(GROUND_SEGMENTATION_EIGEN_INCLUDE
        NAMES Eigen/Dense
        HINTS ${GROUND_SEGMENTATION_EIGEN_HINTS}
        PATHS /usr/include /usr/local/include
        PATH_SUFFIXES eigen3
    )
endif()

add_library(ground_segmentation_core STATIC
    src/ground_segmenter.cpp
    src/pointcloud_codec.cpp
)
# 上游核心用 M_PI 计算扇区/环形尺寸，在严格 C++（-std=c++17）下 math.h 默认不暴露它；
# 这里按平台打开宏，核心代码保持原样。宏必须对外可见：核心头文件会被使用方 TU 实例化。
if(MSVC OR MINGW)
    target_compile_definitions(ground_segmentation_core PUBLIC _USE_MATH_DEFINES)
else()
    target_compile_definitions(ground_segmentation_core PUBLIC _GNU_SOURCE)
endif()
target_include_directories(ground_segmentation_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
# compat 层模拟第三方库头文件，按 SYSTEM 引入以免上游宏产生大量告警。
target_include_directories(ground_segmentation_core SYSTEM PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include/compat
)
if(GROUND_SEGMENTATION_EIGEN_INCLUDE)
    target_include_directories(ground_segmentation_core SYSTEM PUBLIC
        ${GROUND_SEGMENTATION_EIGEN_INCLUDE}
    )
else()
    message(FATAL_ERROR
        "Eigen3 not found. Patchwork++ needs Eigen (header only).\n"
        "Install it (e.g. apt install libeigen3-dev, or MSYS2 "
        "mingw-w64-ucrt-x86_64-eigen3) or pass -DEIGEN3_INCLUDE_DIR=<dir>.")
endif()

function(add_ground_segmentation_dora_node target)
    add_executable(${target} ${ARGN})
    target_include_directories(${target} PRIVATE ${DORA_INCLUDE_DIR})
    target_link_libraries(${target} PRIVATE
        ground_segmentation_core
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
            "ground_segmentation_node needs nlohmann_json (apt install nlohmann-json3-dev)")
    endif()

    # 节点：pointcloud → ground_pointcloud / nonground_pointcloud / ground_segmentation_info
    add_ground_segmentation_dora_node(ground_segmentation_node
        src/ground_segmentation_node.cpp)
    target_link_libraries(ground_segmentation_node PRIVATE nlohmann_json::nlohmann_json)

    # 雷达离线回放源与输出汇：PCD/XYZI 文件 → 地面分割 → 结果落盘与 dora 内校验。
    add_ground_segmentation_dora_node(pointcloud_replay src/pointcloud_replay_node.cpp)
    add_ground_segmentation_dora_node(ground_sink src/ground_sink_node.cpp)
    target_link_libraries(ground_sink PRIVATE nlohmann_json::nlohmann_json)
endif()

if(BUILD_DEV_TESTS)
    enable_testing()
    add_subdirectory(unit-tests)
endif()
