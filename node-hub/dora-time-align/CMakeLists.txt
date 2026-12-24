cmake_minimum_required(VERSION 3.16)
project(dora_time_align LANGUAGES CXX)

option(TIME_ALIGN_BUILD_NODE "构建 Dora 节点" ON)
option(TIME_ALIGN_BUILD_EXAMPLES "构建双路与三路示例的端点" OFF)
option(BUILD_TESTING "构建 CTest 短检查" OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

function(time_align_cxx17 target)
    set_target_properties(${target} PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
endfunction()

add_library(dora_time_align_core STATIC src/aligner.cpp)
target_include_directories(dora_time_align_core PUBLIC include)
target_compile_features(dora_time_align_core PUBLIC cxx_std_17)
time_align_cxx17(dora_time_align_core)

if(TIME_ALIGN_BUILD_NODE OR TIME_ALIGN_BUILD_EXAMPLES)
    set(DORA_CPP_ROOT "$ENV{DORA_CPP_ROOT}" CACHE PATH "Dora C++ SDK 解压目录")
    if(NOT DORA_CPP_ROOT)
        message(FATAL_ERROR "请设置 DORA_CPP_ROOT 缓存变量或环境变量")
    endif()
    find_package(dora-node-api-cxx 1.2.0 EXACT CONFIG REQUIRED
        PATHS "${DORA_CPP_ROOT}/lib/cmake/dora-node-api-cxx" NO_DEFAULT_PATH)
    find_package(Arrow CONFIG REQUIRED)
    if(Arrow_VERSION VERSION_GREATER_EQUAL 23)
        message(FATAL_ERROR "项目需要支持 C++17 的 Arrow C++（最高为 22.x）")
    endif()
    if(TARGET Arrow::arrow_shared)
        set(arrow_target Arrow::arrow_shared)
    else()
        set(arrow_target Arrow::arrow_static)
    endif()
    find_package(nlohmann_json 3.9 CONFIG REQUIRED)

    add_library(time_align_dora_bridge STATIC "${dora-node-api-cxx_CXX_BRIDGE_FILES}")
    target_link_libraries(time_align_dora_bridge PUBLIC
        dora-node-api-cxx::dora-node-api-cxx dora-node-api-cxx::extra)
    time_align_cxx17(time_align_dora_bridge)

    add_library(time_align_transport STATIC src/transport.cpp)
    target_include_directories(time_align_transport PUBLIC src)
    target_link_libraries(time_align_transport PUBLIC
        dora_time_align_core ${arrow_target} time_align_dora_bridge)
    time_align_cxx17(time_align_transport)
endif()

if(TIME_ALIGN_BUILD_NODE)
    add_executable(dora-time-align src/main.cpp)
    target_link_libraries(dora-time-align PRIVATE time_align_transport nlohmann_json::nlohmann_json)
    time_align_cxx17(dora-time-align)
endif()

if(TIME_ALIGN_BUILD_EXAMPLES)
    add_executable(dora-time-align-example tests/support/endpoints.cpp)
    target_link_libraries(dora-time-align-example PRIVATE
        time_align_transport nlohmann_json::nlohmann_json)
    time_align_cxx17(dora-time-align-example)
endif()

if(BUILD_TESTING)
    enable_testing()
    add_subdirectory(tests)
endif()
