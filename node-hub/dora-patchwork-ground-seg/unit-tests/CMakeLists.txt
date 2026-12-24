function(add_ground_segmentation_test name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE ground_segmentation_core)
    # 核心是 header-only 模板，越界访问只有在测试 TU 里实例化时才受标准库断言保护；
    # ground_segmentation_core 本身不带这个宏，节点的 Release 行为不受影响。
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_definitions(${name} PRIVATE _GLIBCXX_ASSERTIONS)
    endif()
    add_test(NAME ${name} COMMAND ${name})
endfunction()

add_ground_segmentation_test(test_far_ring_thresholds)
add_ground_segmentation_test(test_single_patch_calibration)
