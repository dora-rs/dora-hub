function(add_point_cloud_filter_test name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE point_cloud_filter_core)
    add_test(NAME ${name} COMMAND ${name})
endfunction()

add_point_cloud_filter_test(test_pointcloud_codec)
add_point_cloud_filter_test(test_filters)
add_point_cloud_filter_test(test_pipeline)
