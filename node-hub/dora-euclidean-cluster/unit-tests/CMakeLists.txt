function(add_euclidean_cluster_test name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE euclidean_cluster_core)
    add_test(NAME ${name} COMMAND ${name})
endfunction()

add_euclidean_cluster_test(test_pointcloud_codec)
add_euclidean_cluster_test(test_polar_grid_cluster)
add_euclidean_cluster_test(test_bounding_box)
add_euclidean_cluster_test(test_pipeline)
target_compile_definitions(test_pipeline PRIVATE
    TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
)
