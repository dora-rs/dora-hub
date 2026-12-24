// PCL 兼容层：pcl/io/pcd_io.h。
//
// 只有 include/patchworkpp/utils.hpp 里的评估工具函数 pc2pcdfile() 调用
// pcl::io::savePCDFileASCII，而该函数在 dora 节点流程中不会被调用；
// 这里保留同名模板以便核心头文件原样编译，调用时返回失败码而不写文件。
// dora 侧的点云落盘由 src/ground_sink_node.cpp 自己完成。
#pragma once

#include <string>

#include "pcl/common/common.h"

namespace pcl {
namespace io {

template <typename PointT>
inline int savePCDFileASCII(const std::string&, const pcl::PointCloud<PointT>&) {
    return -1;
}

template <typename PointT>
inline int savePCDFileBinary(const std::string&, const pcl::PointCloud<PointT>&) {
    return -1;
}

}  // namespace io
}  // namespace pcl
