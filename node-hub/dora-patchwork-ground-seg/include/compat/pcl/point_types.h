// PCL 兼容层：核心用到的点类型与注册宏。
//
// 字段布局与 PCL 同名类型一致（PointXYZI 为 16 字节：x/y/z/intensity）。
#pragma once

#include <Eigen/Core>

#include <cstdint>

#include "pcl/point_cloud.h"

#ifndef EIGEN_ALIGN16
#define EIGEN_ALIGN16 EIGEN_ALIGN_TO_BOUNDARY(16)
#endif

// PCL 里该宏定义一个 16 字节对齐的 x/y/z/(padding) 联合体。
#define PCL_ADD_POINT4D  \
    union EIGEN_ALIGN16 { \
        float data[4];    \
        struct {          \
            float x;      \
            float y;      \
            float z;      \
        };                \
    };

// 本兼容层不生成 PCL 点类型元信息，注册宏为空。
#define POINT_CLOUD_REGISTER_POINT_STRUCT(...)

namespace pcl {

struct EIGEN_ALIGN16 PointXYZI {
    PCL_ADD_POINT4D;
    float intensity = 0.0F;

    PointXYZI() = default;
    PointXYZI(float px, float py, float pz, float pi) {
        x = px;
        y = py;
        z = pz;
        intensity = pi;
    }
};

struct EIGEN_ALIGN16 PointXYZINormal {
    PCL_ADD_POINT4D;
    float intensity = 0.0F;
    float normal_x = 0.0F;
    float normal_y = 0.0F;
    float normal_z = 0.0F;
    float curvature = 0.0F;
};

}  // namespace pcl
