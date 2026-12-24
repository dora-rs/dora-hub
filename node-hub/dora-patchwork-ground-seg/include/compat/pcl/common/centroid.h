// PCL 兼容层：pcl::computeMeanAndCovarianceMatrix。
//
// 实现与 PCL 1.10 `pcl/common/impl/centroid.hpp` 的公式逐行一致：
//   accu[0..8] 累加 xx/xy/xz/yy/yz/zz/x/y/z（Scalar 精度，默认 float），
//   除以点数后 centroid.head<3>() = 均值、centroid[3] = 1，
//   covariance = E[uv] - E[u]E[v]，并按对称矩阵写满 3x3。
// Patchwork++ 的 estimate_plane() 依赖这份数值（PCA 法向量 + d 值），
// 因此这里不做任何“优化”或精度提升，保持与上游相同的浮点路径。
#pragma once

#include <cmath>
#include <cstddef>

#include <Eigen/Core>

#include "pcl/point_cloud.h"

namespace pcl {

template <typename PointT, typename Scalar>
inline unsigned int computeMeanAndCovarianceMatrix(const pcl::PointCloud<PointT>& cloud,
                                                   Eigen::Matrix<Scalar, 3, 3>& covariance_matrix,
                                                   Eigen::Matrix<Scalar, 4, 1>& centroid) {
    Eigen::Matrix<Scalar, 1, 9, Eigen::RowMajor> accu =
        Eigen::Matrix<Scalar, 1, 9, Eigen::RowMajor>::Zero();

    std::size_t point_count = 0;
    for (const PointT& point : cloud.points) {
        if (!cloud.is_dense) {
            if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) {
                continue;
            }
        }
        ++point_count;
        accu[0] += static_cast<Scalar>(point.x) * static_cast<Scalar>(point.x);
        accu[1] += static_cast<Scalar>(point.x) * static_cast<Scalar>(point.y);
        accu[2] += static_cast<Scalar>(point.x) * static_cast<Scalar>(point.z);
        accu[3] += static_cast<Scalar>(point.y) * static_cast<Scalar>(point.y);
        accu[4] += static_cast<Scalar>(point.y) * static_cast<Scalar>(point.z);
        accu[5] += static_cast<Scalar>(point.z) * static_cast<Scalar>(point.z);
        accu[6] += static_cast<Scalar>(point.x);
        accu[7] += static_cast<Scalar>(point.y);
        accu[8] += static_cast<Scalar>(point.z);
    }

    if (point_count != 0) {
        accu /= static_cast<Scalar>(point_count);
        centroid.template head<3>() = accu.template tail<3>();
        centroid[3] = static_cast<Scalar>(1);
        covariance_matrix.coeffRef(0) = accu[0] - accu[6] * accu[6];
        covariance_matrix.coeffRef(1) = accu[1] - accu[6] * accu[7];
        covariance_matrix.coeffRef(2) = accu[2] - accu[6] * accu[8];
        covariance_matrix.coeffRef(4) = accu[3] - accu[7] * accu[7];
        covariance_matrix.coeffRef(5) = accu[4] - accu[7] * accu[8];
        covariance_matrix.coeffRef(8) = accu[5] - accu[8] * accu[8];
        covariance_matrix.coeffRef(3) = covariance_matrix.coeff(1);
        covariance_matrix.coeffRef(6) = covariance_matrix.coeff(2);
        covariance_matrix.coeffRef(7) = covariance_matrix.coeff(5);
    }
    return static_cast<unsigned int>(point_count);
}

}  // namespace pcl
