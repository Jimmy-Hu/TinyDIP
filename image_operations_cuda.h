/* Developed by Jimmy Hu */

#ifndef TINYDIP_IMAGE_OPERATIONS_CUDA_H
#define TINYDIP_IMAGE_OPERATIONS_CUDA_H

#include "image.h"
#include "image_operations.h"
#include "linear_algebra.h"

namespace TinyDIP
{
    // --- Forward Declarations for BicubicInterpolatorDevice ---
    template<arithmetic ElementT, arithmetic FloatingType>
    struct BicubicInterpolatorDevice;

    /**
     * @brief GPU-accelerated perspective transformation using CUDA.
     *
     * This function is a wrapper that manages memory transfers to and from the GPU
     * and launches the CUDA kernel to perform the image warping.
     *
     * @tparam ElementT The pixel element type of the image. Must be an arithmetic type.
     * @tparam FloatingType The floating-point type for matrix calculations (e.g., double, float).
     * @param src The source image to be warped.
     * @param homography The 3x3 homography matrix.
     * @param out_width The desired width of the output image.
     * @param out_height The desired height of the output image.
     * @return The warped image.
     */
    template<
        arithmetic ElementT,
        std::floating_point FloatingType = double,
        typename InterpolatorType = BicubicInterpolatorDevice<ElementT, FloatingType>
    >
    requires (!std::is_void_v<InterpolatorType> && !std::is_reference_v<InterpolatorType> && !std::is_const_v<InterpolatorType>)
    Image<ElementT> warp_perspective_cuda(
        const Image<ElementT>& src,
        const linalg::Matrix<FloatingType>& homography,
        const std::size_t out_width,
        const std::size_t out_height
    );

    //  warp_perspective_cuda overload for multi-channel images
    template<
        typename ElementT,
        std::floating_point FloatingType = double
    >
    requires((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>))
    auto warp_perspective_cuda(
        const Image<ElementT>& src,
        const linalg::Matrix<FloatingType>& homography,
        const std::size_t out_width,
        const std::size_t out_height
    )
    {
        return apply_each(src, [&](auto&& planes) { return warp_perspective_cuda(planes, homography, out_width, out_height); });
    }

    /**
     * create_stitched_image_cuda template function implementation
     * @brief Phase 2 of stitching: Warps and blends images using a pre-computed homography (reusing create_stitched_image).
     */
    template<std::floating_point FloatingType = double>
    Image<RGB> create_stitched_image_cuda(const Image<RGB>& img1, const Image<RGB>& img2, const linalg::Matrix<FloatingType>& H_in)
    {
        return create_stitched_image<FloatingType>(
            img1,
            img2,
            H_in,
            [](const Image<RGB>& src,
               const linalg::Matrix<FloatingType>& H_final,
               const std::size_t out_width,
               const std::size_t out_height,
               auto&&)
            {
                return warp_perspective_cuda<RGB, FloatingType>(src, H_final, out_width, out_height);
            }
        );
    }

} // namespace TinyDIP

#endif // TINYDIP_IMAGE_OPERATIONS_CUDA_H