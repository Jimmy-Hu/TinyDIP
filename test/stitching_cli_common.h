/* Developed by Jimmy Hu */

#ifndef TINYDIP_STITCHING_CLI_COMMON_H
#define TINYDIP_STITCHING_CLI_COMMON_H

#include <algorithm>
#include <concepts>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "../base_types.h"
#include "../basic_functions.h"
#include "../image.h"
#include "../image_io.h"
#include "../image_operations.h"
#include "../timer.h"

struct MatchedSiftImagePair
{
    TinyDIP::Image<TinyDIP::RGB> img1;
    TinyDIP::Image<TinyDIP::RGB> img2;
    std::vector<TinyDIP::Point<2>> keypoints1;
    std::vector<TinyDIP::Point<2>> keypoints2;
    std::vector<std::pair<std::size_t, std::size_t>> matches;
};

[[nodiscard]] inline std::optional<MatchedSiftImagePair> load_and_match_sift_pair(
    const std::string& file_path1,
    const std::string& file_path2,
    const TinyDIP::SiftParams<>& sift_params = {},
    const double ratio_threshold = 0.7)
{
    auto img1 = TinyDIP::bmp_read(file_path1.c_str(), true);
    auto img2 = TinyDIP::bmp_read(file_path2.c_str(), true);
    if (img1.getWidth() == 0 || img1.getHeight() == 0)
    {
        std::cerr << "Error: Failed to read image from " << file_path1 << '\n';
        return std::nullopt;
    }
    if (img2.getWidth() == 0 || img2.getHeight() == 0)
    {
        std::cerr << "Error: Failed to read image from " << file_path2 << '\n';
        return std::nullopt;
    }
    std::cout << "Image 1 loaded: " << img1.getWidth() << " x " << img1.getHeight() << '\n';
    std::cout << "Image 2 loaded: " << img2.getWidth() << " x " << img2.getHeight() << "\n\n";
    std::cout << "Using SIFT Parameters:\n" << sift_params << '\n';
    std::cout << "Using Lowe's Ratio Threshold: " << ratio_threshold << "\n\n";

    const auto extract_keypoints_and_descriptors = [&](const TinyDIP::Image<TinyDIP::RGB>& img)
    {
        const auto v_plane = TinyDIP::getVplane(TinyDIP::rgb2hsv(img));
        auto keypoints = TinyDIP::SIFT_impl::get_potential_keypoint(
            v_plane,
            sift_params.octaves_count,
            sift_params.number_of_scale_levels,
            sift_params.initial_sigma,
            sift_params.k,
            sift_params.contrast_check_threshold,
            sift_params.edge_response_threshold);
        std::vector<TinyDIP::SiftDescriptor> descriptors;
        descriptors.reserve(keypoints.size());
        for (const auto& kp : keypoints)
        {
            descriptors.emplace_back(TinyDIP::SIFT_impl::get_keypoint_descriptor(v_plane, kp));
        }
        return std::pair{ std::move(keypoints), std::move(descriptors) };
    };

    auto [keypoints1, descriptors1] = extract_keypoints_and_descriptors(img1);
    auto [keypoints2, descriptors2] = extract_keypoints_and_descriptors(img2);
    std::cout << "Detected " << keypoints1.size() << " keypoints in Image 1 and "
              << keypoints2.size() << " in Image 2.\n";

    if (keypoints1.empty() || keypoints2.empty())
    {
        std::cerr << "Error: No keypoints found in one of the images.\n";
        return std::nullopt;
    }

    auto matches = TinyDIP::find_robust_matches(descriptors1, descriptors2, ratio_threshold);
    if (matches.size() < 4)
    {
        std::cerr << "Error: Not enough robust matches found.\n";
        return std::nullopt;
    }

    return MatchedSiftImagePair{
        std::move(img1),
        std::move(img2),
        std::move(keypoints1),
        std::move(keypoints2),
        std::move(matches)
    };
}

template <std::floating_point FloatingType = double>
[[nodiscard]] constexpr std::vector<std::pair<std::size_t, std::size_t>> filter_homography_inlier_matches(
    const std::vector<TinyDIP::Point<2>>& keypoints1,
    const std::vector<TinyDIP::Point<2>>& keypoints2,
    const std::vector<std::pair<std::size_t, std::size_t>>& matches,
    const TinyDIP::linalg::Matrix<FloatingType>& H,
    const FloatingType inlier_threshold)
{
    std::vector<std::pair<std::size_t, std::size_t>> inliers;
    const FloatingType inlier_threshold_sq = inlier_threshold * inlier_threshold;
    for (const auto& match : matches)
    {
        FloatingType dist_sq{};
        if (TinyDIP::internal::try_compute_reprojection_error_sq(
                H, keypoints1[match.first], keypoints2[match.second], dist_sq) &&
            dist_sq < inlier_threshold_sq)
        {
            inliers.emplace_back(match);
        }
    }
    return inliers;
}

inline void save_bmp_if_nonempty(
    const std::string_view output_base,
    const TinyDIP::Image<TinyDIP::RGB>& image,
    const std::string_view label)
{
    if (image.getWidth() > 0 && image.getHeight() > 0)
    {
        const std::string base_str(output_base);
        TinyDIP::bmp_write(base_str.c_str(), image);
        std::cout << "Saved " << label << " to '" << base_str << ".bmp'\n";
    }
}

template <class StitchFn>
int run_two_image_stitching_cli(const int argc, char* argv[], StitchFn&& stitch_fn)
{
    TinyDIP::Timer timer1;
    std::cout << "argc parameter: " << std::to_string(argc) << '\n';

    std::vector<std::string> args(argv + 1, argv + argc);
    bool preview_mode = false;

    const auto it = std::find(std::ranges::cbegin(args), std::ranges::cend(args), "--preview");
    if (it != std::ranges::cend(args))
    {
        preview_mode = true;
        args.erase(it);
    }

    if (args.size() < 3 || args.size() > 4)
    {
        std::cerr << "Usage: " << argv[0] << " <img1.bmp> <img2.bmp> <output_base> [ratio_threshold] [--preview]\n";
        std::cerr << "Example (Full): " << argv[0] << " s1.bmp s2.bmp result 0.7\n";
        std::cerr << "Example (Preview): " << argv[0] << " s1.bmp s2.bmp result 0.7 --preview\n";
        std::cerr << "  - ratio_threshold (optional): A value between 0.0 and 1.0. Lower is stricter. Default is 0.7.\n";
        std::cerr << "  - --preview (optional): Runs the pipeline on downscaled images for a fast preview.\n";
        return EXIT_FAILURE;
    }

    const std::string file_path1 = args[0];
    const std::string file_path2 = args[1];
    const std::string output_filename_base = args[2];
    double ratio_threshold = 0.7;

    if (args.size() == 4)
    {
        try
        {
            ratio_threshold = std::stod(args[3]);
            if (ratio_threshold <= 0.0 || ratio_threshold >= 1.0)
            {
                std::cerr << "Error: ratio_threshold must be between 0.0 and 1.0.\n";
                return EXIT_FAILURE;
            }
        }
        catch (const std::invalid_argument&)
        {
            std::cerr << "Error: Invalid number provided for ratio_threshold.\n";
            return EXIT_FAILURE;
        }
        catch (const std::out_of_range&)
        {
            std::cerr << "Error: ratio_threshold value is out of range.\n";
            return EXIT_FAILURE;
        }
    }

    std::cout << "--- Loading Full-Resolution Images ---\n";
    auto bmp1 = TinyDIP::bmp_read(file_path1.c_str(), true);
    auto bmp2 = TinyDIP::bmp_read(file_path2.c_str(), true);

    if ((bmp1.getWidth() == 0) || (bmp1.getHeight() == 0))
    {
        std::cerr << "Error: Failed to read image from " << file_path1 << '\n';
        return EXIT_FAILURE;
    }
    if ((bmp2.getWidth() == 0) || (bmp2.getHeight() == 0))
    {
        std::cerr << "Error: Failed to read image from " << file_path2 << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "Image 1 loaded: " << bmp1.getWidth() << " x " << bmp1.getHeight() << '\n';
    std::cout << "Image 2 loaded: " << bmp2.getWidth() << " x " << bmp2.getHeight() << "\n\n";

    const TinyDIP::SiftParams sift_params = {};
    auto H = TinyDIP::find_stitch_homography(bmp1, bmp2, sift_params, ratio_threshold);
    if (H.empty())
    {
        std::cerr << "Stitching pipeline failed during homography calculation.\n";
        return EXIT_FAILURE;
    }

    TinyDIP::Image<TinyDIP::RGB> stitched_result;
    std::string final_output_name = output_filename_base;

    if (preview_mode)
    {
        std::cout << "\n--- Creating Preview Image ---\n";
        final_output_name += "_preview";

        constexpr std::size_t preview_width = 400;
        const auto new_height1 = static_cast<std::size_t>(static_cast<double>(bmp1.getHeight()) * preview_width / bmp1.getWidth());
        const auto new_height2 = static_cast<std::size_t>(static_cast<double>(bmp2.getHeight()) * preview_width / bmp2.getWidth());

        std::cout << "Resizing images for preview to " << preview_width << "px width...\n";
        auto bmp1_small = TinyDIP::copyResizeBicubic(bmp1, preview_width, new_height1);
        auto bmp2_small = TinyDIP::copyResizeBicubic(bmp2, preview_width, new_height2);

        std::cout << "Scaling homography for preview...\n";
        auto H_small = TinyDIP::scale_homography(
            H,
            bmp1.getWidth(), bmp1.getHeight(), bmp1_small.getWidth(), bmp1_small.getHeight(),
            bmp2.getWidth(), bmp2.getHeight(), bmp2_small.getWidth(), bmp2_small.getHeight());

        stitched_result = stitch_fn(bmp1_small, bmp2_small, H_small);
    }
    else
    {
        std::cout << "\n--- Creating Full-Resolution Image ---\n";
        stitched_result = stitch_fn(bmp1, bmp2, H);
    }

    if (stitched_result.getWidth() == 0 || stitched_result.getHeight() == 0)
    {
        std::cerr << "Error: Stitching resulted in an empty image.\n";
        return EXIT_FAILURE;
    }

    if (TinyDIP::bmp_write(final_output_name.c_str(), stitched_result) == 0)
    {
        std::cout << "Successfully saved stitched image to " << final_output_name << ".bmp\n";
    }
    else
    {
        std::cerr << "Error: Failed to save stitched image.\n";
        return EXIT_FAILURE;
    }

    std::cout << "\n--- Pipeline Complete ---\n";
    return EXIT_SUCCESS;
}

#endif // TINYDIP_STITCHING_CLI_COMMON_H
