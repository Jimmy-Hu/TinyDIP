/* Developed by Jimmy Hu */

#include <chrono>
#include <concepts>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include "stitching_cli_common.h"

template <std::floating_point FloatingType = double, class Scorer>
constexpr FloatingType calculate_total_cost(
    const std::vector<TinyDIP::Point<2>>& keypoints1,
    const std::vector<TinyDIP::Point<2>>& keypoints2,
    const std::vector<std::pair<std::size_t, std::size_t>>& matches,
    const TinyDIP::linalg::Matrix<FloatingType>& H,
    const FloatingType inlier_threshold,
    const Scorer& scorer)
{
    const FloatingType threshold_sq = inlier_threshold * inlier_threshold;
    FloatingType total_cost = 0;

    for (const auto& match : matches)
    {
        FloatingType dist_sq = threshold_sq;
        (void)TinyDIP::internal::try_compute_reprojection_error_sq(
            H, keypoints1[match.first], keypoints2[match.second], dist_sq);
        total_cost += scorer(dist_sq, threshold_sq);
    }
    return total_cost;
}

int main(int argc, char* argv[])
{
    TinyDIP::Timer timer1;
    std::cout << "--- Testing RANSAC vs. MSAC Homography Estimation ---\n";

    std::string file_path1;
    std::string file_path2;
    if (argc == 1)
    {
        file_path1 = "../InputImages/s1.bmp";
        file_path2 = "../InputImages/s2.bmp";
    }
    else if (argc == 3)
    {
        file_path1 = argv[1];
        file_path2 = argv[2];
    }
    else
    {
        std::cerr << "Usage: " << argv[0] << " <img1.bmp> <img2.bmp>\n";
        std::cerr << "Example: " << argv[0] << " s1.bmp s2.bmp\n";
        return EXIT_FAILURE;
    }

    TinyDIP::SiftParams<> sift_params;
    sift_params.octaves_count = 5;
    sift_params.number_of_scale_levels = 6;
    constexpr double ratio_threshold = 0.75;

    const auto matched_opt = load_and_match_sift_pair(file_path1, file_path2, sift_params, ratio_threshold);
    if (!matched_opt)
    {
        return EXIT_FAILURE;
    }
    const auto& [img1, img2, keypoints1, keypoints2, matches] = *matched_opt;

    constexpr double inlier_threshold = 2.0;
    std::mt19937 rng(static_cast<std::mt19937::result_type>(
        std::chrono::steady_clock::now().time_since_epoch().count()));

    const auto estimate_and_refine = [&](const char* const label, const TinyDIP::RobustEstimatorMethod method)
    {
        std::cout << "\n--- Calculating Homography with " << label << " ---\n";
        const auto H = TinyDIP::find_homography_robust(
            keypoints1, keypoints2, matches, rng, method, 2000, inlier_threshold);
        return TinyDIP::refine_homography(keypoints1, keypoints2, matches, H, inlier_threshold);
    };

    const auto ransac_refined_H = estimate_and_refine("RANSAC", TinyDIP::RobustEstimatorMethod::RANSAC);
    const auto msac_refined_H = estimate_and_refine("MSAC", TinyDIP::RobustEstimatorMethod::MSAC);

    std::cout << "\n--- Homography Matrix Comparison ---\n";
    std::cout << "Refined RANSAC Homography:\n" << ransac_refined_H << '\n';
    std::cout << "\nRefined MSAC Homography:\n" << msac_refined_H << '\n';

    std::cout << "\nCreating stitched image using RANSAC result...\n";
    const auto stitched_ransac = TinyDIP::create_stitched_image(img1, img2, ransac_refined_H);

    std::cout << "Creating stitched image using MSAC result...\n";
    const auto stitched_msac = TinyDIP::create_stitched_image(img1, img2, msac_refined_H);

    save_bmp_if_nonempty("homography_test_RANSAC", stitched_ransac, "RANSAC result");
    save_bmp_if_nonempty("homography_test_MSAC", stitched_msac, "MSAC result");

    std::cout << "\n--- Test Complete ---\n";
    std::cout << "Please inspect the console output and the two output images.\n";
    return EXIT_SUCCESS;
}
