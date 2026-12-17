/* Developed by Jimmy Hu */

#ifndef TINYDIP_DICTIONARY_TEST_COMMON_H
#define TINYDIP_DICTIONARY_TEST_COMMON_H

#include <cmath>
#include <concepts>
#include <cstddef>
#include <execution>
#if _HAS_CXX23
#include <format>
#endif
#include <filesystem>
#include <functional>
#include <iostream>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#include "../base_types.h"
#include "../basic_functions.h"
#include "../image.h"
#include "../image_io.h"
#include "../image_operations.h"
#include "test_assert.h"

template <typename PathPredicate>
inline std::string resolve_path_upwards(
    const std::string_view relative_path,
    PathPredicate&& predicate,
    const std::size_t max_levels = 4)
{
    std::string candidate(relative_path);
    std::string prefix;
    for (std::size_t level = 0; level <= max_levels; ++level)
    {
        const std::string probe = prefix + std::string(relative_path);
        if (predicate(probe))
        {
            return probe;
        }
        candidate = probe;
        prefix += "../";
    }
    return candidate;
}

inline std::string resolve_directory_upwards(
    const std::string_view relative_dir,
    const std::size_t max_levels = 4)
{
    return resolve_path_upwards(
        relative_dir,
        [](const std::string& p) { return std::filesystem::is_directory(p); },
        max_levels);
}

inline std::string resolve_file_upwards(
    const std::string_view relative_file,
    const std::size_t max_levels = 4)
{
    return resolve_path_upwards(
        relative_file,
        [](const std::string& p) { return std::filesystem::is_regular_file(p); },
        max_levels);
}

template <typename ElementT>
void append_split_blocks(
    const TinyDIP::Image<ElementT>& image,
    const std::size_t block_w,
    const std::size_t block_h,
    std::vector<TinyDIP::Image<ElementT>>& dest)
{
    auto blocks = TinyDIP::split(image, image.getWidth() / block_w, image.getHeight() / block_h);
    if (!blocks.empty())
    {
        dest.reserve(dest.size() + blocks.size() * blocks.front().size());
    }
    TinyDIP::recursive_for_each<2>(
        std::execution::seq,
        [&](const auto& element)
        {
            dest.emplace_back(element);
        },
        blocks);
}

template <class ElementT>
[[nodiscard]] inline TinyDIP::Image<ElementT> crop_to_multiple_of_block(
    const TinyDIP::Image<ElementT>& input_img,
    const std::size_t block_w,
    const std::size_t block_h)
{
    const std::size_t cropped_w = input_img.getWidth() - (input_img.getWidth() % block_w);
    const std::size_t cropped_h = input_img.getHeight() - (input_img.getHeight() % block_h);
    return TinyDIP::subimage(
        input_img,
        cropped_w,
        cropped_h,
        static_cast<double>(input_img.getWidth()) / 2.0,
        static_cast<double>(input_img.getHeight()) / 2.0);
}

template <class ExPo, class ElementT>
requires(std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
[[nodiscard]] constexpr auto dct2_split_divides_255(
    ExPo&& execution_policy,
    const TinyDIP::Image<ElementT>& input,
    const std::size_t block_w = 8,
    const std::size_t block_h = 8)
{
    const auto normalized_plane = [&]()
    {
        if constexpr (std::same_as<ElementT, double>)
        {
            return TinyDIP::divides(input, 255.0);
        }
        else
        {
            return TinyDIP::divides(TinyDIP::im2double(input), 255.0);
        }
    }();

    return TinyDIP::recursive_transform<2>(
        std::forward<ExPo>(execution_policy),
        [](const auto& element) { return TinyDIP::dct2(element); },
        TinyDIP::split(
            normalized_plane,
            normalized_plane.getWidth() / block_w,
            normalized_plane.getHeight() / block_h));
}

template <class ElementT>
[[nodiscard]] constexpr auto dct2_split_divides_255(
    const TinyDIP::Image<ElementT>& input,
    const std::size_t block_w = 8,
    const std::size_t block_h = 8)
{
    return dct2_split_divides_255(std::execution::seq, input, block_w, block_h);
}

template <class ExPo, class BlocksT>
requires(std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
[[nodiscard]] constexpr auto idct2_concat_multiplies_255(
    ExPo&& execution_policy,
    const BlocksT& dct_blocks)
{
    const auto spatial = TinyDIP::concat(
        TinyDIP::recursive_transform<2>(
            std::forward<ExPo>(execution_policy),
            [](const auto& element) { return TinyDIP::idct2(element); },
            dct_blocks));
    return TinyDIP::multiplies(spatial, 255.0);
}

template <class ExPo, class ElementT, class DistanceFunction, typename OStreamT = std::ostream>
requires(std::is_execution_policy_v<std::remove_cvref_t<ExPo>> &&
         std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
[[nodiscard]] inline TinyDIP::Image<ElementT> gaussian_dictionary_weighted_regression(
    const ExPo execution_policy,
    const TinyDIP::Image<ElementT>& input,
    const std::vector<TinyDIP::Image<ElementT>>& dictionary_x,
    const std::vector<TinyDIP::Image<ElementT>>& dictionary_y,
    const ElementT sigma,
    const ElementT threshold,
    DistanceFunction&& distance_function,
    const bool display_sum_of_weights = false,
    OStreamT& os = std::cout)
{
    if (dictionary_x.empty())
    {
        throw std::runtime_error("dictionary_x is empty!");
    }
    if (dictionary_y.empty())
    {
        throw std::runtime_error("dictionary_y is empty!");
    }

    auto output = TinyDIP::zeros<ElementT>(dictionary_y.front().getWidth(), dictionary_y.front().getHeight());
    const auto weights = TinyDIP::recursive_transform<1>(
        execution_policy,
        [&](const auto& element)
        {
            return TinyDIP::normalDistribution1D(std::invoke(distance_function, input, element), sigma);
        },
        dictionary_x);
    const auto sum_of_weights = TinyDIP::recursive_reduce(weights, ElementT{});
    if (display_sum_of_weights)
    {
        #if _HAS_CXX23
        os << "sum_of_weights: " << std::format("{}", sum_of_weights) << '\n';
        #else
        os << "sum_of_weights: " << sum_of_weights << '\n';
        #endif
    }
    if (sum_of_weights < threshold)
    {
        return output;
    }

    std::vector<TinyDIP::Image<ElementT>> outputs(dictionary_y.size());
    const auto dict_count = static_cast<std::ptrdiff_t>(dictionary_y.size());
    #pragma omp parallel for
    for (std::ptrdiff_t i = 0; i < dict_count; ++i)
    {
        const auto idx = static_cast<std::size_t>(i);
        outputs[idx] = dictionary_y[idx] * weights[idx];
    }
    output = TinyDIP::recursive_reduce(outputs, output);
    return TinyDIP::divides(output, sum_of_weights);
}

template <TinyDIP::arithmetic ElementT = double>
inline auto load_paired_gt_dictionary(
    const std::string_view dictionary_path = "Dictionary",
    const std::size_t dic_start_index = 80,
    const std::size_t dic_end_index = 99,
    const std::size_t block_w = 8,
    const std::size_t block_h = 8,
    const bool skip_missing_files = false)
{
    const std::string dictionary_dir = resolve_directory_upwards(dictionary_path, 4);
    std::vector<TinyDIP::Image<ElementT>> x, y;
    const std::string fullpath_gt = dictionary_dir + "/GT";

    for (std::size_t i = dic_start_index; i <= dic_end_index; ++i)
    {
        const std::string fullpath = dictionary_dir + "/" + std::to_string(i);
        std::cout << "Dictionary path: " << fullpath << '\n';
        if (skip_missing_files && !std::filesystem::is_regular_file(fullpath + ".dbmp"))
        {
            std::cerr << "File " + fullpath + ".dbmp not found!\n";
            continue;
        }
        const auto input_dbmp = TinyDIP::double_image::read(fullpath.c_str(), false);
        append_split_blocks(input_dbmp, block_w, block_h, x);

        const auto input_dbmp_gt = TinyDIP::double_image::read(fullpath_gt.c_str(), false);
        append_split_blocks(input_dbmp_gt, block_w, block_h, y);
    }
    return std::make_tuple(std::move(x), std::move(y));
}

#endif // TINYDIP_DICTIONARY_TEST_COMMON_H
