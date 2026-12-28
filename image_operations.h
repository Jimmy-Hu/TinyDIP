/* Developed by Jimmy Hu */

#ifndef TINYDIP_IMAGE_OPERATIONS_H
#define TINYDIP_IMAGE_OPERATIONS_H

#include <concepts>
#include <execution>
#include <fstream>
#include <future>
#include <numbers>
#include <string>
#include <thread>
#include "base_types.h"
#include "basic_functions.h"
#include "image.h"
#include "histogram.h"
#include "linear_algebra.h"
#ifdef USE_OPENCV
#include <opencv2/opencv.hpp>
#endif

namespace TinyDIP
{
    // image_random_access_range concept definition
    // Concept combining random access range, is_Image validation, and underlying type constraints
    template <typename RangeT>
    concept image_random_access_range =
        std::ranges::random_access_range<RangeT> &&
        is_Image<std::ranges::range_value_t<RangeT>>::value &&
        complex_or_floating_point<extract_image_element_t<std::ranges::range_value_t<RangeT>>>;

    template <std::destructible ElementT>
    using image_data_const_iterator_t =
        std::ranges::iterator_t<decltype(std::declval<const Image<ElementT>&>().getImageData())>;

    //  all_of template function implementation
    template<
        std::destructible ElementT,
        std::indirect_unary_predicate<image_data_const_iterator_t<ElementT>> UnaryPredicate
    >
    constexpr auto all_of(const Image<ElementT>& input, UnaryPredicate p)
    {
        return std::ranges::all_of(
            std::ranges::cbegin(input.getImageData()),
            std::ranges::cend(input.getImageData()),
            std::move(p)
        );
    }

    
    //  all_of template function implementation (with ExecutionPolicy)
    template<
        class ExecutionPolicy,
        std::destructible ElementT,
        std::indirect_unary_predicate<image_data_const_iterator_t<ElementT>> UnaryPredicate
    >
    requires (
        std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
        std::copy_constructible<UnaryPredicate>
    )
    auto all_of(ExecutionPolicy&& execution_policy, const Image<ElementT>& input, UnaryPredicate p)
    {
        return std::all_of(
            std::forward<ExecutionPolicy>(execution_policy),
            std::ranges::cbegin(input.getImageData()),
            std::ranges::cend(input.getImageData()),
            std::move(p)
        );
    }

    namespace predicate_detail
    {
        struct StrictlyPositivePredicate
        {
            template<typename ValueT>
            requires (
                std::same_as<std::remove_cvref_t<ValueT>, bool> ||
                ((!std::is_pointer_v<std::remove_cvref_t<ValueT>>) &&
                 std::default_initializable<std::remove_cvref_t<ValueT>> &&
                 std::predicate<std::greater<>, const std::remove_cvref_t<ValueT>&, const std::remove_cvref_t<ValueT>&>)
            )
            [[nodiscard]] constexpr bool operator()(const ValueT& value) const noexcept
            {
                using CleanT = std::remove_cvref_t<ValueT>;
                if constexpr (std::same_as<CleanT, bool>)
                {
                    return value;
                }
                else
                {
                    return value > CleanT{};
                }
            }

            template<typename PixelT>
            requires (
                (!std::same_as<std::remove_cvref_t<PixelT>, bool>) &&
                (!(std::default_initializable<std::remove_cvref_t<PixelT>> &&
                   std::predicate<std::greater<>, const std::remove_cvref_t<PixelT>&, const std::remove_cvref_t<PixelT>&>)) &&
                requires(const PixelT& px)
                {
                    requires std::ranges::input_range<decltype((px.channels))>;
                } &&
                (std::same_as<std::remove_cvref_t<std::ranges::range_value_t<decltype((std::declval<const PixelT&>().channels))>>, bool> ||
                 ((!std::is_pointer_v<std::remove_cvref_t<std::ranges::range_value_t<decltype((std::declval<const PixelT&>().channels))>>>) &&
                  std::default_initializable<std::remove_cvref_t<std::ranges::range_value_t<decltype((std::declval<const PixelT&>().channels))>>> &&
                  std::predicate<
                      std::greater<>,
                      const std::remove_cvref_t<std::ranges::range_value_t<decltype((std::declval<const PixelT&>().channels))>>&,
                      const std::remove_cvref_t<std::ranges::range_value_t<decltype((std::declval<const PixelT&>().channels))>>&>))
            )
            [[nodiscard]] constexpr bool operator()(const PixelT& pixel) const noexcept
            {
                return std::ranges::all_of(
                    std::ranges::cbegin(pixel.channels),
                    std::ranges::cend(pixel.channels),
                    *this
                );
            }
        };

        struct NonNegativePredicate
        {
            template<typename ValueT>
            requires (
                std::same_as<std::remove_cvref_t<ValueT>, bool> ||
                ((!std::is_pointer_v<std::remove_cvref_t<ValueT>>) &&
                 std::default_initializable<std::remove_cvref_t<ValueT>> &&
                 std::predicate<std::greater_equal<>, const std::remove_cvref_t<ValueT>&, const std::remove_cvref_t<ValueT>&>)
            )
            [[nodiscard]] constexpr bool operator()(const ValueT& value) const noexcept
            {
                using CleanT = std::remove_cvref_t<ValueT>;
                if constexpr (std::same_as<CleanT, bool> || std::unsigned_integral<CleanT>)
                {
                    (void)value;
                    return true;
                }
                else
                {
                    return value >= CleanT{};
                }
            }

            template<typename PixelT>
            requires (
                (!std::same_as<std::remove_cvref_t<PixelT>, bool>) &&
                (!(std::default_initializable<std::remove_cvref_t<PixelT>> &&
                   std::predicate<std::greater_equal<>, const std::remove_cvref_t<PixelT>&, const std::remove_cvref_t<PixelT>&>)) &&
                requires(const PixelT& px)
                {
                    requires std::ranges::input_range<decltype((px.channels))>;
                } &&
                (std::same_as<std::remove_cvref_t<std::ranges::range_value_t<decltype((std::declval<const PixelT&>().channels))>>, bool> ||
                 ((!std::is_pointer_v<std::remove_cvref_t<std::ranges::range_value_t<decltype((std::declval<const PixelT&>().channels))>>>) &&
                  std::default_initializable<std::remove_cvref_t<std::ranges::range_value_t<decltype((std::declval<const PixelT&>().channels))>>> &&
                  std::predicate<
                      std::greater_equal<>,
                      const std::remove_cvref_t<std::ranges::range_value_t<decltype((std::declval<const PixelT&>().channels))>>&,
                      const std::remove_cvref_t<std::ranges::range_value_t<decltype((std::declval<const PixelT&>().channels))>>&>))
            )
            [[nodiscard]] constexpr bool operator()(const PixelT& pixel) const noexcept
            {
                using ChanT = std::remove_cvref_t<std::ranges::range_value_t<decltype((pixel.channels))>>;
                if constexpr (std::same_as<ChanT, bool> || std::unsigned_integral<ChanT>)
                {
                    (void)pixel;
                    return true;
                }
                else
                {
                    return std::ranges::all_of(
                        std::ranges::cbegin(pixel.channels),
                        std::ranges::cend(pixel.channels),
                        *this
                    );
                }
            }
        };

        template <typename T>
        inline constexpr bool is_always_non_negative_element_v =
            std::same_as<std::remove_cvref_t<T>, bool> ||
            std::unsigned_integral<std::remove_cvref_t<T>> ||
            (requires(const T& px) { requires std::ranges::input_range<decltype((px.channels))>; } &&
             []<typename ElemT>() consteval
             {
                 if constexpr (requires(const ElemT& px) { requires std::ranges::input_range<decltype((px.channels))>; })
                 {
                     using ChanT = std::remove_cvref_t<std::ranges::range_value_t<decltype((std::declval<const ElemT&>().channels))>>;
                     return std::same_as<ChanT, bool> || std::unsigned_integral<ChanT>;
                 }
                 return false;
             }.template operator()<std::remove_cvref_t<T>>());
    }   // namespace predicate_detail

    //  all_positive template function implementation
    template<std::destructible ElementT>
    requires std::indirect_unary_predicate<
        predicate_detail::StrictlyPositivePredicate,
        image_data_const_iterator_t<ElementT>
    >
    constexpr auto all_positive(const Image<ElementT>& input)
    {
        return all_of(input, predicate_detail::StrictlyPositivePredicate{});
    }

    //  all_positive template function implementation (with ExecutionPolicy)
    template<class ExecutionPolicy, std::destructible ElementT>
    requires (
        std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
        std::indirect_unary_predicate<
            predicate_detail::StrictlyPositivePredicate,
            image_data_const_iterator_t<ElementT>
        >
    )
    auto all_positive(ExecutionPolicy&& execution_policy, const Image<ElementT>& input)
    {
        return all_of(
            std::forward<ExecutionPolicy>(execution_policy),
            input,
            predicate_detail::StrictlyPositivePredicate{}
        );
    }

    //  all_positive template function implementation (for ranges)
    template<std::ranges::input_range RangeT>
    requires (
        (!is_Image<std::remove_cvref_t<RangeT>>::value) &&
        (!is_Histogram_v<std::remove_cvref_t<RangeT>>) &&
        std::indirect_unary_predicate<
            predicate_detail::StrictlyPositivePredicate,
            std::ranges::iterator_t<const std::remove_cvref_t<RangeT>>
        >
    )
    constexpr bool all_positive(const RangeT& input)
    {
        return std::ranges::all_of(
            std::ranges::cbegin(input),
            std::ranges::cend(input),
            predicate_detail::StrictlyPositivePredicate{}
        );
    }

    //  all_positive template function implementation (for ranges with ExecutionPolicy)
    template<class ExecutionPolicy, std::ranges::forward_range RangeT>
    requires (
        std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
        (!is_Image<std::remove_cvref_t<RangeT>>::value) &&
        (!is_Histogram_v<std::remove_cvref_t<RangeT>>) &&
        std::indirect_unary_predicate<
            predicate_detail::StrictlyPositivePredicate,
            std::ranges::iterator_t<const std::remove_cvref_t<RangeT>>
        >
    )
    bool all_positive(ExecutionPolicy&& execution_policy, const RangeT& input)
    {
        return std::all_of(
            std::forward<ExecutionPolicy>(execution_policy),
            std::ranges::cbegin(input),
            std::ranges::cend(input),
            predicate_detail::StrictlyPositivePredicate{}
        );
    }

    //  all_non_negative template function implementation
    template<typename ElementT>
    constexpr auto all_non_negative(const Image<ElementT>& input)
    {
        return all_of(input, [](const auto& element) { return element >= 0; });
    }

    //  all_zero template function implementation
    template<std::default_initializable ElementT>
    requires ((!std::is_pointer_v<ElementT>) && std::predicate<std::equal_to<>, const ElementT&, const ElementT&>)
    constexpr auto all_zero(const Image<ElementT>& input)
    {
        return all_of(input, [](const ElementT& element) constexpr { return element == ElementT{}; });
    }

    //  all_negative template function implementation
    template<std::default_initializable ElementT>
    requires ((!std::is_pointer_v<ElementT>) && std::predicate<std::less<>, const ElementT&, const ElementT&>)
    constexpr auto all_negative(const Image<ElementT>& input)
    {
        if constexpr (std::unsigned_integral<std::remove_cv_t<ElementT>>)
        {
            return input.count() == 0;
        }
        else
        {
            return all_of(input, [](const ElementT& element) constexpr { return element < ElementT{}; });
        }
    }

    //  all_non_positive template function implementation
    template<typename ElementT>
    constexpr auto all_non_positive(const Image<ElementT>& input)
    {
        return all_of(input, [](const auto& element) { return element <= 0; });
    }

    //  any_of template function implementation
    template<typename ElementT, class UnaryPredicate>
    constexpr auto any_of(const Image<ElementT>& input, UnaryPredicate p)
    {
        return std::ranges::any_of(std::ranges::begin(input.getImageData()), std::ranges::end(input.getImageData()), p);
    }

    //  any_positive template function implementation
    template<typename ElementT>
    constexpr auto any_positive(const Image<ElementT>& input)
    {
        return any_of(input, [](const auto& element) { return element > 0; });
    }

    //  any_non_negative template function implementation
    template<typename ElementT>
    constexpr auto any_non_negative(const Image<ElementT>& input)
    {
        return any_of(input, [](const auto& element) { return element >= 0; });
    }

    //  any_zero template function implementation
    template<typename ElementT>
    constexpr auto any_zero(const Image<ElementT>& input)
    {
        return any_of(input, [](const auto& element) { return element == 0; });
    }

    //  any_negative template function implementation
    template<typename ElementT>
    constexpr auto any_negative(const Image<ElementT>& input)
    {
        return any_of(input, [](const auto& element) { return element < 0; });
    }

    //  any_non_positive template function implementation
    template<typename ElementT>
    constexpr auto any_non_positive(const Image<ElementT>& input)
    {
        return any_of(input, [](const auto& element) { return element <= 0; });
    }

    //  none_of template function implementation
    template<typename ElementT, class UnaryPredicate>
    constexpr auto none_of(const Image<ElementT>& input, UnaryPredicate p)
    {
        return std::ranges::none_of(std::ranges::begin(input.getImageData()), std::ranges::end(input.getImageData()), p);
    }

    //  none_positive template function implementation
    template<std::destructible ElementT>
    requires std::indirect_unary_predicate<predicate_detail::StrictlyPositivePredicate, image_data_const_iterator_t<ElementT>>
    constexpr auto none_positive(const Image<ElementT>& input)
    {
        return none_of(input, predicate_detail::StrictlyPositivePredicate{});
    }

    //  none_non_negative template function implementation
    template<typename ElementT>
    constexpr auto none_non_negative(const Image<ElementT>& input)
    {
        return none_of(input, [](const auto& element) { return element >= 0; });
    }

    //  none_zero template function implementation
    template<typename ElementT>
    constexpr auto none_zero(const Image<ElementT>& input)
    {
        return none_of(input, [](const auto& element) { return element == 0; });
    }

    //  none_negative template function implementation
    template<typename ElementT>
    constexpr auto none_negative(const Image<ElementT>& input)
    {
        return none_of(input, [](const auto& element) { return element < 0; });
    }

    //  none_non_positive template function implementation
    template<typename ElementT>
    constexpr auto none_non_positive(const Image<ElementT>& input)
    {
        return none_of(input, [](const auto& element) { return element <= 0; });
    }

    template<typename FirstElementT, typename... RestElementTs>
    [[nodiscard]] constexpr bool is_width_same(
        const Image<FirstElementT>& first,
        const Image<RestElementTs>&... rest) noexcept
    {
        if constexpr (sizeof...(RestElementTs) == 0)
        {
            return true;
        }
        else
        {
            const std::size_t first_width = first.getWidth();
            return ((first_width == rest.getWidth()) && ...);
        }
    }

    template<typename FirstElementT, typename... RestElementTs>
    [[nodiscard]] constexpr bool is_height_same(
        const Image<FirstElementT>& first,
        const Image<RestElementTs>&... rest) noexcept
    {
        if constexpr (sizeof...(RestElementTs) == 0)
        {
            return true;
        }
        else
        {
            const std::size_t first_height = first.getHeight();
            return ((first_height == rest.getHeight()) && ...);
        }
    }

    template<typename FirstElementT, typename... RestElementTs>
    [[nodiscard]] constexpr bool is_size_same(
        const Image<FirstElementT>& first,
        const Image<RestElementTs>&... rest) noexcept
    {
        if constexpr (sizeof...(RestElementTs) == 0)
        {
            return true;
        }
        else
        {
            const auto& first_size = first.getSize();
            return ((first_size == rest.getSize()) && ...);
        }
    }

    template<typename FirstElementT, typename... RestElementTs>
    constexpr void assert_width_same(
        const Image<FirstElementT>& first,
        const Image<RestElementTs>&... rest) noexcept
    {
        assert(is_width_same(first, rest...));
    }

    template<typename FirstElementT, typename... RestElementTs>
    constexpr void assert_height_same(
        const Image<FirstElementT>& first,
        const Image<RestElementTs>&... rest) noexcept
    {
        assert(is_height_same(first, rest...));
    }

    template<typename FirstElementT, typename... RestElementTs>
    constexpr void assert_size_same(
        const Image<FirstElementT>& first,
        const Image<RestElementTs>&... rest) noexcept
    {
        assert(is_size_same(first, rest...));
    }

    //  check_width_same template function implementation
    template<typename FirstElementT, typename... RestElementTs>
    constexpr void check_width_same(
        const Image<FirstElementT>& first,
        const Image<RestElementTs>&... rest)
    {
        if (!is_width_same(first, rest...))
        {
            throw std::runtime_error("Width mismatched!");
        }
    }

    //  check_height_same template function implementation
    template<typename FirstElementT, typename... RestElementTs>
    constexpr void check_height_same(
        const Image<FirstElementT>& first,
        const Image<RestElementTs>&... rest)
    {
        if (!is_height_same(first, rest...))
        {
            throw std::runtime_error("Height mismatched!");
        }
    }

    //  check_size_same template function implementation
    template<typename FirstElementT, typename... RestElementTs>
    constexpr void check_size_same(
        const Image<FirstElementT>& first,
        const Image<RestElementTs>&... rest)
    {
        if (!is_size_same(first, rest...))
        {
            throw std::runtime_error("Size mismatched!");
        }
    }

    //  is_symmetry template function implementation
    template<typename ElementT>
    [[nodiscard]] constexpr bool is_symmetry(const Image<ElementT>& input)
    {
        if (input.getDimensionality() != 2)
        {
            throw std::runtime_error("Input is not a matrix!");
        }
        if (input.getWidth() != input.getHeight())
        {
            return false;
        }
        const std::size_t n = input.getHeight();
        const auto elem_at = [&](const std::size_t r, const std::size_t c) -> const ElementT&
        {
            return input.at_without_boundary_check(c, r);
        };
        for (std::size_t r = 0; r < n; ++r)
        {
            if (!linalg::detail::is_row_symmetric<ElementT>(n, r, elem_at))
            {
                return false;
            }
        }
        return true;
    }

    //  zeros template function implementation
    template<typename ElementT, std::same_as<std::size_t>... Sizes>
    constexpr static auto zeros(Sizes... sizes)
    {
        auto output = Image<ElementT>(sizes...);
        return output;
    }

    //  zeros template function implementation
    template<typename ElementT, std::ranges::input_range Sizes>
    requires (std::same_as<std::ranges::range_value_t<Sizes>, std::size_t>) or
             (std::same_as<std::ranges::range_value_t<Sizes>, int>)
    constexpr static auto zeros(const Sizes& input)
    {
        return Image<ElementT>(input);
    }

    //  ones template function implementation
    template<typename ElementT, std::same_as<std::size_t>... Sizes>
    constexpr static auto ones(Sizes... sizes)
    {
        auto output = zeros<ElementT>(sizes...);
        output.setAllValue(1);
        return output;
    }

    //  nan template function implementation
    template<typename ElementT = double, std::same_as<std::size_t>... Sizes>
    constexpr static auto nan(Sizes... sizes)
    {
        auto output = zeros<ElementT>(sizes...);
        output.setAllValue(std::numeric_limits<double>::quiet_NaN());
        return output;
    }

    //  linear_index_to_indices template function implementation
    //  Helper function to convert linear index to N-dimensional indices
    template<std::ranges::input_range Sizes>
    requires(std::same_as<std::ranges::range_value_t<Sizes>, std::size_t>)
    constexpr static std::vector<std::size_t> linear_index_to_indices(
        const std::size_t linearIndex,
        const Sizes& strides,
        const Sizes& sizes)
    {
        const std::size_t dim = std::ranges::size(sizes);
        std::vector<std::size_t> indices(dim);
        for (std::size_t i = 0; i < dim; ++i) {
            indices[i] = (linearIndex / strides[i]) % sizes[i];
        }
        return indices;
    }

    //  linear_index_to_indices template function implementation
    template<std::ranges::input_range Sizes>
    requires(std::same_as<std::ranges::range_value_t<Sizes>, std::size_t>)
    constexpr static std::vector<std::size_t> linear_index_to_indices(
        std::size_t linear_idx,
        const Sizes& sizes
    )
    {
        std::vector<std::size_t> indices;
        std::size_t stride = 1;
        for (auto& s : sizes) {
            indices.emplace_back((linear_idx / stride) % s);
            stride *= s;
        }
        return indices;
    }

    //  generate template function implementation
    template<std::ranges::input_range Sizes, typename F>
    requires(((std::same_as<std::ranges::range_value_t<Sizes>, std::size_t>) or
              (std::same_as<std::ranges::range_value_t<Sizes>, int>)) and
             (std::invocable<F&>))
    constexpr static auto generate(F gen, const Sizes& sizes)
    {
        using ElementT = std::invoke_result_t<F>;
        auto count = std::reduce(std::ranges::cbegin(sizes), std::ranges::cend(sizes), std::size_t{ 1 }, std::multiplies());
        std::vector<ElementT> element_vector(count);
        std::ranges::generate(element_vector, gen);
        Image<ElementT> image(element_vector, sizes);
        return image;
    }

    //  generate template function implementation
    //  https://codereview.stackexchange.com/a/295600/231235
    template<typename F, class... Sizes>
    requires((std::invocable<F&>) and
             ((std::same_as<Sizes, std::size_t>&&...) or
              (std::same_as<Sizes, int>&&...)))
    constexpr static auto generate(F gen, Sizes... sizes)
    {
        return generate(gen, std::array<std::size_t, sizeof...(Sizes)>{ static_cast<std::size_t>(sizes)...});
    }

    //  rand template function implementation
    template<image_element_standard_floating_point_type ElementT = double, typename Urbg, class... Sizes>
    requires(std::uniform_random_bit_generator<std::remove_reference_t<Urbg>> and
             ((std::same_as<Sizes, std::size_t>&&...) or
              (std::same_as<Sizes, int>&&...)))
    constexpr static auto rand(Urbg&& urbg, Sizes... sizes)
    {
        //  Reference: https://stackoverflow.com/a/23143753/6667035
        //  Reference: https://codereview.stackexchange.com/a/294739/231235
        auto dist = std::uniform_real_distribution<ElementT>{};
        return generate([&dist, &urbg]() { return dist(urbg); }, sizes...);
    }

    //  rand template function implementation
    template<image_element_standard_floating_point_type ElementT = double, class... Size>
    requires((std::same_as<Size, std::size_t>&&...) or
             (std::same_as<Size, int>&&...))
    inline auto rand(Size... size)
    {
        return rand<ElementT>(std::mt19937{std::random_device{}()}, size...);
    }

    //  rand template function implementation
    template<image_element_standard_floating_point_type ElementT = double, typename Urbg>
    requires std::uniform_random_bit_generator<std::remove_reference_t<Urbg>>
    constexpr auto rand(Urbg&& urbg)
    {
        auto dist = std::uniform_real_distribution<ElementT>{};
        return Image<ElementT>(std::vector{ dist(urbg) }, std::size_t{ 1 }, std::size_t{ 1 });
    }

    //  rand template function implementation
    template<image_element_standard_floating_point_type ElementT = double>
    inline auto rand()
    {
        return rand<ElementT>(std::mt19937{std::random_device{}()});
    }

    //  randi template function implementation
    //  function that can handle everything, this one calls `generate()`
    template<std::integral ElementT = int, typename Urbg, class... Sizes>
    requires((std::uniform_random_bit_generator<std::remove_reference_t<Urbg>>) and
             ((std::same_as<Sizes, std::size_t>&&...) or
              (std::same_as<Sizes, int>&&...)))
    constexpr static auto randi(Urbg&& urbg, std::pair<ElementT, ElementT> min_and_max, Sizes... sizes)
    {
        auto dist = std::uniform_int_distribution<ElementT>{ min_and_max.first, min_and_max.second };
        if constexpr (sizeof...(Sizes) == 0)
        {
            
            return generate([&dist, &urbg]() { return dist(urbg); }, std::size_t{ 1 });
        }
        else
        {
            return generate([&dist, &urbg]() { return dist(urbg); }, sizes...);
        }
    }

    // randi template function implementation
    template<std::integral ElementT = int, class... Size>
    requires((std::same_as<Size, std::size_t>&&...) or
             (std::same_as<Size, int>&&...))
    inline auto randi(std::pair<ElementT, ElementT> min_and_max, Size... size)
    {
        return randi<ElementT>(std::mt19937{std::random_device{}()}, min_and_max, size...);
    }

    // randi template function implementation
    template<std::integral ElementT = int, class... Size>
    requires((std::same_as<Size, std::size_t>&&...) or
             (std::same_as<Size, int>&&...))
    inline auto randi(ElementT max, Size... size)
    {
        return randi<ElementT>(std::mt19937{ std::random_device{}() }, std::pair<ElementT, ElementT>{static_cast<ElementT>(1), max}, size...);
    }

    //  randi template function implementation
    template<std::integral ElementT = int, typename Urbg>
    requires std::uniform_random_bit_generator<std::remove_reference_t<Urbg>>
    constexpr auto randi(Urbg&& urbg, ElementT max)
    {
        return randi<ElementT>(std::forward<Urbg>(urbg), std::pair<ElementT, ElementT>{static_cast<ElementT>(1), max});
    }

    // randi template function implementation
    template<std::integral ElementT = int>
    inline auto randi(ElementT max)
    {
        return randi<ElementT>(std::mt19937{std::random_device{}()}, max);
    }

    //  generate_complex_image template function implementation
    template<class ElementT>
    requires(std::floating_point<ElementT> || std::integral<ElementT>)
    constexpr static auto generate_complex_image(const Image<ElementT>& real, const Image<ElementT>& imaginary)
    {
        if (real.getSize() != imaginary.getSize())
        {
            throw std::runtime_error("Size mismatched!");
        }
        return pixelwise_transform(
            [&](auto&& real_element, auto&& imaginary_element)
            {
                return std::complex{ real_element, imaginary_element };
            },
            real,
            imaginary
        );
    }

    /*
    //  conv2 template function implementation
    template<typename ElementT1, typename ElementT2>
    requires(std::floating_point<ElementT1> || std::integral<ElementT1> || is_complex<ElementT1>::value) &&
            (std::floating_point<ElementT2> || std::integral<ElementT2> || is_complex<ElementT2>::value)
    constexpr static auto conv2(const Image<ElementT1>& x, const Image<ElementT2>& y, bool is_size_same = false)
    {
        Image<ElementT1> output(x.getWidth() + y.getWidth() - 1, x.getHeight() + y.getHeight() - 1);
        for (std::size_t y1 = 0; y1 < x.getHeight(); ++y1) {
            auto* x_row = &(x.at(std::size_t{ 0 }, y1));
            for (std::size_t y2 = 0; y2 < y.getHeight(); ++y2) {
                auto* y_row = &(y.at(std::size_t{ 0 }, y2));
                auto* out_row = &(output.at(std::size_t{ 0 }, y1 + y2));
                for (std::size_t x1 = 0; x1 < x.getWidth(); ++x1) {
                    for (std::size_t x2 = 0; x2 < y.getWidth(); ++x2) {
                        out_row[x1 + x2] += x_row[x1] * y_row[x2];
                    }
                }
            }
        }
        if(is_size_same)
        {
            output = subimage(output, x.getWidth(), x.getHeight(), static_cast<double>(output.getWidth()) / 2.0, static_cast<double>(output.getHeight()) / 2.0);
        }
        return output;
    }
    */

    //  conv2 template function implementation
    template<typename ElementT, typename ElementT2>
    requires (((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>)) &&
              (std::floating_point<ElementT2> || std::integral<ElementT2> || is_complex<ElementT2>::value))
    constexpr static auto conv2(const Image<ElementT>& input1, const Image<ElementT2>& input2, bool is_size_same = false)
    {
        return apply_each(input1, [&](auto&& planes) { return conv2(planes, input2, is_size_same); });
    }

    //  DefaultConv2Functor struct implementation
    template<class ExecutionPolicy, typename KernelT>
    struct DefaultConv2Functor
    {
        ExecutionPolicy policy;
        const Image<KernelT>& kernel;
        bool is_size_same;

        template<typename PlaneT>
        constexpr auto operator()(const PlaneT& plane) const
        {
            return conv2(policy, plane, kernel, is_size_same);
        }
    };

    //  conv2 template function implementation (with Execution Policy)
    template<class ExecutionPolicy, typename ElementT1, typename ElementT2>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>) &&
             (arithmetic<ElementT1>) &&
             (arithmetic<ElementT2>)
    constexpr static auto conv2(
        ExecutionPolicy&& policy,
        const Image<ElementT1>& x,
        const Image<ElementT2>& y,
        const bool is_size_same = false
    )
    {
        using OutputT = std::common_type_t<ElementT1, ElementT2>;
        const std::size_t out_w = x.getWidth() + y.getWidth() - 1;
        const std::size_t out_h = x.getHeight() + y.getHeight() - 1;
        Image<OutputT> output(out_w, out_h);

        // Pre-flip the kernel 'y' to achieve contiguous memory access in the inner loop (cross-correlation)
        std::vector<ElementT2> y_flipped_data = y.getImageData();
        std::ranges::reverse(y_flipped_data);
        Image<ElementT2> y_flipped(y_flipped_data, y.getSize());

        const std::ptrdiff_t x_h = static_cast<std::ptrdiff_t>(x.getHeight());
        const std::ptrdiff_t x_w = static_cast<std::ptrdiff_t>(x.getWidth());
        const std::ptrdiff_t y_h = static_cast<std::ptrdiff_t>(y.getHeight());
        const std::ptrdiff_t y_w = static_cast<std::ptrdiff_t>(y.getWidth());

        auto indices = std::views::iota(std::size_t{ 0 }, out_w * out_h);

        std::for_each(
            std::forward<ExecutionPolicy>(policy),
            std::ranges::begin(indices),
            std::ranges::end(indices),
            [&](const std::size_t idx)
            {
                const std::ptrdiff_t out_y = static_cast<std::ptrdiff_t>(idx / out_w);
                const std::ptrdiff_t out_x = static_cast<std::ptrdiff_t>(idx % out_w);

                OutputT sum{};

                const std::ptrdiff_t y1_start = std::max(std::ptrdiff_t{ 0 }, out_y - y_h + 1);
                const std::ptrdiff_t y1_end = std::min(x_h - 1, out_y);

                const std::ptrdiff_t x1_start = std::max(std::ptrdiff_t{ 0 }, out_x - y_w + 1);
                const std::ptrdiff_t x1_end = std::min(x_w - 1, out_x);

                const std::ptrdiff_t offset_y = y_h - 1 - out_y;
                const std::ptrdiff_t offset_x = y_w - 1 - out_x;

                for (std::ptrdiff_t y1 = y1_start; y1 <= y1_end; ++y1)
                {
                    const auto* x_row = &(x.at_without_boundary_check(std::size_t{ 0 }, static_cast<std::size_t>(y1)));
                    const auto* y_f_row = &(y_flipped.at_without_boundary_check(std::size_t{ 0 }, static_cast<std::size_t>(offset_y + y1)));

                    // Inner loop has perfect sequential memory access for both arrays! (SIMD Auto-Vectorization)
                    for (std::ptrdiff_t x1 = x1_start; x1 <= x1_end; ++x1)
                    {
                        sum += static_cast<OutputT>(x_row[x1]) * static_cast<OutputT>(y_f_row[offset_x + x1]);
                    }
                }
                output.at_without_boundary_check(static_cast<std::size_t>(out_x), static_cast<std::size_t>(out_y)) = sum;
            }
        );

        if (is_size_same)
        {
            output = subimage(
                std::forward<ExecutionPolicy>(policy),
                output,
                x.getWidth(),
                x.getHeight(),
                out_w / 2,
                out_h / 2
            );
        }

        return output;
    }

    //  conv2 template function implementation (with default Execution Policy)
    template<typename ElementT1, typename ElementT2>
    requires (arithmetic<ElementT1>) && (arithmetic<ElementT2>)
    constexpr static auto conv2(
        const Image<ElementT1>& x,
        const Image<ElementT2>& y,
        const bool is_size_same = false
    )
    {
        // Use par_unseq to enable maximum multithreading & SIMD vectorization automatically
        return conv2(std::execution::par_unseq, x, y, is_size_same);
    }

    namespace impl {
        //  convolution_detail template function implementation
        //  This function is a recursive implementation of convolution.
        //  It performs convolution on the input image and kernel, and stores the result in the output image.
        //  Test: https://godbolt.org/z/ohe1EcWz5
        template<class ExecutionPolicy, typename ImageT, typename KernelT,
                 typename F = std::multiplies<std::common_type_t<ImageT, KernelT>>>
        requires((std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
                 && std::regular_invocable<F, ImageT, KernelT>)
        constexpr static void convolution_detail(
                    ExecutionPolicy&& execution_policy,
                    const Image<ImageT>& image,
                    const Image<KernelT>& kernel,
                    Image<ImageT>& output,
                    std::size_t level = 0,
                    std::size_t output_index = 0,
                    std::size_t index2 = 0,
                    std::size_t index3 = 0,
                    F f = {})
        {
            auto kernel_size = kernel.getSize(level);
            auto image_size = image.getSize(level);
            //  Cannot use #pragma omp parallel for collapse(2) here because the output_index, index2, and index3 are not thread-safe.
            for (std::size_t i = 0; i < kernel_size; ++i)
            {
                for (std::size_t j = 0; j < image_size; ++j)
                {
                    output_index += (i + j) * output.getStride(level);
                    index2 += j * image.getStride(level);
                    index3 += i * kernel.getStride(level);
                    if(level == 0)
                    {
                        output.set(output_index) = 
                                output.get(output_index) +
                                std::invoke(f, image.get(index2), kernel.get(index3));
                    }
                    else
                    {
                        convolution_detail(std::forward<ExecutionPolicy>(execution_policy), image, kernel, output, level - 1, output_index, index2, index3, f);
                    }
                    output_index -= (i + j) * output.getStride(level);
                    index2 -= j * image.getStride(level);
                    index3 -= i * kernel.getStride(level);
                }
            }
        }
    }

    //  convolution template function implementation
    //  https://codereview.stackexchange.com/a/293069/231235
    template<typename ElementT>
    requires(std::floating_point<ElementT> || std::integral<ElementT> || is_complex<ElementT>::value)
    constexpr static auto convolution(const Image<ElementT>& image, const Image<ElementT>& kernel, const bool is_size_same = false)
    {
        return convolution(std::execution::seq, image, kernel, is_size_same);
    }

    //  convolution template function implementation (with Execution Policy)
    //  https://codereview.stackexchange.com/a/293069/231235
    template<class ExecutionPolicy, typename ElementT>
    requires((std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>) &&
             (std::floating_point<ElementT> || std::integral<ElementT> || is_complex<ElementT>::value) &&
             (!std::same_as<std::remove_cv_t<ElementT>, bool>))
    constexpr static auto convolution(ExecutionPolicy&& execution_policy, const Image<ElementT>& image, const Image<ElementT>& kernel, const bool is_size_same = false)
    {
        /*  ranges::to support list: https://stackoverflow.com/a/74662256/6667035
        auto output_size =
            std::views::zip_transform(
                [](auto lhs, auto rhs){ return lhs + rhs - 1; },
                image.getSize(),
                kernel.getSize()
                ) | std::ranges::to<std::vector>();
        */
        std::vector<std::size_t> output_size;
        std::ranges::transform(
            image.getSize(),
            kernel.getSize(),
            std::back_inserter(output_size),
            [](auto lhs, auto rhs){ return lhs + rhs - 1; }
        );
        
        Image<ElementT> output(output_size);
        impl::convolution_detail(std::forward<ExecutionPolicy>(execution_policy), image, kernel, output, image.getSize().size() - 1);
        if (is_size_same)
        {
            output = subimage(
                std::forward<ExecutionPolicy>(execution_policy),
                image,
                image.getSize(),
                get_center_location(std::forward<ExecutionPolicy>(execution_policy), image)
                );
        }
        return output;
    }

    //  two dimensional discrete fourier transform template function implementation
    //  https://codereview.stackexchange.com/q/292276/231235
    template<typename ElementT, typename ComplexType = std::complex<long double>>
    requires(std::floating_point<ElementT> || std::integral<ElementT>)
    constexpr static auto dft2(const Image<ElementT>& input)
    {
        Image<ComplexType> output(input.getWidth(), input.getHeight());
        auto normalization_factor = std::sqrt(1.0 / static_cast<long double>(input.getWidth() * input.getHeight()));
        for (std::size_t y = 0; y < input.getHeight(); ++y)
        {
            for (std::size_t x = 0; x < input.getWidth(); ++x)
            {
                long double sum_real = 0.0;
                long double sum_imag = 0.0; 
                for (std::size_t n = 0; n < input.getHeight(); ++n)
                {
                    for (std::size_t m = 0; m < input.getWidth(); ++m)
                    {
                        sum_real += input.at_without_boundary_check(m, n) * 
                            std::cos(2 * std::numbers::pi_v<long double> * (x * m / static_cast<long double>(input.getWidth()) + y * n / static_cast<long double>(input.getHeight())));
                        sum_imag += -input.at_without_boundary_check(m, n) * 
                            std::sin(2 * std::numbers::pi_v<long double> * (x * m / static_cast<long double>(input.getWidth()) + y * n / static_cast<long double>(input.getHeight())));
                    }
                }
                output.at_without_boundary_check(x, y).real(normalization_factor * sum_real);
                output.at_without_boundary_check(x, y).imag(normalization_factor * sum_imag);
            }
        }
        return output;
    }

    //  two dimensional inverse discrete fourier transform template function implementation
    template<typename ElementT, typename ComplexType = std::complex<long double>>
    constexpr auto idft2(const Image<ElementT>& input)
    {
        Image<ComplexType> output(input.getWidth(), input.getHeight());
        auto normalization_factor = std::sqrt(1.0 / static_cast<long double>(input.getWidth() * input.getHeight()));
        for (std::size_t y = 0; y < input.getHeight(); ++y)
        {
            for (std::size_t x = 0; x < input.getWidth(); ++x)
            {
                std::complex<long double> sum = 0.0;
                std::complex<long double> i (0.0,1.0);
                for (std::size_t n = 0; n < input.getHeight(); ++n)
                {
                    for (std::size_t m = 0; m < input.getWidth(); ++m)
                    {
                        sum += input.at_without_boundary_check(m, n) * 
                            (std::cos(2 * std::numbers::pi_v<long double> * (x * m / static_cast<long double>(input.getWidth()) + y * n / static_cast<long double>(input.getHeight()))) +
                            i * std::sin(2 * std::numbers::pi_v<long double> * (x * m / static_cast<long double>(input.getWidth()) + y * n / static_cast<long double>(input.getHeight()))));
                    }
                }
                output.at_without_boundary_check(x, y) = normalization_factor * sum;
            }
        }
        return output;
    }
    
    /**
     * determinant3x3 template function implementation
     * @brief Calculates the determinant of a 3x3 matrix.
     * @param mat The 3x3 input matrix.
     * @return The determinant.
     */
    template<typename InputT, std::floating_point FloatingType = double>
    constexpr FloatingType determinant3x3(const Image<InputT>& mat)
    {
        // Rule of Sarrus or cofactor expansion for 3x3
        // | a b c |
        // | d e f |
        // | g h i |
        const FloatingType a = static_cast<FloatingType>(mat.at(0, 0));
        const FloatingType b = static_cast<FloatingType>(mat.at(1, 0)); // x, y access
        const FloatingType c = static_cast<FloatingType>(mat.at(2, 0));
        const FloatingType d = static_cast<FloatingType>(mat.at(0, 1));
        const FloatingType e = static_cast<FloatingType>(mat.at(1, 1));
        const FloatingType f = static_cast<FloatingType>(mat.at(2, 1));
        const FloatingType g = static_cast<FloatingType>(mat.at(0, 2));
        const FloatingType h = static_cast<FloatingType>(mat.at(1, 2));
        const FloatingType i = static_cast<FloatingType>(mat.at(2, 2));

        return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    }

    #ifdef USE_OPENCV
    //  to_cv_mat function implementation
    static auto to_cv_mat(const Image<RGB>& input)
    {
        cv::Mat output = cv::Mat::zeros(cv::Size(input.getWidth(), input.getHeight()), CV_8UC3);
        #pragma omp parallel for collapse(2)
        for (int y = 0; y < output.rows; ++y)
        {
            for (int x = 0; x < output.cols; ++x)
            {
                output.at<cv::Vec3b>(output.rows - y - 1, x)[0] = input.at(x, y).channels[2];
                output.at<cv::Vec3b>(output.rows - y - 1, x)[1] = input.at(x, y).channels[1];
                output.at<cv::Vec3b>(output.rows - y - 1, x)[2] = input.at(x, y).channels[0];
            }
        }
        return output;
    }

    //  to_color_image function implementation
    static auto to_color_image(const cv::Mat input)
    {
        auto output = Image<RGB>(input.cols, input.rows);
        #pragma omp parallel for collapse(2)
        for (int y = 0; y < input.rows; ++y)
        {
            for (int x = 0; x < input.cols; ++x)
            {
                output.at(x, y).channels[0] = input.at<cv::Vec3b>(input.rows - y - 1, x)[2];
                output.at(x, y).channels[1] = input.at<cv::Vec3b>(input.rows - y - 1, x)[1];
                output.at(x, y).channels[2] = input.at<cv::Vec3b>(input.rows - y - 1, x)[0];
            }
        }
        return output;
    }
    #endif

    //  rgb2hsv function implementation
    inline auto rgb2hsv(RGB input)
    {
        HSV output{};
        std::uint8_t Red = input.channels[0], Green = input.channels[1], Blue = input.channels[2];
        std::vector<std::uint8_t> v{ Red, Green, Blue };
        std::ranges::sort(v);
        std::uint8_t Max = v[2], Min = v[0];

        auto H1 = std::acos(0.5 * ((Red - Green) + (Red - Blue)) /
            std::sqrt(((std::pow((Red - Green), 2.0)) +
                (Red - Blue) * (Green - Blue)))) * (180.0 / std::numbers::pi);
        if (Max == Min)
        {
            output.channels[0] = 0.0;
        }
        else if (Blue <= Green)
        {
            output.channels[0] = H1;
        }
        else
        {
            output.channels[0] = 360.0 - H1;
        }
        if (Max == 0)
        {
            output.channels[1] = 0.0;
        }
        else
        {
            output.channels[1] = 1.0 - (static_cast<double>(Min) / static_cast<double>(Max));
        }
        output.channels[2] = Max;
        return output;
    }

    //  rgb2hsv function implementation
    inline auto rgb2hsv(RGB_DOUBLE input)
    {
        RGB rgb{static_cast<std::uint8_t>(input.channels[0]),
                static_cast<std::uint8_t>(input.channels[1]),
                static_cast<std::uint8_t>(input.channels[2])};
        return rgb2hsv(rgb);
    }

    //  hsv2rgb function implementation
    inline auto hsv2rgb(HSV input)
    {
        RGB output{};
        long double H = input.channels[0], S = input.channels[1], Max = input.channels[2];
        std::uint8_t hi = static_cast<std::uint8_t>(floor(H / 60.0));
        long double f = (H / 60.0) - hi;
        long double Min, q, t;
        Min = Max * (1.0 - S);
        q = Max * (1.0 - f * S);
        t = Max * (1.0 - (1.0 - f) * S);
        if (hi == 0)
        {
            output.channels[0] = static_cast<std::uint8_t>(Max);
            output.channels[1] = static_cast<std::uint8_t>(t);
            output.channels[2] = static_cast<std::uint8_t>(Min);
        }
        else if (hi == 1)
        {
            output.channels[0] = static_cast<std::uint8_t>(q);
            output.channels[1] = static_cast<std::uint8_t>(Max);
            output.channels[2] = static_cast<std::uint8_t>(Min);
        }
        else if (hi == 2)
        {
            output.channels[0] = static_cast<std::uint8_t>(Min);
            output.channels[1] = static_cast<std::uint8_t>(Max);
            output.channels[2] = static_cast<std::uint8_t>(t);
        }
        else if (hi == 3)
        {
            output.channels[0] = static_cast<std::uint8_t>(Min);
            output.channels[1] = static_cast<std::uint8_t>(q);
            output.channels[2] = static_cast<std::uint8_t>(Max);
        }
        else if (hi == 4)
        {
            output.channels[0] = static_cast<std::uint8_t>(t);
            output.channels[1] = static_cast<std::uint8_t>(Min);
            output.channels[2] = static_cast<std::uint8_t>(Max);
        }
        else if (hi == 5)
        {
            output.channels[0] = static_cast<std::uint8_t>(Max);
            output.channels[1] = static_cast<std::uint8_t>(Min);
            output.channels[2] = static_cast<std::uint8_t>(q);
        }
        return output;
    }

    //  Grayscale2RGB function implementation
    //  Grayscale2RGB function returns RGB pixel which represents GrayScale input in hue color scale. 
    inline auto Grayscale2RGB(GrayScale input)
    {
        HSV hsv;
        hsv.channels[0] = static_cast<double>(input) / 256.0 * 360;
        hsv.channels[1] = 1.0;
        hsv.channels[2] = 255.0;
        return hsv2rgb(hsv);
    }

    //  Grayscale2RGB function implementation
    inline auto Grayscale2RGB(const Image<GrayScale>& input)
    {
        auto input_data = input.getImageData();
        auto output_data = TinyDIP::recursive_transform([](auto&& input) { return Grayscale2RGB(input); }, input_data);
        Image<RGB> output(output_data, input.getSize());
        return output;
    }

    //  constructRGB template function implementation
    template<typename OutputT = RGB>
    static auto constructRGB(const Image<GrayScale>& r, const Image<GrayScale>& g, const Image<GrayScale>& b)
    {
        check_size_same(r, g);
        check_size_same(g, b);
        auto image_data_r = r.getImageData();
        auto image_data_g = g.getImageData();
        auto image_data_b = b.getImageData();
        std::vector<OutputT> new_data;
        new_data.resize(r.count());
        #pragma omp parallel for
        for (std::size_t index = 0; index < r.count(); ++index)
        {
            OutputT rgb {   image_data_r[index],
                        image_data_g[index],
                        image_data_b[index]};
            new_data[index] = rgb;
        }
        Image<OutputT> output(new_data, r.getSize());
        return output;
    }

    //  constructRGBDOUBLE template function implementation
    template<typename OutputT = RGB_DOUBLE>
    static auto constructRGBDOUBLE(const Image<double>& r, const Image<double>& g, const Image<double>& b)
    {
        check_size_same(r, g);
        check_size_same(g, b);
        auto image_data_r = r.getImageData();
        auto image_data_g = g.getImageData();
        auto image_data_b = b.getImageData();
        std::vector<OutputT> new_data;
        new_data.resize(r.count());
        #pragma omp parallel for
        for (std::size_t index = 0; index < r.count(); ++index)
        {
            OutputT rgb_double { image_data_r[index],
                                    image_data_g[index],
                                    image_data_b[index]};
            new_data[index] = rgb_double;
        }
        Image<OutputT> output(new_data, r.getSize());
        return output;
    }

    //  constructHSV template function implementation
    template<typename OutputT = HSV>
    static auto constructHSV(const Image<double>& h, const Image<double>& s, const Image<double>& v)
    {
        check_size_same(h, s);
        check_size_same(s, v);
        auto image_data_h = h.getImageData();
        auto image_data_s = s.getImageData();
        auto image_data_v = v.getImageData();
        std::vector<OutputT> new_data;
        new_data.resize(h.count());
        #pragma omp parallel for
        for (std::size_t index = 0; index < h.count(); ++index)
        {
            OutputT hsv {   image_data_h[index],
                        image_data_s[index],
                        image_data_v[index]};
            new_data[index] = hsv;
        }
        Image<OutputT> output(new_data, h.getSize());
        return output;
    }

    //  addChannel template function implementation
    template<class ElementT, std::size_t channel_count>
    constexpr static auto addChannel(const MultiChannel<ElementT, channel_count>& multichannel, const ElementT& input)
    {
        MultiChannel<ElementT, channel_count + 1> output{ append(multichannel.channels, input)};
        return output;
    }

    //  addChannel template function implementation
    template<class ElementT, std::size_t channel_count>
    constexpr static auto addChannel(const std::vector<MultiChannel<ElementT, channel_count>>& multichannel, std::vector<ElementT> inputs)
    {
        if (multichannel.size() != inputs.size())
        {
            throw std::runtime_error("Size mismatched!");
        }
        std::vector<MultiChannel<ElementT, channel_count + 1>> output(multichannel.size());
        for (std::size_t i = 0; i < multichannel.size(); i++)
        {
            output[i] = addChannel(multichannel[i], inputs[i]);
        }
        return output;
    }

    //  addChannel template function implementation
    template<class ElementT, std::size_t channel_count>
    constexpr static auto addChannel(const Image<MultiChannel<ElementT, channel_count>>& input, const Image<ElementT>& image_plane)
    {
        if (input.getSize() != image_plane.getSize())
        {
            throw std::runtime_error("Size mismatched!");
        }
        auto image_data1 = input.getImageData();
        auto image_data2 = image_plane.getImageData();
        return Image<MultiChannel<ElementT, channel_count + 1>>(addChannel(image_data1, image_data2), input.getSize());
    }

    //  addChannel template function implementation
    template<class ElementT, std::size_t channel_count, typename... Args>
    requires(is_Image<Args>::value && ...)
    constexpr static auto addChannel(const Image<MultiChannel<ElementT, channel_count>>& input, const Image<ElementT>& image_plane, const Args... images)
    {
        return addChannel(addChannel(input, image_plane), images...);
    }

    //  constructMultiChannel template function implementation
    template<typename ElementT, std::size_t channel_count = 1>
    constexpr static auto constructMultiChannel(const Image<ElementT>& input1)
    {
        auto image_data1 = input1.getImageData();
        std::vector<MultiChannel<ElementT, channel_count>> new_data;
        new_data.resize(input1.count());
        for (std::size_t index = 0; index < input1.count(); ++index)
        {
            new_data[index] = MultiChannel<ElementT, channel_count>{ image_data1[index] };
        }
        Image<MultiChannel<ElementT, channel_count>> output(new_data, input1.getSize());
        return output;
    }

    //  constructMultiChannel template function implementation
    template<typename ElementT, std::size_t channel_count = 2>
    static auto constructMultiChannel(const Image<ElementT>& input1, const Image<ElementT>& input2)
    {
        check_size_same(input1, input2);
        auto image_data1 = input1.getImageData();
        auto image_data2 = input2.getImageData();
        std::vector<MultiChannel<ElementT, channel_count>> new_data;
        new_data.resize(input1.count());
        #pragma omp parallel for
        for (std::size_t index = 0; index < input1.count(); ++index)
        {
            new_data[index] = MultiChannel<ElementT, channel_count>{ image_data1[index], image_data2[index] };
        }
        Image<MultiChannel<ElementT, channel_count>> output(new_data, input1.getSize());
        return output;
    }

    //  constructMultiChannel template function implementation
    template<typename ElementT, std::size_t channel_count = 3>
    static auto constructMultiChannel(const Image<ElementT>& input1, const Image<ElementT>& input2, const Image<ElementT>& input3)
    {
        check_size_same(input1, input2);
        check_size_same(input2, input3);
        auto image_data1 = input1.getImageData();
        auto image_data2 = input2.getImageData();
        auto image_data3 = input3.getImageData();
        std::vector<MultiChannel<ElementT, channel_count>> new_data;
        new_data.resize(input1.count());
        #pragma omp parallel for
        for (std::size_t index = 0; index < input1.count(); ++index)
        {
            MultiChannel<ElementT, channel_count> output_element 
                    {   image_data1[index],
                        image_data2[index],
                        image_data3[index]};
            new_data[index] = output_element;
        }
        Image<MultiChannel<ElementT, channel_count>> output(new_data, input1.getSize());
        return output;
    }

    //  constructMultiChannel template function implementation
    template<typename ElementT, typename... Args>
    requires(is_Image<Args>::value && ...)
    constexpr static auto constructMultiChannel(const Image<ElementT>& input1, const Image<ElementT>& input2, const Image<ElementT>& input3, const Args... images)
    {
        return addChannel(constructMultiChannel(input1, input2, input3), images...);
    }

    //  convert_image template function implementation
    //  Reference: https://codereview.stackexchange.com/a/292847/231235
    template<typename DstT, typename SrcT>
    requires(std::same_as<DstT, RGB_DOUBLE> or std::same_as<DstT, HSV>)
    static auto convert_image(Image<SrcT> input)
    {
        auto image_data = input.getImageData();
        std::vector<DstT> new_data;
        new_data.resize(input.count());
        #pragma omp parallel for
        for (std::size_t index = 0; index < input.count(); ++index)
        {
            DstT dst { static_cast<double>(image_data[index].channels[0]),
                       static_cast<double>(image_data[index].channels[1]),
                       static_cast<double>(image_data[index].channels[2])};
            new_data[index] = dst;
        }
        Image<DstT> output(new_data, input.getSize());
        return output;
    }

    //  convert_image template function implementation
    //  Reference: https://codereview.stackexchange.com/a/292847/231235
    template<typename DstT, typename SrcT>
    requires(std::same_as<DstT, RGB>)
    static auto convert_image(Image<SrcT> input)
    {
        auto image_data = input.getImageData();
        std::vector<DstT> new_data;
        new_data.resize(input.count());
        #pragma omp parallel for
        for (std::size_t index = 0; index < input.count(); ++index)
        {
            DstT dst { static_cast<GrayScale>(image_data[index].channels[0]),
                       static_cast<GrayScale>(image_data[index].channels[1]),
                       static_cast<GrayScale>(image_data[index].channels[2])};
            new_data[index] = dst;
        }
        Image<DstT> output(new_data, input.getSize());
        return output;
    }

    //  getPlane template function implementation
    template<class OutputT = unsigned char>
    static auto getPlane(const Image<RGB>& input, std::size_t index)
    {
        auto input_data = input.getImageData();
        std::vector<OutputT> output_data;
        output_data.resize(input.count());
        #pragma omp parallel for
        for (std::size_t i = 0; i < input.count(); ++i)
        {
            output_data[i] = input_data[i].channels[index];
        }
        auto output = Image<OutputT>(output_data, input.getSize());
        return output;
    }
    
    //  getPlane template function implementation
    template<class T = HSV, class OutputT = double>
    requires (std::same_as<T, HSV> || std::same_as<T, RGB_DOUBLE>)
    static auto getPlane(const Image<T>& input, std::size_t index)
    {
        auto input_data = input.getImageData();
        std::vector<OutputT> output_data;
        output_data.resize(input.count());
        #pragma omp parallel for
        for (std::size_t i = 0; i < input.count(); ++i)
        {
            output_data[i] = input_data[i].channels[index];
        }
        auto output = Image<OutputT>(output_data, input.getSize());
        return output;
    }

    //  getPlane template function implementation
    template<std::size_t channel_count = 3, class T>
    static auto getPlane(const Image<MultiChannel<T, channel_count>>& input, std::size_t index)
    {
        if (index >= channel_count)
        {
            throw std::runtime_error("Error: index must be less than channel_count.");
        }
        auto input_data = input.getImageData();
        std::vector<T> output_data;
        output_data.resize(input.count());
        #pragma omp parallel for
        for (std::size_t i = 0; i < input.count(); ++i)
        {
            output_data[i] = input_data[i].channels[index];
        }
        auto output = Image<T>(output_data, input.getSize());
        return output;
    }

    //  getRplane function implementation
    static auto getRplane(const Image<RGB>& input)
    {
        return getPlane(input, 0);
    }

    //  getRplane function implementation
    static auto getRplane(const Image<RGB_DOUBLE>& input)
    {
        return getPlane(input, 0);
    }

    //  getGplane function implementation
    static auto getGplane(const Image<RGB>& input)
    {
        return getPlane(input, 1);
    }

    //  getGplane function implementation
    static auto getGplane(const Image<RGB_DOUBLE>& input)
    {
        return getPlane(input, 1);
    }

    //  getBplane function implementation
    static auto getBplane(const Image<RGB>& input)
    {
        return getPlane(input, 2);
    }

    //  getBplane function implementation
    static auto getBplane(const Image<RGB_DOUBLE>& input)
    {
        return getPlane(input, 2);
    }

    //  getHplane function implementation
    static auto getHplane(const Image<HSV>& input)
    {
        return getPlane(input, 0);
    }

    //  getSplane function implementation
    static auto getSplane(const Image<HSV>& input)
    {
        return getPlane(input, 1);
    }

    //  getVplane function implementation
    static auto getVplane(const Image<HSV>& input)
    {
        return getPlane(input, 2);
    }

    //  histogram template function implementation
    //  https://codereview.stackexchange.com/q/295448/231235
    template<class ElementT = int>
    constexpr static auto histogram(const Image<ElementT>& input)
    {
        Histogram<ElementT> output(input);
        return output;
    }

    //  histogram_normalized template function implementation
    //  https://codereview.stackexchange.com/q/295419/231235
    template<class ElementT = std::uint8_t, class ProbabilityType = double>
    requires (std::same_as<ElementT, std::uint8_t> or
              std::same_as<ElementT, std::uint16_t>)
    constexpr static auto histogram_normalized(const Image<ElementT>& input)
    {
        std::array<ProbabilityType, std::numeric_limits<ElementT>::max() - std::numeric_limits<ElementT>::lowest() + 1> histogram_output{};
        auto image_data = input.getImageData();
        for (std::size_t i = 0; i < image_data.size(); ++i)
        {
            histogram_output[image_data[i]] += (1.0 / static_cast<ProbabilityType>(input.count()));
        }
        return histogram_output;
    }

    //  histogram_normalized template function implementation
    template<class ElementT = int, class ProbabilityType = double>
    constexpr static auto histogram_normalized(const Image<ElementT>& input)
    {
        std::map<ElementT, ProbabilityType> histogram_output{};
        auto image_data = input.getImageData();
        for (std::size_t i = 0; i < image_data.size(); ++i)
        {
            if (histogram_output.contains(image_data[i]))
            {
                histogram_output[image_data[i]] += (1.0 / static_cast<ProbabilityType>(input.count()));
            }
            else
            {
                histogram_output.emplace(image_data[i], 1.0 / static_cast<ProbabilityType>(input.count()));
            }
        }
        return histogram_output;
    }

    //  histogram_with_bins template function implementation
    template<std::size_t bins_count = 8, class ElementT = std::uint8_t>
    constexpr static auto histogram_with_bins(
        const Image<ElementT>& input,
        const ElementT lowest = std::numeric_limits<ElementT>::lowest(),
        const ElementT max = std::numeric_limits<ElementT>::max()
    )
    {
        std::array<std::size_t, bins_count> histogram_output{};
        
        auto image_data = input.getImageData();
        for (std::size_t i = 0; i < image_data.size(); ++i)
        {
            std::size_t bin_index = std::floor((static_cast<double>(image_data[i]) * static_cast<double>(bins_count)) / (static_cast<double>(max) - static_cast<double>(lowest)));
            if (bin_index == bins_count)
            {
                ++histogram_output[bins_count - 1];
            }
            else
            {
                ++histogram_output[bin_index];
            }
        }
        return histogram_output;
    }

    //  get_normalized_input template function implementation
    //  https://codereview.stackexchange.com/a/295540/231235
    template<class ElementT, std::size_t Count, class ProbabilityType = double>
    constexpr static auto get_normalized_input(
        const std::array<ElementT, Count>& input,
        const ProbabilityType& sum)
    {
        std::array<ProbabilityType, Count> output{};
        std::transform(std::ranges::cbegin(input), std::ranges::cend(input), std::ranges::begin(output),
            [&](auto&& element)
            {
                return static_cast<ProbabilityType>(element) / sum;
            });
        return output;
    }

    //  get_normalized_input template function implementation
    template<class ExPo, class ElementT, std::size_t Count, class ProbabilityType = double>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr static auto get_normalized_input(
        ExPo&& execution_policy,
        const std::array<ElementT, Count>& input,
        const ProbabilityType& sum)
    {
        std::array<ProbabilityType, Count> output{};
        std::transform(
            std::forward<ExPo>(execution_policy), std::ranges::cbegin(input), std::ranges::cend(input), std::ranges::begin(output),
            [&](auto&& element)
            {
                return static_cast<ProbabilityType>(element) / sum;
            });
        return output;
    }

    //  normalize_histogram template function implementation for std::array
    template<class ElementT, std::size_t Count, class ProbabilityType = double>
    constexpr static auto normalize_histogram(const std::array<ElementT, Count>& input)
    {
        auto sum = std::reduce(std::ranges::cbegin(input), std::ranges::cend(input));
        return get_normalized_input(input, static_cast<ProbabilityType>(sum));
    }

    //  normalize_histogram template function implementation for std::array (with Execution Policy)
    template<class ExecutionPolicy, class ElementT, std::size_t Count, class ProbabilityType = double>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr static auto normalize_histogram(ExecutionPolicy&& execution_policy, const std::array<ElementT, Count>& input)
    {
        auto sum = std::reduce(std::forward<ExecutionPolicy>(execution_policy), std::ranges::cbegin(input), std::ranges::cend(input));
        return get_normalized_input(std::forward<ExecutionPolicy>(execution_policy), input, static_cast<ProbabilityType>(sum));
    }

    //  normalize_histogram template function implementation (with Execution Policy)
    template<class ExecutionPolicy, class ElementT, class CountT, class ProbabilityType = double>
    requires((std::floating_point<CountT> || std::integral<CountT>) and
             (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>))
    constexpr static auto normalize_histogram(ExecutionPolicy&& execution_policy, const std::map<ElementT, CountT>& input)
    {
        auto sum = sum_second_element(input);
        std::map<ElementT, ProbabilityType> output{};
        for (const auto& [key, value] : input)
        {
            output.emplace(key, static_cast<ProbabilityType>(value) / static_cast<ProbabilityType>(sum));
        }
        return output;
    }

    //  normalize_histogram template function implementation
    template<class ElementT, class CountT, class ProbabilityType = double>
    requires(std::floating_point<CountT> || std::integral<CountT>)
    constexpr static auto normalize_histogram(const std::map<ElementT, CountT>& input)
    {
        return normalize_histogram(std::execution::seq, input);
    }
        
    //  otsu_threshold template function implementation (with Execution Policy)
    //  mimic https://github.com/DIPlib/diplib/blob/004755a94fa25a1da79928fd59728abe177bf304/src/histogram/threshold_algorithms.h#L30
    template <class ExPo, std::ranges::input_range RangeT, class FloatingType = double>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr static auto otsu_threshold(
        ExPo&& execution_policy,
        const RangeT& histogram)
    {
        FloatingType w1{};
        FloatingType w2{};
        FloatingType m1{};
        FloatingType m2{};
        for (std::size_t ii = 0; ii < histogram.size(); ++ii)
        {
            w2 += static_cast<FloatingType>(histogram[ii]);
            m2 += static_cast<FloatingType>(histogram[ii]) * static_cast<FloatingType>(ii);
        }
        FloatingType ssMax = -1e6;
        std::size_t maxInd{};
        for (std::size_t ii = 0; ii < histogram.size(); ++ii)
        {
            FloatingType tmp = static_cast<FloatingType>(histogram[ii]);
            w1 += tmp;
            w2 -= tmp;
            tmp *= static_cast<FloatingType>(ii);
            m1 += tmp;
            m2 -= tmp;
            FloatingType c1 = m1 / w1;
            FloatingType c2 = m2 / w2;
            FloatingType c = c1 - c2;
            FloatingType ss = w1 * w2 * c * c;
            if (ss > ssMax)
            {
                ssMax = ss;
                maxInd = ii;
            }
        }
        return (ssMax == -1e6) ? histogram.size() : maxInd;
    }

    //  otsu_threshold template function implementation
    template <std::ranges::input_range RangeT>
    constexpr static auto otsu_threshold(const RangeT& histogram)
    {
        return otsu_threshold(std::execution::seq, histogram);
    }

    //  otsu_threshold template function implementation
    template <class ExPo, class ElementT>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr static auto otsu_threshold(
        ExPo&& execution_policy,
        const Image<ElementT>& input)
    {
        return otsu_threshold(
            std::forward<ExPo>(execution_policy),
            Histogram<ElementT>(input).to_probabilities_vector(
                std::forward<ExPo>(execution_policy)
            )
        );
    }

    //  otsu_threshold template function implementation
    template<class ElementT>
    constexpr static auto otsu_threshold(
        const Image<ElementT>& input)
    {
        return otsu_threshold(std::execution::seq, Histogram<ElementT>(input).to_probabilities_vector());
    }

    //  apply_each_pixel template function implementation
    template<class ExPo, class ElementT, class F, class... Args>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr static auto apply_each_pixel(ExPo&& execution_policy, const Image<ElementT>& input, F operation, Args&&... args)
    {
        std::vector<std::invoke_result_t<F, ElementT, Args...>> output_vector;
        auto input_count = input.count();
        auto input_vector = input.getImageData();
        output_vector.resize(input_count);
        std::transform(std::forward<ExPo>(execution_policy), input_vector.begin(), input_vector.end(), output_vector.begin(), [&](auto& elem) { return std::invoke(operation, elem, args...); });
        return Image<std::invoke_result_t<F, ElementT, Args...>>(output_vector, input.getSize());
    }

    //  apply_each_pixel_openmp template function implementation
    template<class ElementT, class F, class... Args>
    static auto apply_each_pixel_openmp(const Image<ElementT>& input, F operation, Args&&... args)
    {
        std::vector<std::invoke_result_t<F, ElementT, Args...>> output_vector;
        auto input_count = input.count();
        auto input_vector = input.getImageData();
        output_vector.resize(input_count);
        #pragma omp parallel for
        for (std::size_t i = 0; i < input_count; ++i)
        {
            output_vector[i] = std::invoke(operation, input_vector[i], args...);
        }
        return Image<std::invoke_result_t<F, ElementT, Args...>>(output_vector, input.getSize());
    }

    //  apply_threshold_openmp template function implementation
    template <typename ElementT>
    constexpr static auto apply_threshold_openmp(const Image<ElementT>& image, const ElementT threshold)
    {
        return apply_each_pixel_openmp(image,
            [&](const ElementT& each_pixel)
            {
                return (each_pixel > threshold) ? std::numeric_limits<ElementT>::max() : std::numeric_limits<ElementT>::lowest();
            });
    }

    //  apply_each template function implementation
    template<class F, class... Args>
    constexpr static auto apply_each(const Image<RGB>& input, F operation, Args&&... args)
    {
        auto Rplane = std::async(std::launch::async, [&] { return std::invoke(operation, getRplane(input), args...); });
        auto Gplane = std::async(std::launch::async, [&] { return std::invoke(operation, getGplane(input), args...); });
        auto Bplane = std::async(std::launch::async, [&] { return std::invoke(operation, getBplane(input), args...); });
        if constexpr ((std::is_same<Image<GrayScale>, decltype(Rplane.get())>::value) and
                      (std::is_same<Image<GrayScale>, decltype(Gplane.get())>::value) and
                      (std::is_same<Image<GrayScale>, decltype(Bplane.get())>::value))
        {
            return constructRGB(Rplane.get(), Gplane.get(), Bplane.get());
        }
        else if constexpr ((std::is_same<Image<double>, decltype(Rplane.get())>::value) and
                           (std::is_same<Image<double>, decltype(Gplane.get())>::value) and
                           (std::is_same<Image<double>, decltype(Bplane.get())>::value))
        {
            return constructRGBDOUBLE(Rplane.get(), Gplane.get(), Bplane.get());
        }
        else
        {
            return constructMultiChannel(Rplane.get(), Gplane.get(), Bplane.get());
        }
    }

    //  apply_each template function implementation
    template<class F, class... Args>
    constexpr static auto apply_each(const Image<RGB_DOUBLE>& input, F operation, Args&&... args)
    {
        auto Rplane = std::async(std::launch::async, [&] { return std::invoke(operation, getRplane(input), args...); });
        auto Gplane = std::async(std::launch::async, [&] { return std::invoke(operation, getGplane(input), args...); });
        auto Bplane = std::async(std::launch::async, [&] { return std::invoke(operation, getBplane(input), args...); });
        if constexpr ((std::is_same<Image<double>, decltype(Rplane.get())>::value) and
                      (std::is_same<Image<double>, decltype(Gplane.get())>::value) and
                      (std::is_same<Image<double>, decltype(Bplane.get())>::value))
        {
            return constructRGBDOUBLE(Rplane.get(), Gplane.get(), Bplane.get());
        }
        else
        {
            return constructMultiChannel(Rplane.get(), Gplane.get(), Bplane.get());
        }
    }

    //  apply_each template function implementation
    template<class F, class... Args>
    constexpr static auto apply_each(const Image<HSV>& input, F operation, Args&&... args)
    {
        auto Hplane = std::async(std::launch::async, [&] { return std::invoke(operation, getHplane(input), args...); });
        auto Splane = std::async(std::launch::async, [&] { return std::invoke(operation, getSplane(input), args...); });
        auto Vplane = std::async(std::launch::async, [&] { return std::invoke(operation, getVplane(input), args...); });
        if constexpr ((std::is_same<Image<double>, decltype(Hplane.get())>::value) and
                      (std::is_same<Image<double>, decltype(Splane.get())>::value) and
                      (std::is_same<Image<double>, decltype(Vplane.get())>::value))
        {
            return constructHSV(Hplane.get(), Splane.get(), Vplane.get());
        }
        else
        {
            return constructMultiChannel(Hplane.get(), Splane.get(), Vplane.get());
        }
    }

    //  apply_each_impl template function implementation
    // Helper function implementation using index_sequence
    template<class ElementT, std::size_t Channels, class F, class... Args, std::size_t... Is>
    constexpr static auto apply_each_impl(const Image<MultiChannel<ElementT, Channels>>& input, F operation, Args&&... args, std::index_sequence<Is...>) {
        return constructMultiChannel(
            std::async(std::launch::async, [&] {
                return std::invoke(operation, getPlane(input, Is), std::forward<Args>(args)...);
                }).get()...
                    );
    }

    //  apply_each template function implementation
    template<class ElementT, std::size_t Channels, class F, class... Args>
    constexpr static auto apply_each(const Image<MultiChannel<ElementT, Channels>>& input, F operation, Args&&... args)
    {
        return apply_each_impl(input, operation, std::forward<Args>(args)..., std::make_index_sequence<Channels>{});
    }

    //  apply_each template function implementation
    template<class ElementT, class F, class... Args>
    constexpr static auto apply_each(const Image<MultiChannel<ElementT, 3>>& input, F operation, Args&&... args)
    {
        return constructMultiChannel(
            std::async(std::launch::async, [&] { return std::invoke(operation, getPlane(input, 0), args...); }).get(),
            std::async(std::launch::async, [&] { return std::invoke(operation, getPlane(input, 1), args...); }).get(),
            std::async(std::launch::async, [&] { return std::invoke(operation, getPlane(input, 2), args...); }).get()
        );
    }

    //  apply_each template function implementation
    template<class F, class... Args>
    constexpr static auto apply_each(const Image<RGB>& input1, const Image<RGB>& input2, F operation, Args&&... args)
    {
        auto Rplane = std::async(std::launch::async, [&] { return std::invoke(operation, getRplane(input1), getRplane(input2), args...); });
        auto Gplane = std::async(std::launch::async, [&] { return std::invoke(operation, getGplane(input1), getGplane(input2), args...); });
        auto Bplane = std::async(std::launch::async, [&] { return std::invoke(operation, getBplane(input1), getBplane(input2), args...); });
        return constructRGB(Rplane.get(), Gplane.get(), Bplane.get());
    }

    //  apply_each template function implementation
    template<class F, class... Args>
    constexpr static auto apply_each(const Image<RGB_DOUBLE>& input1, const Image<RGB_DOUBLE>& input2, F operation, Args&&... args)
    {
        auto Rplane = std::async(std::launch::async, [&] { return std::invoke(operation, getRplane(input1), getRplane(input2), args...); });
        auto Gplane = std::async(std::launch::async, [&] { return std::invoke(operation, getGplane(input1), getGplane(input2), args...); });
        auto Bplane = std::async(std::launch::async, [&] { return std::invoke(operation, getBplane(input1), getBplane(input2), args...); });
        return constructRGBDOUBLE(Rplane.get(), Gplane.get(), Bplane.get());
    }

    //  apply_each template function implementation
    template<class F, class... Args>
    constexpr static auto apply_each(const Image<HSV> input1, const Image<HSV> input2, F operation, Args&&... args)
    {
        auto Hplane = std::async(std::launch::async, [&] { return std::invoke(operation, getHplane(input1), getHplane(input2), args...); });
        auto Splane = std::async(std::launch::async, [&] { return std::invoke(operation, getSplane(input1), getSplane(input2), args...); });
        auto Vplane = std::async(std::launch::async, [&] { return std::invoke(operation, getVplane(input1), getVplane(input2), args...); });
        return constructHSV(Hplane.get(), Splane.get(), Vplane.get());
    }

    //  apply_each template function implementation
    template<class ElementT, class F, class... Args>
    constexpr static auto apply_each(const Image<MultiChannel<ElementT, 3>> input1, const Image<MultiChannel<ElementT, 3>> input2, F operation, Args&&... args)
    {
        auto plane1 = std::async(std::launch::async, [&] { return std::invoke(operation, getPlane(input1, 0), getPlane(input2, 0), args...); });
        auto plane2 = std::async(std::launch::async, [&] { return std::invoke(operation, getPlane(input1, 1), getPlane(input2, 1), args...); });
        auto plane3 = std::async(std::launch::async, [&] { return std::invoke(operation, getPlane(input1, 2), getPlane(input2, 2), args...); });
        return constructMultiChannel(plane1.get(), plane2.get(), plane3.get());
    }

    //  apply_each_single_output template function implementation
    template<class ElementT, class F, class... Args>
    constexpr static auto apply_each_single_output(const std::size_t channel_count, const Image<ElementT>& input1, F operation, Args&&... args)
    {
        std::vector<decltype(std::invoke(operation, getPlane(input1, 0), args...))> output;
        output.reserve(channel_count);
        for (std::size_t channel_index = 0; channel_index < channel_count; ++channel_index)
        {
            output.emplace_back(std::invoke(operation, getPlane(input1, channel_index), args...));
        }
        return output;
    }

    //  apply_each_single_output template function implementation
    template<class ElementT, class F, class... Args>
    constexpr static auto apply_each_single_output(const std::size_t channel_count, const Image<ElementT>& input1, const Image<ElementT>& input2, F operation, Args&&... args)
    {
        std::vector<decltype(std::invoke(operation, getPlane(input1, 0), getPlane(input2, 0), args...))> output;
        output.reserve(channel_count);
        for (std::size_t channel_index = 0; channel_index < channel_count; ++channel_index)
        {
            output.emplace_back(std::invoke(operation, getPlane(input1, channel_index), getPlane(input2, channel_index), args...));
        }
        return output;
    }

    //  im2double function implementation
    inline auto im2double(Image<RGB> input)
    {
        return convert_image<RGB_DOUBLE>(input);
    }

    //  im2double function implementation
    inline auto im2double(Image<GrayScale> input)
    {
        return input.cast<double>();
    }

    //  im2uint8 function implementation
    inline auto im2uint8(Image<RGB_DOUBLE> input)
    {
        return convert_image<RGB>(input);
    }

    //  im2uint8 function implementation
    inline auto im2uint8(Image<double> input)
    {
        return input.cast<GrayScale>();
    }

    //  cast template function implementation
    template<typename TargetT, typename ElementT>
    requires (requires(const Image<ElementT>& input) { input.template cast<TargetT>(); })
    constexpr auto cast(const Image<ElementT>& input)
    {
        return input.template cast<TargetT>();
    }

    //  cast template function implementation with ExecutionPolicy
    template<typename TargetT, class ExPo, typename ElementT>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExPo>> &&
              requires(const Image<ElementT>& input, ExPo&& execution_policy) {
                  input.template cast<TargetT>(std::forward<ExPo>(execution_policy));
              })
    auto cast(ExPo&& execution_policy, const Image<ElementT>& input)
    {
        return input.template cast<TargetT>(std::forward<ExPo>(execution_policy));
    }

    //  print_with_latex function implementation
    inline void print_with_latex(Image<RGB> input)
    {
        std::cout << "\\begin{tikzpicture}[x=1cm,y=0.4cm]\n";
        for (std::size_t y = 0; y < input.getHeight(); ++y)
        {
            for (std::size_t x = 0; x < input.getWidth(); ++x)
            {
                auto R = input.at(x, y).channels[0];
                auto G = input.at(x, y).channels[1];
                auto B = input.at(x, y).channels[2];

                std::cout << "\\draw (" << x << "," << y << 
                    ") node[anchor=south,fill={rgb:red," << +R << ";green," << +G << ";blue," << +B << "}] {};\n";
            }
        }
        std::cout << "\\end{tikzpicture}\n";
    }

    //  print_with_latex_to_file function implementation
    inline void print_with_latex_to_file(Image<RGB> input, std::string filename)
    {
        std::ofstream newfile;
        newfile.open(filename);
        newfile << "\\begin{tikzpicture}[x=1cm,y=0.4cm]\n";
        for (std::size_t y = 0; y < input.getHeight(); ++y)
        {
            for (std::size_t x = 0; x < input.getWidth(); ++x)
            {
                auto R = input.at(x, y).channels[0];
                auto G = input.at(x, y).channels[1];
                auto B = input.at(x, y).channels[2];

                newfile << "\\draw (" << x << "," << y <<
                    ") node[anchor=south,fill={rgb:red," << +R << ";green," << +G << ";blue," << +B << "}] {};\n";
            }
        }
        newfile << "\\end{tikzpicture}\n";
        newfile.close();
        return;
    }

    //  subimage template function implementation for N dimensional image
    template<class ExecutionPolicy, typename ElementT, std::ranges::input_range Sizes, std::ranges::input_range Centers>
    requires (
        (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>) &&
        (std::same_as<std::ranges::range_value_t<Sizes>, std::size_t> ||
         std::same_as<std::ranges::range_value_t<Sizes>, int>) &&
        (std::same_as<std::ranges::range_value_t<Centers>, std::size_t> ||
         std::same_as<std::ranges::range_value_t<Centers>, int>)
    )
    constexpr static auto subimage(
        ExecutionPolicy&& execution_policy,
        const Image<ElementT>& input,
        const Sizes& new_sizes,
        const Centers& centers,
        const ElementT default_element = ElementT{})
    {
        const std::size_t dim = input.getDimensionality();
        if (new_sizes.size() != dim || centers.size() != dim)
        {
            throw std::runtime_error("subimage: new_sizes and centers must match input dimensionality");
        }

        // Compute start indices for each dimension
        std::vector<std::size_t> start(dim);
        for (std::size_t i = 0; i < dim; ++i)
        {
            start[i] = centers[i] - static_cast<std::size_t>(std::floor(static_cast<double>(new_sizes[i]) / 2.0));
        }

        auto count = std::reduce(
            std::ranges::cbegin(new_sizes),
            std::ranges::cend(new_sizes),
            std::size_t{ 1 },
            std::multiplies()
        );
        Image<ElementT> output(
            std::vector<ElementT>(count),
            new_sizes
        );

        std::vector<std::size_t> new_sizes_vec;
        new_sizes_vec.resize(std::ranges::size(new_sizes));  // ✅ Pre-size the vector

        std::transform(
            std::forward<ExecutionPolicy>(execution_policy),
            std::ranges::cbegin(new_sizes),
            std::ranges::cend(new_sizes),
            std::ranges::begin(new_sizes_vec),  // Valid since vector is pre-sized
            [](auto&& element) { return static_cast<std::size_t>(element); }
        );

        // Precompute strides using new_sizes_vec
        std::vector<std::size_t> strides(dim, 1);
        for (std::size_t i = 1; i < dim; ++i)
        {
            strides[i] = strides[i - 1] * new_sizes_vec[i - 1];
        }

        // Iterate through all output elements
        const std::size_t total_elements = output.count();
        for (std::size_t idx = 0; idx < total_elements; ++idx)
        {
            // Use helper function to get indices
            const auto output_indices = linear_index_to_indices(idx, strides, new_sizes_vec);

            // Compute input indices and validate
            bool valid = true;
            std::vector<std::size_t> input_indices(dim);
            for (std::size_t i = 0; i < dim; ++i)
            {
                input_indices[i] = start[i] + output_indices[i];
                if (input_indices[i] >= input.getSize(i))
                {
                    valid = false;
                    break;
                }
            }

            // Assign value
            output.set(idx) = valid ? 
                input.at(input_indices) : 
                default_element;
        }

        return output;
    }

    //  subimage template function implementation
    //  Old Test (only for 2D case): https://godbolt.org/z/9vv3eGYhq
    //  Old Test (not using range-based parameters): https://godbolt.org/z/za9o7KnMP
    //  Test: https://godbolt.org/z/oc1M3ojWs
    template<typename ElementT>
    constexpr static auto subimage(
        const Image<ElementT>& input,
        const std::size_t width,
        const std::size_t height,
        const std::size_t xcenter,
        const std::size_t ycenter,
        const ElementT default_element = ElementT{}
    )
    {
        return subimage(
            std::execution::seq,
            input, 
            std::vector<std::size_t>{width, height}, 
            std::vector<std::size_t>{xcenter, ycenter}, 
            default_element);
    }

    //  subimage template function implementation (with execution policy)
    template<class ExecutionPolicy, typename ElementT>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr static auto subimage(
        ExecutionPolicy&& execution_policy,
        const Image<ElementT>& input,
        const std::size_t width,
        const std::size_t height,
        const std::size_t xcenter,
        const std::size_t ycenter,
        const ElementT default_element = ElementT{}
    )
    {
        return subimage(
            std::forward<ExecutionPolicy>(execution_policy),
            input, 
            std::vector<std::size_t>{width, height}, 
            std::vector<std::size_t>{xcenter, ycenter}, 
            default_element);
    }

    //  subimage2 template function implementation
    template<typename ElementT>
    static auto subimage2(const Image<ElementT>& input, const std::size_t startx, const std::size_t endx, const std::size_t starty, const std::size_t endy)
    {
        if (startx > endx)
        {
            throw std::runtime_error(Formatter() << "error: startx > endx startx = " << startx << ", endx = " << endx << '\n');
        }
        if (starty > endy)
        {
            throw std::runtime_error(Formatter() << "error: starty > endy starty = " << starty << ", endy = " << endy << '\n');
        }
        if ((startx > input.getWidth()) || (endx > input.getWidth()))
        {
            throw std::runtime_error(Formatter() << "error: (startx or endx) > image width\n");
        }
        if ((starty > input.getHeight()) || (endy > input.getHeight()))
        {
            throw std::runtime_error(Formatter() << "error: (starty or endy) > image height\n");
        }
        Image<ElementT> output(endx - startx + 1, endy - starty + 1);
        const auto width = output.getWidth();
        const auto height = output.getHeight();
        #pragma omp parallel for collapse(2)
        for (std::size_t y = 0; y < height; ++y)
        {
            for (std::size_t x = 0; x < width; ++x)
            {
                output.at_without_boundary_check(x, y) = input.at_without_boundary_check(startx + x, starty + y);
            }
        }
        return output;
    }

    template<typename ElementT>
    requires (std::same_as<ElementT, RGB>)
    constexpr static auto highlight_region(
        const Image<ElementT>& input,
        const std::size_t startx, const std::size_t endx, const std::size_t starty, const std::size_t endy,
        const std::size_t width = 5, const std::uint8_t value_r = 223, const std::uint8_t value_g = 0, const std::uint8_t value_b = 34)
    {
        assert(startx <= endx);
        assert(starty <= endy);
        auto output = input;
        for (std::size_t y = starty - width / 2; y < endy + width / 2; ++y)
        {
            for (std::size_t x = startx - width / 2; x < endx + width / 2; ++x)
            {
                if (std::abs(static_cast<int>(x) - static_cast<int>(startx)) < width ||
                    std::abs(static_cast<int>(x) - static_cast<int>(endx)) < width ||
                    std::abs(static_cast<int>(y) - static_cast<int>(starty)) < width ||
                    std::abs(static_cast<int>(y) - static_cast<int>(endy)) < width)
                {
                    output.at(x, y).channels[0] = value_r;
                    output.at(x, y).channels[1] = value_g;
                    output.at(x, y).channels[2] = value_b;
                }
            }
        }
        return output;
    }

    /*  split template function
    *   xsegments is a number for the block count in x axis
    *   ysegments is a number for the block count in y axis
    */
    template<typename ElementT>
    constexpr static auto split(const Image<ElementT>& input, std::size_t xsegments, std::size_t ysegments)
    {
        std::vector<std::vector<Image<ElementT>>> output;
        std::size_t block_size_x = input.getWidth() / xsegments;
        std::size_t block_size_y = input.getHeight() / ysegments;
        for (std::size_t y = 0; y < ysegments; ++y)
        {
            std::vector<Image<ElementT>> output2;
            for (std::size_t x = 0; x < xsegments; ++x)
            {
                output2.push_back(subimage2(input,
                    x * block_size_x,
                    (x + 1) * block_size_x - 1,
                    y * block_size_y,
                    (y + 1) * block_size_y - 1));
            }
            output.push_back(output2);
        }
        return output;
    }

    /*  split_overlap template function implementation
    *   xsegments is a number for the block count in x axis
    *   ysegments is a number for the block count in y axis
    */
    template<class ExecutionPolicy, typename ElementT>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr static auto split_overlap(
        ExecutionPolicy&& execution_policy,
        const Image<ElementT>& input,
        std::size_t xsegments,
        std::size_t ysegments,
        std::size_t x_extension_pixel_count,
        std::size_t y_extension_pixel_count,
        const BoundaryCondition boundaryCondition = BoundaryCondition::mirror,
        const ElementT& value_for_constant_padding = ElementT{}
    )
    {
        std::vector<std::vector<Image<ElementT>>> output;
        std::size_t block_size_x = input.getWidth() / xsegments;
        std::size_t block_size_y = input.getHeight() / ysegments;
        auto extended_input = generate_padded_image(
            std::forward<ExecutionPolicy>(execution_policy),
            input,
            x_extension_pixel_count,
            y_extension_pixel_count,
            boundaryCondition,
            value_for_constant_padding
        );
        for (std::size_t y = 0; y < ysegments; ++y)
        {
            std::vector<Image<ElementT>> output2;
            for (std::size_t x = 0; x < xsegments; ++x)
            {
                std::vector<std::size_t> new_sizes{block_size_x + 2 * x_extension_pixel_count, block_size_y + 2 * y_extension_pixel_count};
                auto centerx = x * block_size_x + static_cast<std::size_t>((block_size_x - 1) / 2.0);
                auto centery = y * block_size_y + static_cast<std::size_t>((block_size_y - 1) / 2.0);
                std::vector<std::size_t> centers{centerx, centery};
                output2.push_back(subimage(
                    std::forward<ExecutionPolicy>(execution_policy),
                    extended_input,
                    new_sizes,
                    centers
                    ));
            }
            output.push_back(output2);
        }
        return output;
    }

    // Default functor struct with call operator achieving maximum precision
    template<arithmetic OutputT = long double>
    struct DefaultPixelwiseSumOp
    {
        template<arithmetic... Ts>
        requires (sizeof...(Ts) >= 1)
        constexpr OutputT operator()(const Ts&... values) const noexcept
        {
            return (static_cast<OutputT>(values) + ...);
        }
    };

    namespace detail
    {

        template<
            std::size_t unwrap_level,
            typename PixelOp,
            typename FirstElementT,
            typename... RestElementTs
        >
        concept valid_pixelwise_op =
            (unwrap_level >= 1) and
            ((unwrap_level - 1) <= recursive_depth<FirstElementT, RestElementTs...>()) and
            recursive_regular_invocable<
                unwrap_level - 1,
                PixelOp,
                FirstElementT,
                RestElementTs...
            > and
            requires
            {
                typename recursive_variadic_invoke_result_t<
                    unwrap_level - 1,
                    PixelOp,
                    FirstElementT,
                    RestElementTs...
                >;
            } and
            (not std::is_void_v<
                recursive_variadic_invoke_result_t<
                    unwrap_level - 1,
                    PixelOp,
                    FirstElementT,
                    RestElementTs...
                >
            >);

        template<
            std::size_t unwrap_level = 1,
            std::ranges::random_access_range OutRange,
            std::copy_constructible PixelOp = DefaultPixelwiseSumOp<>,
            std::ranges::random_access_range FirstRange,
            std::ranges::random_access_range... RestRanges
        >
        requires (
            std::ranges::sized_range<OutRange> and
            std::ranges::sized_range<FirstRange> and
            (std::ranges::sized_range<RestRanges> and ...) and
            valid_pixelwise_op<
                unwrap_level,
                PixelOp,
                std::remove_cvref_t<std::ranges::range_value_t<FirstRange>>,
                std::remove_cvref_t<std::ranges::range_value_t<RestRanges>>...
            >
        )
        void pixelwise_transform_omp_impl(
            OutRange& out_range,
            const PixelOp& op,
            const FirstRange& first_range,
            const RestRanges&... rest_ranges
        )
        {
            const auto signed_total =
                static_cast<std::ptrdiff_t>(std::ranges::size(out_range));

            #pragma omp parallel for
            for (std::ptrdiff_t i = 0; i < signed_total; ++i)
            {
                const auto idx = static_cast<std::size_t>(i);
                out_range[idx] = recursive_transform<unwrap_level - 1>(
                    op,
                    first_range[idx],
                    rest_ranges[idx]...
                );
            }
        }

        template<
            std::size_t unwrap_level = 1,
            typename ExecutionPolicy,
            std::ranges::random_access_range OutRange,
            std::copy_constructible PixelOp = DefaultPixelwiseSumOp<>,
            std::ranges::random_access_range FirstRange,
            std::ranges::random_access_range... RestRanges
        >
        requires (
            std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> and
            std::ranges::sized_range<OutRange> and
            std::ranges::sized_range<FirstRange> and
            (std::ranges::sized_range<RestRanges> and ...) and
            valid_pixelwise_op<
                unwrap_level,
                PixelOp,
                std::remove_cvref_t<std::ranges::range_value_t<FirstRange>>,
                std::remove_cvref_t<std::ranges::range_value_t<RestRanges>>...
            >
        )
        void pixelwise_transform_exec_policy_impl(
            ExecutionPolicy&& policy,
            OutRange& out_range,
            const PixelOp& op,
            const FirstRange& first_range,
            const RestRanges&... rest_ranges
        )
        {
            if constexpr (sizeof...(RestRanges) == 0)
            {
                std::transform(
                    std::forward<ExecutionPolicy>(policy),
                    std::ranges::cbegin(first_range),
                    std::ranges::cend(first_range),
                    std::ranges::begin(out_range),
                    [&op](const auto& px)
                    {
                        return recursive_transform<unwrap_level - 1>(op, px);
                    }
                );
            }
            else if constexpr (sizeof...(RestRanges) == 1)
            {
                const auto& second_range = (rest_ranges, ...);
                std::transform(
                    std::forward<ExecutionPolicy>(policy),
                    std::ranges::cbegin(first_range),
                    std::ranges::cend(first_range),
                    std::ranges::cbegin(second_range),
                    std::ranges::begin(out_range),
                    [&op](const auto& px1, const auto& px2)
                    {
                        return recursive_transform<unwrap_level - 1>(op, px1, px2);
                    }
                );
            }
            else if constexpr (std::ranges::contiguous_range<FirstRange>)
            {
                const auto* const base_ptr = std::ranges::data(first_range);
                std::transform(
                    std::forward<ExecutionPolicy>(policy),
                    std::ranges::cbegin(first_range),
                    std::ranges::cend(first_range),
                    std::ranges::begin(out_range),
                    [&op, base_ptr, &rest_ranges...](const auto& first_elem)
                    {
                        const auto idx =
                            static_cast<std::size_t>(&first_elem - base_ptr);
                        return recursive_transform<unwrap_level - 1>(
                            op,
                            first_elem,
                            rest_ranges[idx]...
                        );
                    }
                );
            }
            else
            {
                pixelwise_transform_omp_impl<unwrap_level>(
                    out_range,
                    op,
                    first_range,
                    rest_ranges...
                );
            }
        }
    }

    //  pixelwise_transform template function implementation
    template<std::size_t unwrap_level = 1, class FirstImg, class... RestImgs>
    requires (is_Image<FirstImg>::value && (is_Image<RestImgs>::value && ...))
    constexpr static auto pixelwise_transform(std::copy_constructible auto op, const FirstImg& first, const RestImgs&... rest)
    requires (
        (!std::is_execution_policy_v<std::remove_cvref_t<decltype(op)>>) &&
        detail::valid_pixelwise_op<
            unwrap_level,
            std::remove_cvref_t<decltype(op)>,
            extract_image_element_t<FirstImg>,
            extract_image_element_t<RestImgs>...> &&
        std::semiregular<
            recursive_variadic_invoke_result_t<
                unwrap_level - 1,
                std::remove_cvref_t<decltype(op)>,
                extract_image_element_t<FirstImg>,
                extract_image_element_t<RestImgs>...>>
    )
    {
        auto transformed_data = recursive_transform<unwrap_level>(
                op,
                first.getImageData(),
                rest.getImageData()...);
        auto output = Image<recursive_unwrap_type_t<unwrap_level, decltype(transformed_data)>>(
            transformed_data,
            first.getSize());
        return output;
    }

    //  pixelwise_transform template function implementation (1..N Images with Execution Policy)
    template<std::size_t unwrap_level = 1, class ExPo, class FirstImg, class... RestImgs>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExPo>> &&
             is_Image<FirstImg>::value &&
             (is_Image<RestImgs>::value && ...))
    constexpr static auto pixelwise_transform(ExPo&& execution_policy, std::copy_constructible auto op, const FirstImg& first, const RestImgs&... rest)
    requires detail::valid_pixelwise_op<
        unwrap_level,
        std::remove_cvref_t<decltype(op)>,
        extract_image_element_t<FirstImg>,
        extract_image_element_t<RestImgs>...>
    {
        check_size_same(first, rest...);
        if (std::is_constant_evaluated())
        {
            return pixelwise_transform<unwrap_level>(op, first, rest...);
        }

        using SeqResultT = decltype(pixelwise_transform<unwrap_level>(op, first, rest...));
        using OutElemT = extract_image_element_t<SeqResultT>;

        if constexpr (sizeof...(RestImgs) == 0 && unwrap_level != 1)
        {
            auto transformed_data = recursive_transform<unwrap_level>(
                std::forward<ExPo>(execution_policy),
                op,
                first.getImageData()
            );
            return Image<OutElemT>(std::move(transformed_data), first.getSize());
        }
        else if constexpr (std::same_as<OutElemT, bool> ||
                           std::same_as<extract_image_element_t<FirstImg>, bool> ||
                           (std::same_as<extract_image_element_t<RestImgs>, bool> || ...))
        {
            return pixelwise_transform<unwrap_level>(op, first, rest...);
        }
        else
        {
            std::vector<OutElemT> out_data(first.count());
            detail::pixelwise_transform_exec_policy_impl<unwrap_level>(
                std::forward<ExPo>(execution_policy),
                out_data,
                op,
                first.getImageData(),
                rest.getImageData()...
            );
            return Image<OutElemT>(std::move(out_data), first.getSize());
        }
    }

    //  rgb2hsv template function implementation
    template<typename ElementT, typename OutputT = HSV>
    requires (std::same_as<ElementT, RGB> || std::same_as<ElementT, RGB_DOUBLE>)
    constexpr static auto rgb2hsv(const Image<ElementT>& input)
    {
        return pixelwise_transform([](ElementT input) { return rgb2hsv(input); }, input);
    }

    //  rgb2hsv template function implementation
    template<class ExPo, typename ElementT, typename OutputT = HSV>
    requires (std::same_as<ElementT, RGB> || std::same_as<ElementT, RGB_DOUBLE>) && 
    (std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr static auto rgb2hsv(ExPo&& execution_policy, const Image<ElementT>& input)
    {
        return pixelwise_transform(std::forward<ExPo>(execution_policy), [](ElementT input) { return rgb2hsv(input); }, input);
    }

    //  hsv2rgb template function implementation
    template<typename OutputT = RGB>
    constexpr static auto hsv2rgb(const Image<HSV>& input)
    {
        return pixelwise_transform([](HSV input) { return hsv2rgb(input); }, input);
    }

    //  hsv2rgb template function implementation
    template<class ExPo>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr static auto hsv2rgb(ExPo&& execution_policy, const Image<HSV>& input)
    {
        return pixelwise_transform(std::forward<ExPo>(execution_policy), [](HSV input) { return hsv2rgb(input); }, input);
    }

    //  concat_horizontal template function implementation
    template<typename ElementT>
    constexpr static auto concat_horizontal(const Image<ElementT>& input1, const Image<ElementT>& input2)
    {
        check_height_same(input1, input2);
        Image<ElementT> output(input1.getWidth() + input2.getWidth(), input1.getHeight());
        for (std::size_t y = 0; y < input1.getHeight(); ++y)
        {
            for (std::size_t x = 0; x < input1.getWidth(); ++x)
            {
                output.at(x, y) = input1.at(x, y);
            }
        }
        for (std::size_t y = 0; y < input2.getHeight(); ++y)
        {
            for (std::size_t x = 0; x < input2.getWidth(); ++x)
            {
                output.at(input1.getWidth() + x, y) = input2.at(x, y);
            }
        }
        return output;
    }

    //  concat_horizontal template function implementation
    template<typename RangeT>
    requires(std::ranges::random_access_range<RangeT> &&
             is_Image<std::ranges::range_value_t<RangeT>>::value)
    constexpr static auto concat_horizontal(const RangeT& input)
    {
        //return recursive_reduce(input, Image<ElementT>(0, input[0].getHeight()), [](Image<ElementT> element1, Image<ElementT> element2) { return concat_horizontal(element1, element2); });
        auto output = input[0];
        for (std::size_t i = 1; i < input.size(); i++)
        {
            output = concat_horizontal(output, input[i]);
        }
        return output;
    }

    template<typename ElementT>
    constexpr static auto concat_vertical(const Image<ElementT>& input1, const Image<ElementT>& input2)
    {
        check_width_same(input1, input2);
        Image<ElementT> output(input1.getWidth(), input1.getHeight() + input2.getHeight());
        for (std::size_t y = 0; y < input1.getHeight(); ++y)
        {
            for (std::size_t x = 0; x < input1.getWidth(); ++x)
            {
                output.at(x, y) = input1.at(x, y);
            }
        }
        for (std::size_t y = 0; y < input2.getHeight(); ++y)
        {
            for (std::size_t x = 0; x < input2.getWidth(); ++x)
            {
                output.at(x, input1.getHeight() + y) = input2.at(x, y);
            }
        }
        return output;
    }

    //  concat_vertical template function implementation
    template<typename RangeT>
    requires(std::ranges::random_access_range<RangeT> &&
             is_Image<std::ranges::range_value_t<RangeT>>::value)
    constexpr static auto concat_vertical(const RangeT& input)
    {
        auto output = input[0];
        for (std::size_t i = 1; i < input.size(); i++)
        {
            output = concat_vertical(output, input[i]);
        }
        return output;
    }

    template<typename ElementT>
    constexpr static auto concat(const std::vector<std::vector<Image<ElementT>>>& input)
    {
        auto result1 = recursive_transform<1>(
            //std::execution::par,
            [](std::vector<Image<ElementT>> input) { return concat_horizontal(input); },
            input);
        return concat_vertical(result1);
    }

    //  normalDistribution1D template function implementation
    template<typename T = double>
    constexpr static auto normalDistribution1D(const T x, const T standard_deviation)
    {
        return std::exp(-x * x / (2 * standard_deviation * standard_deviation));
    }

    //  normalDistribution1D template function implementation
    template<typename T1, typename T2 = double>
    requires (std::floating_point<T1> || std::integral<T1>)
    constexpr static auto normalDistribution1D(const T1 x, const T2 standard_deviation)
    {
        return std::exp(-static_cast<T2>(x) * static_cast<T2>(x) / (2 * standard_deviation * standard_deviation));
    }

    //  normalDistribution1D template function implementation
    template<typename T = double>
    requires (std::floating_point<T> || std::integral<T>)
    constexpr static auto normalDistribution1D(const std::complex<T>& x, const std::complex<T>& standard_deviation)
    {
        return std::exp(-x * x / (std::complex{ static_cast<T>(2) , static_cast<T>(0) } *standard_deviation * standard_deviation));
    }

    //  generalizedNormalDistribution template function implementation
    //  https://en.wikipedia.org/wiki/Generalized_normal_distribution
    template<typename T = double>
    requires (std::floating_point<T>)
    constexpr static auto generalizedNormalDistribution(const std::complex<T>& x, const std::complex<T>& standard_deviation, const T pow)
    {
        const T two{ 2.0 };
        
        return std::exp(-std::pow(x, pow) / (two * std::pow(standard_deviation, pow)));
    }

    //  normalDistribution2D template function implementation
    template<typename T = double>
    constexpr static auto normalDistribution2D(const T xlocation, const T ylocation, const T standard_deviation)
    {
        return std::exp(-(xlocation * xlocation + ylocation * ylocation) / (2 * standard_deviation * standard_deviation)) / (2 * std::numbers::pi * standard_deviation * standard_deviation);
    }

    //  normalize template function implementation
    template<class ElementT = double>
    requires (std::floating_point<ElementT> || 
        requires {
            typename ElementT::value_type;
            requires std::floating_point<typename ElementT::value_type>;
        }) and (std::totally_ordered<ElementT>)
    constexpr static auto normalize(const Image<ElementT>& input)
    {
        auto max_value = max(input);
        auto min_value = min(input);
        Image<ElementT> min_value_plane = input;
        min_value_plane.setAllValue(min_value);
        Image<ElementT> max_value_plane = input;
        max_value_plane.setAllValue(max_value);
        auto difference_value_plane = subtract(max_value_plane, min_value_plane);
        return divides(subtract(input, min_value_plane), difference_value_plane);
    }

    /**
     * resize_nearest_neighbor template function implementation
     * @brief Resizes an image to the specified dimensions using nearest-neighbor sampling.
     * @tparam ElementT The pixel element type of the image.
     * @param image The input image.
     * @param new_width The target width.
     * @param new_height The target height.
     * @return A new image with the specified dimensions.
     */
    template<typename ElementT>
    [[nodiscard]] Image<ElementT> resize_nearest_neighbor(const Image<ElementT>& image, const std::size_t new_width, const std::size_t new_height)
    {
        const std::size_t old_width = image.getWidth();
        const std::size_t old_height = image.getHeight();

        Image<ElementT> resized_image(new_width, new_height);

        const double x_ratio = static_cast<double>(old_width) / static_cast<double>(new_width);
        const double y_ratio = static_cast<double>(old_height) / static_cast<double>(new_height);

        #pragma omp parallel for schedule(static)
        for (std::size_t y = 0; y < new_height; ++y)
        {
            for (std::size_t x = 0; x < new_width; ++x)
            {
                const std::size_t source_x = static_cast<std::size_t>(x * x_ratio);
                const std::size_t source_y = static_cast<std::size_t>(y * y_ratio);
                resized_image.at_without_boundary_check(x, y) = image.at_without_boundary_check(source_x, source_y);
            }
        }
        return resized_image;
    }

    //  cubic_interpolate template function implementation
    template<class InputT1, class InputT2>
    constexpr static auto cubic_interpolate(const InputT1 v0, const InputT1 v1, const InputT1 v2, const InputT1 v3, const InputT2 frac)
    {
        auto A = (v3-v2)-(v0-v1);
        auto B = (v0-v1)-A;
        auto C = v2-v0;
        auto D = v1;

        using DecayedT1 = std::remove_cvref_t<InputT1>;

        if constexpr (is_complex_data_v<DecayedT1>)
        {
            using ScalarT = typename DecayedT1::value_type;
            const auto f = static_cast<ScalarT>(frac);
            return D + f * (C + f * (B + f * A));
        }
        else if constexpr (std::is_arithmetic_v<DecayedT1>)
        {
            const auto f = static_cast<DecayedT1>(frac);
            return D + f * (C + f * (B + f * A));
        }
        else
        {
            return D + frac * (C + frac * (B + frac * A));
        }
    }

    //  bicubicPolate template function implementation
    template<class InputT = float, class ElementT>
    constexpr static auto bicubicPolate(const ElementT* const ndata, const InputT fracx, const InputT fracy)
    {
        auto x1 = cubic_interpolate( ndata[0], ndata[1], ndata[2], ndata[3], fracx );
        auto x2 = cubic_interpolate( ndata[4], ndata[5], ndata[6], ndata[7], fracx );
        auto x3 = cubic_interpolate( ndata[8], ndata[9], ndata[10], ndata[11], fracx );
        auto x4 = cubic_interpolate( ndata[12], ndata[13], ndata[14], ndata[15], fracx );

        auto interpolated_val = cubic_interpolate(x1, x2, x3, x4, fracy);

        if constexpr (is_complex_data_v<ElementT>)
        {
            return static_cast<ElementT>(interpolated_val);
        }
        else
        {
            return static_cast<ElementT>(std::clamp(
                static_cast<InputT>(interpolated_val),
                static_cast<InputT>(std::numeric_limits<ElementT>::lowest()),
                static_cast<InputT>(std::numeric_limits<ElementT>::max())
            ));
        }
    }

    //  copyResizeBicubic template function implementation
    template<class FloatingType = float, arithmetic ElementT>
    static Image<ElementT> copyResizeBicubic(const Image<ElementT>& image, const std::size_t width, const std::size_t height)
    {
        Image<ElementT> output(width, height);
        //  get used to the C++ way of casting
        const auto ratiox = static_cast<FloatingType>(image.getWidth()) / static_cast<FloatingType>(width);
        const auto ratioy = static_cast<FloatingType>(image.getHeight()) / static_cast<FloatingType>(height);
        #pragma omp parallel for collapse(2)
        for (std::size_t y = 0; y < height; ++y)
        {
            for (std::size_t x = 0; x < width; ++x)
            {
                const FloatingType xMappingToOrigin = static_cast<FloatingType>(x) * ratiox;
                const FloatingType yMappingToOrigin = static_cast<FloatingType>(y) * ratioy;
                const FloatingType xMappingToOriginFloor = std::floor(xMappingToOrigin);
                const FloatingType yMappingToOriginFloor = std::floor(yMappingToOrigin);
                const FloatingType xMappingToOriginFrac = xMappingToOrigin - xMappingToOriginFloor;
                const FloatingType yMappingToOriginFrac = yMappingToOrigin - yMappingToOriginFloor;
                
                ElementT ndata[4 * 4];
                for (int ndatay = -1; ndatay <= 2; ++ndatay)
                {
                    for (int ndatax = -1; ndatax <= 2; ++ndatax)
                    {
                        ndata[(ndatay + 1) * 4 + (ndatax + 1)] = image.at(
                            static_cast<std::size_t>(std::clamp(xMappingToOriginFloor + ndatax, static_cast<FloatingType>(0), static_cast<FloatingType>(image.getWidth()) - static_cast<FloatingType>(1))),
                            static_cast<std::size_t>(std::clamp(yMappingToOriginFloor + ndatay, static_cast<FloatingType>(0), static_cast<FloatingType>(image.getHeight()) - static_cast<FloatingType>(1))));
                    }
                    
                }
                output.at(x, y) = bicubicPolate(ndata, xMappingToOriginFrac, yMappingToOriginFrac);
            }
        }
        return output;
    }

    //  copyResizeBicubic template function implementation for color image
    template<class FloatingType = double, class ElementT>
    requires (std::same_as<ElementT, RGB> || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>) || is_MultiChannel<ElementT>::value)
    constexpr Image<ElementT> copyResizeBicubic(
        const Image<ElementT>& image,
        const std::size_t width,
        const std::size_t height)
    {
        return apply_each(image, [&](auto&& each_plane)
        {
            return copyResizeBicubic<FloatingType>(each_plane, width, height);
        });
    }

    //  lanczos_kernel template function implementation
    // Lanczos kernel implementation
    // a: The kernel size parameter (e.g., 2 or 3)
    // x: The input value
    template<image_element_standard_floating_point_type T>
    constexpr T lanczos_kernel(const T x, const int a)
    {
        // Check if x is very close to zero using the type-safe epsilon
        if (std::abs(x) < std::numeric_limits<T>::epsilon())
        {
            return T(1.0);
        }
        if (std::abs(x) < static_cast<T>(a))
        {
            // For maximum precision, use long double for intermediate calculations
            const long double pi_x = std::numbers::pi_v<long double> * static_cast<long double>(x);
            return static_cast<T>((a * std::sin(pi_x) * std::sin(pi_x / a)) / (pi_x * pi_x));
        }
        return T(0.0);
    }

    // lanczos_resample template function implementation
    // Lanczos resampling function for 2D images
    // input_image: The original image to be resampled
    // new_width: The target width of the resampled image
    // new_height: The target height of the resampled image
    // a: The Lanczos kernel size parameter (default is 3 for high quality)
    template<arithmetic ElementT>
    constexpr Image<ElementT> lanczos_resample(
        const Image<ElementT>& input_image,
        const std::size_t new_width,
        const std::size_t new_height,
        const int a = 3
    )
    {
        if (input_image.getDimensionality() != 2)
        {
            throw std::runtime_error("Lanczos resampling is implemented for 2D images only.");
        }

        // 1. Dynamically deduce the underlying scalar precision to safely interface with integers and complex numbers
        using RawScalarT = get_scalar_type_t<ElementT>;
        using ScalarT = std::conditional_t<std::is_floating_point_v<RawScalarT>, RawScalarT, double>;
        using ComputeT = std::conditional_t<is_complex_data_v<ElementT>, std::complex<ScalarT>, ScalarT>;

        const std::size_t old_width = input_image.getWidth();
        const std::size_t old_height = input_image.getHeight();

        Image<ElementT> output_image(new_width, new_height);

        const ScalarT x_ratio = static_cast<ScalarT>(old_width) / static_cast<ScalarT>(new_width);
        const ScalarT y_ratio = static_cast<ScalarT>(old_height) / static_cast<ScalarT>(new_height);

        // Process each pixel in the new image
        for (std::size_t y_new = 0; y_new < new_height; ++y_new)
        {
            for (std::size_t x_new = 0; x_new < new_width; ++x_new)
            {
                // Map the new pixel coordinates back to the old image coordinates
                const ScalarT x_old = (static_cast<ScalarT>(x_new) + static_cast<ScalarT>(0.5)) * x_ratio - static_cast<ScalarT>(0.5);
                const ScalarT y_old = (static_cast<ScalarT>(y_new) + static_cast<ScalarT>(0.5)) * y_ratio - static_cast<ScalarT>(0.5);

                ComputeT pixel_value{}; // Initialize with zero dynamically typed for robust precision
                ScalarT total_weight = static_cast<ScalarT>(0.0);

                // Determine the range of pixels in the old image that contribute to the new pixel
                const int x_min = static_cast<int>(std::floor(x_old)) - a + 1;
                const int x_max = static_cast<int>(std::floor(x_old)) + a;
                const int y_min = static_cast<int>(std::floor(y_old)) - a + 1;
                const int y_max = static_cast<int>(std::floor(y_old)) + a;

                // Iterate over the contributing pixels
                for (int j = y_min; j <= y_max; ++j)
                {
                    for (int i = x_min; i <= x_max; ++i)
                    {
                        // Clamp coordinates to be within the bounds of the old image
                        const int clamped_i = std::clamp(i, 0, static_cast<int>(old_width) - 1);
                        const int clamped_j = std::clamp(j, 0, static_cast<int>(old_height) - 1);

                        // Calculate the weight using the Lanczos kernel
                        const ScalarT weight_x = lanczos_kernel(x_old - static_cast<ScalarT>(i), a);
                        const ScalarT weight_y = lanczos_kernel(y_old - static_cast<ScalarT>(j), a);
                        const ScalarT weight = weight_x * weight_y;

                        if (weight != static_cast<ScalarT>(0.0))
                        {
                            // Safely applying weight multiplier strictly maintaining scalar alignment
                            pixel_value += static_cast<ComputeT>(input_image.at(clamped_i, clamped_j)) * weight;
                            total_weight += weight;
                        }
                    }
                }

                // Normalize the pixel value
                if (total_weight != static_cast<ScalarT>(0.0))
                {
                    const ComputeT normalized_val = pixel_value / total_weight;
                
                    if constexpr (is_complex_data_v<ElementT>)
                    {
                        output_image.at(x_new, y_new) = static_cast<ElementT>(normalized_val);
                    }
                    else if constexpr (std::same_as<std::remove_cvref_t<ElementT>, bool>)
                    {
                        output_image.at(x_new, y_new) = normalized_val >= static_cast<ComputeT>(0.5);
                    }
                    else
                    {
                        output_image.at(x_new, y_new) = static_cast<ElementT>(std::clamp(
                            normalized_val,
                            static_cast<ComputeT>(std::numeric_limits<ElementT>::lowest()),
                            static_cast<ComputeT>(std::numeric_limits<ElementT>::max())
                        ));
                    }
                }
            }
        }

        return output_image;
    }

    // lanczos_resample template function implementation
    // Lanczos resampling function for 2D images
    // ExecutionPolicy: The execution policy (e.g., std::execution::seq, std::execution::par)
    // input_image: The original image to be resampled
    // new_width: The target width of the resampled image
    // new_height: The target height of the resampled image
    // a: The Lanczos kernel size parameter (default is 3 for high quality)
    template<class ExecutionPolicy, arithmetic ElementT>
    requires std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>
    auto lanczos_resample(ExecutionPolicy&& policy, const Image<ElementT>& input_image, const std::size_t new_width, const std::size_t new_height, const int a = 3)
    {
        if (input_image.getDimensionality() != 2)
        {
            throw std::runtime_error("Lanczos resampling is implemented for 2D images only.");
        }

        // 1. Dynamically deduce the underlying scalar precision to safely interface with integers and complex numbers
        using RawScalarT = get_scalar_type_t<ElementT>;
        using ScalarT = std::conditional_t<std::is_floating_point_v<RawScalarT>, RawScalarT, double>;
        using ComputeT = std::conditional_t<is_complex_data_v<ElementT>, std::complex<ScalarT>, ScalarT>;

        const std::size_t old_width = input_image.getWidth();
        const std::size_t old_height = input_image.getHeight();

        Image<ElementT> output_image(new_width, new_height);

        const ScalarT x_ratio = static_cast<ScalarT>(old_width) / static_cast<ScalarT>(new_width);
        const ScalarT y_ratio = static_cast<ScalarT>(old_height) / static_cast<ScalarT>(new_height);

        // Create a view of indices from 0 to (total pixels - 1)
        auto indices = std::views::iota(std::size_t{0}, new_width * new_height);

        // Process each pixel in the new image using the provided C++ execution policy
        std::for_each(
            std::forward<ExecutionPolicy>(policy),
            std::ranges::begin(indices),
            std::ranges::end(indices),
            [&](const std::size_t idx)
            {
                const std::size_t y_new = idx / new_width;
                const std::size_t x_new = idx % new_width;
    
                // Map the new pixel coordinates back to the old image coordinates
                const ScalarT x_old = (static_cast<ScalarT>(x_new) + static_cast<ScalarT>(0.5)) * x_ratio - static_cast<ScalarT>(0.5);
                const ScalarT y_old = (static_cast<ScalarT>(y_new) + static_cast<ScalarT>(0.5)) * y_ratio - static_cast<ScalarT>(0.5);

                ComputeT pixel_value{}; // Initialize with zero dynamically typed for robust precision
                ScalarT total_weight = static_cast<ScalarT>(0.0);

                // Determine the range of pixels in the old image that contribute to the new pixel
                const int x_min = static_cast<int>(std::floor(x_old)) - a + 1;
                const int x_max = static_cast<int>(std::floor(x_old)) + a;
                const int y_min = static_cast<int>(std::floor(y_old)) - a + 1;
                const int y_max = static_cast<int>(std::floor(y_old)) + a;

                // Iterate over the contributing pixels
                for (int j = y_min; j <= y_max; ++j)
                {
                    for (int i = x_min; i <= x_max; ++i)
                    {
                        // Clamp coordinates to be within the bounds of the old image
                        const int clamped_i = std::clamp(i, 0, static_cast<int>(old_width) - 1);
                        const int clamped_j = std::clamp(j, 0, static_cast<int>(old_height) - 1);

                        // Calculate the weight using the Lanczos kernel
                        const ScalarT weight_x = lanczos_kernel(x_old - static_cast<ScalarT>(i), a);
                        const ScalarT weight_y = lanczos_kernel(y_old - static_cast<ScalarT>(j), a);
                        const ScalarT weight = weight_x * weight_y;

                        if (weight != static_cast<ScalarT>(0.0))
                        {
                            // Safely applying weight multiplier strictly maintaining scalar alignment
                            pixel_value += static_cast<ComputeT>(input_image.at(clamped_i, clamped_j)) * weight;
                            total_weight += weight;
                        }
                    }
                }
    
                // Normalize the pixel value
                if (total_weight != static_cast<ScalarT>(0.0))
                {
                    const ComputeT normalized_val = pixel_value / total_weight;
                
                    if constexpr (is_complex_data_v<ElementT>)
                    {
                        output_image.at(x_new, y_new) = static_cast<ElementT>(normalized_val);
                    }
                    else if constexpr (std::same_as<std::remove_cvref_t<ElementT>, bool>)
                    {
                        output_image.at(x_new, y_new) = normalized_val >= static_cast<ComputeT>(0.5);
                    }
                    else
                    {
                        output_image.at(x_new, y_new) = static_cast<ElementT>(std::clamp(
                            normalized_val,
                            static_cast<ComputeT>(std::numeric_limits<ElementT>::lowest()),
                            static_cast<ComputeT>(std::numeric_limits<ElementT>::max())
                        ));
                    }
                }
            }
        );

        return output_image;
    }

    //  lanczos_resample template function implementation with execution policy
    template<class ExecutionPolicy, typename ElementT>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> and
            ((std::same_as<ElementT, RGB>) ||
             (std::same_as<ElementT, RGB_DOUBLE>) ||
             (std::same_as<ElementT, HSV>) ||
             is_MultiChannel<ElementT>::value))
    constexpr static auto lanczos_resample(
        ExecutionPolicy&& policy,
        const Image<ElementT>& input_image,
        const std::size_t new_width,
        const std::size_t new_height,
        const int a = 3)
    {
        return apply_each(input_image, [&](auto&& each_plane)
        {
            // Simply forward each plane natively! The underlying single-plane
            // overload is now fortified to safely elevate to double precision
            // implicitly and clamp back down precisely to the original element type.
            return lanczos_resample(
                std::forward<ExecutionPolicy>(policy),
                each_plane,
                new_width,
                new_height,
                a);
        });
    }

    //  lanczos_resample template function implementation
    template<typename ElementT>
    requires((std::same_as<ElementT, RGB>) ||
             (std::same_as<ElementT, RGB_DOUBLE>) ||
             (std::same_as<ElementT, HSV>) ||
             is_MultiChannel<ElementT>::value)
    constexpr static auto lanczos_resample(
        const Image<ElementT>& input_image,
        const std::size_t new_width,
        const std::size_t new_height,
        const int a = 3)
    {
        return apply_each(input_image, [&](auto&& each_plane)
        {
            // Simply forward each plane natively! The underlying single-plane
            // overload is now fortified to safely elevate to double precision
            // implicitly and clamp back down precisely to the original element type.
            return lanczos_resample(
                each_plane,
                new_width,
                new_height,
                a);
        });
    }

    //  default_lanczos_resample struct implementation
    template<class ElementT, typename SizeT = std::size_t>
    struct default_lanczos_resample
    {
        constexpr auto operator()(
            const Image<ElementT>& input_image,
            const SizeT new_width,
            const SizeT new_height,
            const int a = 3
            ) const
        {
            return lanczos_resample(input_image, new_width, new_height, a);
        }
    };

    //  gaussianFigure1D template function implementation
    template<class InputT>
    constexpr static Image<InputT> gaussianFigure1D(
        const std::size_t size,
        const std::size_t center,
        const InputT standard_deviation,
        const bool normalize = false
    )
    {
        Image<InputT> row_vector(size, std::size_t{1});
        InputT sum_value{};
        for (std::size_t x = 0; x < size; ++x)
        {
            auto val = normalDistribution1D(static_cast<InputT>(x) - static_cast<InputT>(center), standard_deviation);
            row_vector.at(x, static_cast<std::size_t>(0)) = val;
            sum_value += val;
        }
        // Normalize if requested
        if (normalize)
        {
            row_vector = divides(row_vector, sum_value);
        }
        return row_vector;
    }

    //  gaussianFigure2D template function implementation
    //  multiple standard deviations
    template<class InputT>
    constexpr static Image<InputT> gaussianFigure2D(
        const std::size_t xsize, const std::size_t ysize, 
        const std::size_t centerx, const std::size_t centery,
        const InputT standard_deviation_x, const InputT standard_deviation_y,
        const bool normalize = false)
    {
        auto output = Image<InputT>(xsize, ysize);
        InputT sum_value{};
        auto row_vector_x = gaussianFigure1D(xsize, centerx, standard_deviation_x);

        auto row_vector_y = gaussianFigure1D(ysize, centery, standard_deviation_y);
        
        for (std::size_t y = 0; y < ysize; ++y)
        {
            for (std::size_t x = 0; x < xsize; ++x)
            {
                auto val = row_vector_x.at(x, static_cast<std::size_t>(0)) * row_vector_y.at(y, static_cast<std::size_t>(0));
                output.at(x, y) = val;
                sum_value += val;
            }
        }
        if (normalize)
        {
            output = divides(output, sum_value);
        }
        return output;
    }

    //  gaussianFigure2D Template Function Implementation
    //  General two-dimensional elliptical Gaussian
    //  https://fabiandablander.com/statistics/Two-Properties.html
    template<class InputT = double>
    static auto gaussianFigure2D(
        const std::size_t xsize, const std::size_t ysize,
        const std::size_t centerx, const std::size_t centery,
        const InputT sigma1_2, const InputT sigma2_2,
        const InputT rho, const InputT normalize_factor_input = 1.0)
    {
        Image<InputT> output(xsize, ysize);
        auto sigma1 = std::sqrt(sigma1_2);
        auto sigma2 = std::sqrt(sigma2_2);
        auto normalize_factor =
            normalize_factor_input / (static_cast<InputT>(2.0) * std::numbers::pi_v<InputT> * sigma1 * sigma2 * std::sqrt(static_cast<InputT>(1.0) - std::pow(rho, static_cast<InputT>(2.0))));

        auto exp_para = static_cast<InputT>(-1.0) / (static_cast<InputT>(2.0) * sigma1_2 * sigma2_2 * (static_cast<InputT>(1.0) - std::pow(rho, static_cast<InputT>(2.0))));
        #pragma omp parallel for
        for (std::size_t y = 0; y < ysize; ++y)
        {
            auto x2 = static_cast<InputT>(y) - static_cast<InputT>(centery);
            auto x2_2 = x2 * x2;
            for (std::size_t x = 0; x < xsize; ++x)
            {
                auto x1 = static_cast<InputT>(x) - static_cast<InputT>(centerx);
                auto x1_2 = x1 * x1;
                output.at(x, y) = normalize_factor*
                    std::exp(
                        exp_para * (
                            sigma2_2 * x1_2 - 
                            (static_cast<InputT>(2) * rho * sigma1 * sigma2 * x1 * x2) +
                            sigma1_2 * x2_2
                            )
                        );
            }
        }
        return output;
    }

    //  gaussianFigure2D Template Function Implementation (with Execution Policy)
    //  General two-dimensional elliptical Gaussian
    //  https://fabiandablander.com/statistics/Two-Properties.html
    template<class ExPo, class InputT = double>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr static auto gaussianFigure2D(
        ExPo&& execution_policy,
        const std::size_t xsize, const std::size_t ysize,
        const std::size_t centerx, const std::size_t centery,
        const InputT sigma1_2, const InputT sigma2_2,
        const InputT rho, const InputT normalize_factor_input = 1.0)
    {
        Image<InputT> output(xsize, ysize);
        auto sigma1 = std::sqrt(sigma1_2);
        auto sigma2 = std::sqrt(sigma2_2);
        auto normalize_factor =
            normalize_factor_input / (static_cast<InputT>(2.0) * std::numbers::pi_v<InputT> * sigma1 * sigma2 * std::sqrt(static_cast<InputT>(1.0) - std::pow(rho, static_cast<InputT>(2.0))));

        auto exp_para = static_cast<InputT>(-1.0) / (static_cast<InputT>(2.0) * sigma1_2 * sigma2_2 * (static_cast<InputT>(1.0) - std::pow(rho, static_cast<InputT>(2.0))));
        auto indices = std::views::iota(std::size_t{ 0 }, ysize);
        std::for_each(
            std::forward<ExPo>(execution_policy),
            std::ranges::begin(indices),
            std::ranges::end(indices),
            [&](const std::size_t y) {
                auto x2 = static_cast<InputT>(y) - static_cast<InputT>(centery);
                auto x2_2 = x2 * x2;
                for (std::size_t x = 0; x < xsize; ++x)
                {
                    auto x1 = static_cast<InputT>(x) - static_cast<InputT>(centerx);
                    auto x1_2 = x1 * x1;
                    output.at(x, y) = normalize_factor *
                        std::exp(
                            exp_para * (
                                sigma2_2 * x1_2 -
                                (static_cast<InputT>(2) * rho * sigma1 * sigma2 * x1 * x2) +
                                sigma1_2 * x2_2
                                )
                        );
                }
            }
        );
        return output;
    }

    //  gaussianFigure2D Template Function Implementation
    //  single standard deviation
    template<class InputT>
    constexpr static Image<InputT> gaussianFigure2D(
        const std::size_t xsize, const std::size_t ysize,
        const std::size_t centerx, const std::size_t centery,
        const InputT standard_deviation)
    {
        return gaussianFigure2D(xsize, ysize, centerx, centery, standard_deviation, standard_deviation);
    }

    //  gaussianFigure3D Template Function Implementation
    //  multiple standard deviations
    template<class InputT>
    requires(std::floating_point<InputT> || std::integral<InputT>)
    constexpr static auto gaussianFigure3D(
        const std::size_t xsize, const std::size_t ysize, const std::size_t zsize,
        const std::size_t centerx, const std::size_t centery, const std::size_t centerz,
        const InputT standard_deviation_x, const InputT standard_deviation_y, const InputT standard_deviation_z)
    {
        Image<InputT> output(xsize, ysize, zsize);
        auto gaussian_image2d = gaussianFigure2D(xsize, ysize, centerx, centery, standard_deviation_x, standard_deviation_y);
        for (std::size_t z = 0; z < zsize; ++z)
        {
            auto each_plane = gaussian_image2d *
                normalDistribution1D(static_cast<InputT>(z) - static_cast<InputT>(centerz), standard_deviation_z);
            for (std::size_t y = 0; y < ysize; ++y)
            {
                for (std::size_t x = 0; x < xsize; ++x)
                {
                    output.at_without_boundary_check(x, y, z) = each_plane.at_without_boundary_check(x, y);
                }
            }
        }
        return output;
    }

    //  Concept to constrain the parameter type securely
    template <typename T, typename FloatingPointT>
    concept gaussian_parameter_model = requires(T param)
    {
        { T::num_params } -> std::convertible_to<std::size_t>;
        { param.amplitude } -> std::convertible_to<FloatingPointT>;
        { param.x0 } -> std::convertible_to<FloatingPointT>;
        { param.y0 } -> std::convertible_to<FloatingPointT>;
        { param.sigma_x } -> std::convertible_to<FloatingPointT>;
        { param.sigma_y } -> std::convertible_to<FloatingPointT>;
    } 
    and 
    (
        requires(T param) { { param.rho } -> std::convertible_to<FloatingPointT>; }
        or 
        requires(T param) { { param.theta } -> std::convertible_to<FloatingPointT>; }
    );

    //  GaussianParameters2D struct implementation
    template <std::floating_point FloatingPointT = double>
    struct GaussianParameters2D
    {
        static constexpr std::size_t num_params = 6;

        FloatingPointT amplitude;
        FloatingPointT x0;
        FloatingPointT y0;
        FloatingPointT sigma_x;
        FloatingPointT sigma_y;
        FloatingPointT rho;

        constexpr GaussianParameters2D operator+(const std::array<FloatingPointT, num_params>& delta) const
        {
            return GaussianParameters2D
            {
                amplitude + delta[0],
                x0 + delta[1],
                y0 + delta[2],
                std::max(static_cast<FloatingPointT>(1e-6), std::abs(sigma_x + delta[3])),
                std::max(static_cast<FloatingPointT>(1e-6), std::abs(sigma_y + delta[4])),
                std::max(static_cast<FloatingPointT>(-0.999), std::min(static_cast<FloatingPointT>(0.999), rho + delta[5]))
            };
        }

        friend std::ostream& operator<<(std::ostream& os, const GaussianParameters2D& params)
        {
            os << "{ amplitude: " << params.amplitude
               << ", x0: " << params.x0
               << ", y0: " << params.y0
               << ", sigma_x: " << params.sigma_x
               << ", sigma_y: " << params.sigma_y
               << ", rho: " << params.rho
               << " }";
            return os;
        }
    };

    //  SuperGaussianParameters2D struct implementation
    template <std::floating_point FloatingPointT = double>
    struct SuperGaussianParameters2D
    {
        static constexpr std::size_t num_params{ 7 };

        FloatingPointT amplitude;
        FloatingPointT x0;
        FloatingPointT y0;
        FloatingPointT sigma_x;
        FloatingPointT sigma_y;
        FloatingPointT rho;
        FloatingPointT P;

        friend std::ostream& operator<<(std::ostream& os, const SuperGaussianParameters2D& params)
        {
            os << "{ amplitude: " << params.amplitude
               << ", x0: " << params.x0
               << ", y0: " << params.y0
               << ", sigma_x: " << params.sigma_x
               << ", sigma_y: " << params.sigma_y
               << ", rho: " << params.rho
               << ", P: " << params.P
               << " }";
            return os;
        }

        constexpr SuperGaussianParameters2D operator+(const std::array<FloatingPointT, num_params>& delta) const
        {
            return SuperGaussianParameters2D
            {
                amplitude + delta[0],
                x0 + delta[1],
                y0 + delta[2],
                std::max(static_cast<FloatingPointT>(1e-6), std::abs(sigma_x + delta[3])),
                std::max(static_cast<FloatingPointT>(1e-6), std::abs(sigma_y + delta[4])),
                std::max(static_cast<FloatingPointT>(-0.999), std::min(static_cast<FloatingPointT>(0.999), rho + delta[5])),
                std::max(static_cast<FloatingPointT>(0), std::min(static_cast<FloatingPointT>(10.0), P + delta[6]))
            };
        }
    };

    //  AsymmetricSuperGaussianParameters2D struct implementation
    template <std::floating_point FloatingPointT = double>
    struct AsymmetricSuperGaussianParameters2D
    {
        static constexpr std::size_t num_params{ 8 };

        FloatingPointT amplitude;
        FloatingPointT x0;
        FloatingPointT y0;
        FloatingPointT sigma_x;
        FloatingPointT sigma_y;
        FloatingPointT theta;
        FloatingPointT P_x;
        FloatingPointT P_y;

        template<typename OStreamT = std::ostream>
        requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
        friend std::ostream& operator<<(OStreamT& os, const AsymmetricSuperGaussianParameters2D& params)
        {
            os << "{ amplitude: " << params.amplitude
               << ", x0: " << params.x0
               << ", y0: " << params.y0
               << ", sigma_x: " << params.sigma_x
               << ", sigma_y: " << params.sigma_y
               << ", theta: " << params.theta
               << ", P_x: " << params.P_x
               << ", P_y: " << params.P_y
               << " }";
            return os;
        }

        constexpr AsymmetricSuperGaussianParameters2D operator+(const std::array<FloatingPointT, num_params>& delta) const
        {
            return AsymmetricSuperGaussianParameters2D
            {
                amplitude + delta[0],
                x0 + delta[1],
                y0 + delta[2],
                std::max(static_cast<FloatingPointT>(1e-6), std::abs(sigma_x + delta[3])),
                std::max(static_cast<FloatingPointT>(1e-6), std::abs(sigma_y + delta[4])),
                std::max(-std::numbers::pi_v<FloatingPointT>, std::min(std::numbers::pi_v<FloatingPointT>, theta + delta[5])),
                std::max(static_cast<FloatingPointT>(0.1), std::min(static_cast<FloatingPointT>(10.0), P_x + delta[6])),
                std::max(static_cast<FloatingPointT>(0.1), std::min(static_cast<FloatingPointT>(10.0), P_y + delta[7]))
            };
        }
    };

    //  gaussianFigure2D Template Function Implementation (with Execution Policy, AsymmetricSuperGaussianParameters2D)
    //  General two-dimensional elliptical Gaussian
    //  https://fabiandablander.com/statistics/Two-Properties.html
    template<
        class ExPo, 
        class InputT = double, 
        typename ParaT = AsymmetricSuperGaussianParameters2D<InputT>
    >
    requires (
        std::is_execution_policy_v<std::remove_cvref_t<ExPo>> and 
        gaussian_parameter_model<ParaT, InputT>
    )
    constexpr static auto gaussianFigure2D(
        ExPo&& execution_policy,
        const std::size_t xsize, const std::size_t ysize,
        const ParaT params,
        const InputT normalize_factor_input = static_cast<InputT>(1.0)
    )
    {
        Image<InputT> output(xsize, ysize);
        
        const InputT sigma1_2{ params.sigma_x * params.sigma_x };
        const InputT sigma2_2{ params.sigma_y * params.sigma_y };
        
        InputT W{};
        InputT normalize_factor{};

        if constexpr (std::is_same_v<ParaT, AsymmetricSuperGaussianParameters2D<InputT>>)
        {
            W = static_cast<InputT>(1.0);
            normalize_factor = normalize_factor_input / (static_cast<InputT>(2.0) * std::numbers::pi_v<InputT> * params.sigma_x * params.sigma_y);
        }
        else
        {
            W = static_cast<InputT>(1.0) / (static_cast<InputT>(1.0) - params.rho * params.rho);
            normalize_factor = normalize_factor_input / (static_cast<InputT>(2.0) * std::numbers::pi_v<InputT> * params.sigma_x * params.sigma_y * std::sqrt(static_cast<InputT>(1.0) - params.rho * params.rho));
        }

        auto indices = std::views::iota(std::size_t{ 0 }, ysize);
        
        std::for_each(
            std::forward<ExPo>(execution_policy),
            std::ranges::begin(indices),
            std::ranges::end(indices),
            [&](const std::size_t y)
            {
                const InputT dy{ static_cast<InputT>(y) - params.y0 };
                const InputT dy_2{ dy * dy };
                
                for (std::size_t x{ 0 }; x < xsize; ++x)
                {
                    const InputT dx{ static_cast<InputT>(x) - params.x0 };
                    const InputT dx_2{ dx * dx };

                    InputT final_exponent_val{};

                    if constexpr (std::is_same_v<ParaT, AsymmetricSuperGaussianParameters2D<InputT>>)
                    {
                        const InputT cos_t{ std::cos(params.theta) };
                        const InputT sin_t{ std::sin(params.theta) };
                        
                        const InputT u{ dx * cos_t - dy * sin_t };
                        const InputT v{ dx * sin_t + dy * cos_t };

                        const InputT Z_u{ (u * u) / sigma1_2 };
                        const InputT Z_v{ (v * v) / sigma2_2 };
                        
                        const InputT safe_Z_u{ std::max(static_cast<InputT>(1e-12), Z_u) };
                        const InputT safe_Z_v{ std::max(static_cast<InputT>(1e-12), Z_v) };
                        
                        const InputT Z_pow_P_x{ std::pow(safe_Z_u, params.P_x) };
                        const InputT Z_pow_P_y{ std::pow(safe_Z_v, params.P_y) };
                        
                        const InputT Z_eq_asym{ Z_pow_P_x + Z_pow_P_y };
                        
                        final_exponent_val = static_cast<InputT>(-0.5) * Z_eq_asym;
                    }
                    else if constexpr (std::is_same_v<ParaT, SuperGaussianParameters2D<InputT>>)
                    {
                        const InputT Z_eq{ (dx_2 / sigma1_2) 
                                         - (static_cast<InputT>(2.0) * params.rho * dx * dy / (params.sigma_x * params.sigma_y)) 
                                         + (dy_2 / sigma2_2) };
                                         
                        const InputT safe_Z_eq{ std::max(static_cast<InputT>(1e-12), Z_eq) };
                        final_exponent_val = static_cast<InputT>(-0.5) * W * std::pow(safe_Z_eq, params.P);
                    }
                    else
                    {
                        const InputT Z_eq{ (dx_2 / sigma1_2) 
                                         - (static_cast<InputT>(2.0) * params.rho * dx * dy / (params.sigma_x * params.sigma_y)) 
                                         + (dy_2 / sigma2_2) };
                                         
                        final_exponent_val = static_cast<InputT>(-0.5) * W * Z_eq;
                    }

                    output.at(x, y) = normalize_factor * std::exp(final_exponent_val);
                }
            }
        );
        return output;
    }

    //  gaussianFigure2D Template Function Implementation (with AsymmetricSuperGaussianParameters2D)
    template<
        class InputT = double,
        typename ParaT = AsymmetricSuperGaussianParameters2D<InputT>
    >
    requires (gaussian_parameter_model<ParaT, InputT>)
    constexpr static auto gaussianFigure2D(
        const std::size_t xsize, const std::size_t ysize,
        const ParaT params,
        const InputT normalize_factor_input = static_cast<InputT>(1.0)
    )
    {
        return gaussianFigure2D(
            std::execution::seq,
            xsize,
            ysize,
            params,
            normalize_factor_input
        );
    }

    //  LMAccumulator struct implementation
    template <std::size_t NumParams, std::floating_point FloatingPointT = double, class ExPo = decltype(std::execution::seq)>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    struct LMAccumulator
    {
        static constexpr std::size_t num_params{ NumParams };

        std::remove_cvref_t<ExPo> execution_policy{};
        FloatingPointT sse{ 0.0 };
        std::array<std::array<FloatingPointT, num_params>, num_params> H{};
        std::array<FloatingPointT, num_params> g{};

        LMAccumulator operator+(const LMAccumulator& other) const
        {
            LMAccumulator res;
            res.execution_policy = execution_policy;
            res.sse = sse + other.sse;
            
            std::transform(
                execution_policy, 
                std::ranges::cbegin(g), std::ranges::cend(g), 
                std::ranges::cbegin(other.g), std::ranges::begin(res.g), 
                std::plus<>{}
            );
            
            for (std::size_t i{ 0 }; i < H.size(); ++i)
            {
                std::transform(
                    execution_policy, 
                    std::ranges::cbegin(H[i]), std::ranges::cend(H[i]), 
                    std::ranges::cbegin(other.H[i]), std::ranges::begin(res.H[i]), 
                    std::plus<>{}
                );
            }
            
            return res;
        }
    };

	//  UniversalLMMapper template struct implementation
    template <
        typename ElementT, 
        std::floating_point FloatingPointT = double, 
        typename ParaT = SuperGaussianParameters2D<FloatingPointT>
    >
    requires (gaussian_parameter_model<ParaT, FloatingPointT>)
    struct UniversalLMMapper
    {
        static constexpr std::size_t num_params{ ParaT::num_params };

        const TinyDIP::Image<ElementT>* image_ptr;
        ParaT parameters;

        FloatingPointT cos_t{ static_cast<FloatingPointT>(1.0) };
        FloatingPointT sin_t{ static_cast<FloatingPointT>(0.0) };

        UniversalLMMapper(const TinyDIP::Image<ElementT>* img, const ParaT& params_in)
            : image_ptr(img), parameters(params_in)
        {
            if constexpr (std::is_same_v<ParaT, AsymmetricSuperGaussianParameters2D<FloatingPointT>>)
            {
                cos_t = std::cos(parameters.theta);
                sin_t = std::sin(parameters.theta);
            }
        }

        constexpr LMAccumulator<num_params, FloatingPointT> operator()(const std::size_t idx) const
        {
            const std::size_t width{ image_ptr->getWidth() };
            const FloatingPointT x{ static_cast<FloatingPointT>(idx % width) };
            const FloatingPointT y{ static_cast<FloatingPointT>(idx / width) };
            const FloatingPointT z{ static_cast<FloatingPointT>(image_ptr->get(idx)) };

            const FloatingPointT dx{ x - parameters.x0 };
            const FloatingPointT dy{ y - parameters.y0 };

            // Compile-time branching: Zero runtime overhead!
            if constexpr (std::is_same_v<ParaT, AsymmetricSuperGaussianParameters2D<FloatingPointT>>)
            {
                // Coordinate transformation (Rigid Body Rotation)
                const FloatingPointT u{ dx * cos_t - dy * sin_t };
                const FloatingPointT v{ dx * sin_t + dy * cos_t };

                // Normalized distances along principal axes
                const FloatingPointT Z_u{ (u * u) / (parameters.sigma_x * parameters.sigma_x) };
                const FloatingPointT Z_v{ (v * v) / (parameters.sigma_y * parameters.sigma_y) };
                
                // Safe bounds to prevent NaN
                const FloatingPointT safe_Z_u{ std::max(static_cast<FloatingPointT>(1e-12), Z_u) };
                const FloatingPointT safe_Z_v{ std::max(static_cast<FloatingPointT>(1e-12), Z_v) };

                // Apply independent shape parameters
                const FloatingPointT Z_pow_Px{ std::pow(safe_Z_u, parameters.P_x) };
                const FloatingPointT Z_pow_Py{ std::pow(safe_Z_v, parameters.P_y) };

                // Precompute terms for Chain Rule (avoiding pow if P=1 for speed is handled well by modern compilers)
                const FloatingPointT Z_u_pow_Px_minus_1{ std::pow(safe_Z_u, parameters.P_x - static_cast<FloatingPointT>(1.0)) };
                const FloatingPointT Z_v_pow_Py_minus_1{ std::pow(safe_Z_v, parameters.P_y - static_cast<FloatingPointT>(1.0)) };

                // Energy Function (No W required as axes are decoupled)
                const FloatingPointT Z_eq_asym{ Z_pow_Px + Z_pow_Py };
                const FloatingPointT exp_term{ std::exp(-static_cast<FloatingPointT>(0.5) * Z_eq_asym) };
                const FloatingPointT f_val{ parameters.amplitude * exp_term };
                const FloatingPointT r{ z - f_val };

                // Jacobian Calculation
                std::array<FloatingPointT, num_params> J{};
                J[0] = exp_term; // dA
                
                const FloatingPointT dU{ f_val * parameters.P_x * Z_u_pow_Px_minus_1 * (u / (parameters.sigma_x * parameters.sigma_x)) };
                const FloatingPointT dV{ f_val * parameters.P_y * Z_v_pow_Py_minus_1 * (v / (parameters.sigma_y * parameters.sigma_y)) };

                J[1] = dU * cos_t + dV * sin_t;
                J[2] = dU * (-sin_t) + dV * cos_t;
                J[3] = f_val * ((parameters.P_x * Z_pow_Px) / parameters.sigma_x);
                J[4] = f_val * ((parameters.P_y * Z_pow_Py) / parameters.sigma_y);
                J[5] = dU * v - dV * u;
                J[6] = f_val * (static_cast<FloatingPointT>(-0.5) * Z_pow_Px * std::log(safe_Z_u));
                J[7] = f_val * (static_cast<FloatingPointT>(-0.5) * Z_pow_Py * std::log(safe_Z_v));

                return build_accumulator(r, J);
            }
            else // Standard & Super Gaussian
            {
                // W and Z_eq calculation must be deferred here to avoid compile-time failure 
                // when AsymmetricSuperGaussianParameters2D (which lacks 'rho') is passed.
                const FloatingPointT W{ static_cast<FloatingPointT>(1.0) / (static_cast<FloatingPointT>(1.0) - parameters.rho * parameters.rho) };
                
                const FloatingPointT Z_eq{ (dx * dx) / (parameters.sigma_x * parameters.sigma_x) 
                                         - (static_cast<FloatingPointT>(2.0) * parameters.rho * dx * dy) / (parameters.sigma_x * parameters.sigma_y) 
                                         + (dy * dy) / (parameters.sigma_y * parameters.sigma_y) };

                if constexpr (std::is_same_v<ParaT, SuperGaussianParameters2D<FloatingPointT>>)
                {
                    // Super-Gaussian specific logic (7 parameters)
                    const FloatingPointT safe_Z_eq{ std::max(static_cast<FloatingPointT>(1e-12), Z_eq) };
                    const FloatingPointT Z_pow_P{ std::pow(safe_Z_eq, parameters.P) };
                    const FloatingPointT Z_pow_P_minus_1{ std::pow(safe_Z_eq, parameters.P - static_cast<FloatingPointT>(1.0)) };

                    const FloatingPointT exp_term{ std::exp(-static_cast<FloatingPointT>(0.5) * W * Z_pow_P) };
                    const FloatingPointT f_val{ parameters.amplitude * exp_term };
                    const FloatingPointT r{ z - f_val };

                    const FloatingPointT chain_multiplier{ parameters.P * Z_pow_P_minus_1 };

                    std::array<FloatingPointT, num_params> J{};
                    J[0] = exp_term;
                    J[1] = f_val * W * chain_multiplier * ((dx / (parameters.sigma_x * parameters.sigma_x)) - (parameters.rho * dy) / (parameters.sigma_x * parameters.sigma_y));
                    J[2] = f_val * W * chain_multiplier * ((dy / (parameters.sigma_y * parameters.sigma_y)) - (parameters.rho * dx) / (parameters.sigma_x * parameters.sigma_y));
                    J[3] = f_val * W * chain_multiplier * (((dx * dx) / (parameters.sigma_x * parameters.sigma_x * parameters.sigma_x)) - (parameters.rho * dx * dy) / (parameters.sigma_x * parameters.sigma_x * parameters.sigma_y));
                    J[4] = f_val * W * chain_multiplier * (((dy * dy) / (parameters.sigma_y * parameters.sigma_y * parameters.sigma_y)) - (parameters.rho * dx * dy) / (parameters.sigma_x * parameters.sigma_y * parameters.sigma_y));
                    J[5] = f_val * (((parameters.rho * W * W * Z_pow_P) * static_cast<FloatingPointT>(-1.0)) + (W * chain_multiplier * ((dx * dy) / (parameters.sigma_x * parameters.sigma_y))));
                    J[6] = f_val * (static_cast<FloatingPointT>(-0.5) * W * Z_pow_P * std::log(safe_Z_eq));

                    return build_accumulator(r, J);
                }
                else
                {
                    // Standard Gaussian specific logic (6 parameters)
                    const FloatingPointT exp_term{ std::exp(-static_cast<FloatingPointT>(0.5) * W * Z_eq) };
                    const FloatingPointT f_val{ parameters.amplitude * exp_term };
                    const FloatingPointT r{ z - f_val };

                    std::array<FloatingPointT, num_params> J{};
                    J[0] = exp_term;
                    J[1] = f_val * W * ((dx / (parameters.sigma_x * parameters.sigma_x)) - (parameters.rho * dy) / (parameters.sigma_x * parameters.sigma_y));
                    J[2] = f_val * W * ((dy / (parameters.sigma_y * parameters.sigma_y)) - (parameters.rho * dx) / (parameters.sigma_x * parameters.sigma_y));
                    J[3] = f_val * W * (((dx * dx) / (parameters.sigma_x * parameters.sigma_x * parameters.sigma_x)) - (parameters.rho * dx * dy) / (parameters.sigma_x * parameters.sigma_x * parameters.sigma_y));
                    J[4] = f_val * W * (((dy * dy) / (parameters.sigma_y * parameters.sigma_y * parameters.sigma_y)) - (parameters.rho * dx * dy) / (parameters.sigma_x * parameters.sigma_y * parameters.sigma_y));
                    J[5] = f_val * W * (((dx * dy) / (parameters.sigma_x * parameters.sigma_y)) - parameters.rho * W * Z_eq);

                    return build_accumulator(r, J);
                }
            }
        }

    private:
        //  Helper to populate the accumulator
        constexpr LMAccumulator<num_params, FloatingPointT> build_accumulator(
            const FloatingPointT r, 
            const std::array<FloatingPointT, num_params>& J) const
        {
            LMAccumulator<num_params, FloatingPointT> acc;
            acc.sse = r * r;
            
            for (std::size_t i{ 0 }; i < num_params; ++i)
            {
                acc.g[i] = J[i] * r;
                
                for (std::size_t j{ 0 }; j < num_params; ++j)
                {
                    acc.H[i][j] = J[i] * J[j];
                }
            }
            return acc;
        }
    };

	//  LMReducer template struct implementation
    template <
        std::size_t NumParams = 6,
        std::floating_point FloatingPointT = double,
        typename LMAccumulatorT = LMAccumulator<NumParams, FloatingPointT>,
        typename F = std::plus<std::common_type_t<LMAccumulatorT, LMAccumulatorT>>
    >
    requires(std::invocable<F, LMAccumulatorT, LMAccumulatorT>)
    struct LMReducer
    {
        auto operator()(const LMAccumulatorT& a, const LMAccumulatorT& b) const
        {
            return std::invoke(F{}, a, b);
        }
    };

	//  UniversalSSEMapper template struct implementation
    template <
        typename ElementT, 
        std::floating_point FloatingPointT = double, 
        typename ParaT = SuperGaussianParameters2D<FloatingPointT>
    >
    requires (gaussian_parameter_model<ParaT, FloatingPointT>)
    struct UniversalSSEMapper
    {
        const TinyDIP::Image<ElementT>* image_ptr;
        ParaT parameters;

        FloatingPointT cos_t{ static_cast<FloatingPointT>(1.0) };
        FloatingPointT sin_t{ static_cast<FloatingPointT>(0.0) };

        UniversalSSEMapper(const TinyDIP::Image<ElementT>* img, const ParaT& params_in)
            : image_ptr(img), parameters(params_in)
        {
            if constexpr (std::is_same_v<ParaT, AsymmetricSuperGaussianParameters2D<FloatingPointT>>)
            {
                cos_t = std::cos(parameters.theta);
                sin_t = std::sin(parameters.theta);
            }
        }

        constexpr FloatingPointT operator()(const std::size_t idx) const
        {
            const std::size_t width{ image_ptr->getWidth() };
            const FloatingPointT x{ static_cast<FloatingPointT>(idx % width) };
            const FloatingPointT y{ static_cast<FloatingPointT>(idx / width) };
            const FloatingPointT z{ static_cast<FloatingPointT>(image_ptr->get(idx)) };

            const FloatingPointT dx{ x - parameters.x0 };
            const FloatingPointT dy{ y - parameters.y0 };

            FloatingPointT f_val{};

            // Compile-time branching: Zero runtime overhead!
            if constexpr (std::is_same_v<ParaT, AsymmetricSuperGaussianParameters2D<FloatingPointT>>)
            {
                const FloatingPointT u{ dx * cos_t - dy * sin_t };
                const FloatingPointT v{ dx * sin_t + dy * cos_t };

                const FloatingPointT Z_u{ (u * u) / (parameters.sigma_x * parameters.sigma_x) };
                const FloatingPointT Z_v{ (v * v) / (parameters.sigma_y * parameters.sigma_y) };

                const FloatingPointT safe_Z_u{ std::max(static_cast<FloatingPointT>(1e-12), Z_u) };
                const FloatingPointT safe_Z_v{ std::max(static_cast<FloatingPointT>(1e-12), Z_v) };

                const FloatingPointT Z_pow_P_x{ std::pow(safe_Z_u, parameters.P_x) };
                const FloatingPointT Z_pow_P_y{ std::pow(safe_Z_v, parameters.P_y) };

                const FloatingPointT Z_eq_asym{ Z_pow_P_x + Z_pow_P_y };

                f_val = parameters.amplitude * std::exp(-static_cast<FloatingPointT>(0.5) * Z_eq_asym);
            }
            else
            {
                const FloatingPointT W{ static_cast<FloatingPointT>(1.0) / (static_cast<FloatingPointT>(1.0) - parameters.rho * parameters.rho) };
                
                const FloatingPointT Z_eq{ (dx * dx) / (parameters.sigma_x * parameters.sigma_x) 
                                         - (static_cast<FloatingPointT>(2.0) * parameters.rho * dx * dy) / (parameters.sigma_x * parameters.sigma_y) 
                                         + (dy * dy) / (parameters.sigma_y * parameters.sigma_y) };

                if constexpr (std::is_same_v<ParaT, SuperGaussianParameters2D<FloatingPointT>>)
                {
                    const FloatingPointT safe_Z_eq{ std::max(static_cast<FloatingPointT>(1e-12), Z_eq) };
                    const FloatingPointT Z_pow_P{ std::pow(safe_Z_eq, parameters.P) };
                    f_val = parameters.amplitude * std::exp(-static_cast<FloatingPointT>(0.5) * W * Z_pow_P);
                }
                else
                {
                    f_val = parameters.amplitude * std::exp(-static_cast<FloatingPointT>(0.5) * W * Z_eq);
                }
            }

            const FloatingPointT r{ z - f_val };
            return r * r;
        }
    };

	//  SSEReducer template struct implementation
    template <std::floating_point FloatingPointT = double>
    struct SSEReducer
    {
        constexpr FloatingPointT operator()(const FloatingPointT a, const FloatingPointT b) const
        {
            return a + b;
        }
    };

	//  solve_linear_system template function implementation
    //  Generalized matrix solver for NxN using Gauss-Jordan elimination with partial pivoting
    template <std::size_t N, std::floating_point FloatingPointT = double>
    constexpr std::array<FloatingPointT, N> solve_linear_system(
        std::array<std::array<FloatingPointT, N>, N> A, 
        std::array<FloatingPointT, N> b, 
        const FloatingPointT threshold = static_cast<FloatingPointT>(1e-12))
    {
        for (std::size_t i = 0; i < N; ++i)
        {
            std::size_t max_row = i;
            FloatingPointT max_val = std::abs(A[i][i]);
            for (std::size_t k = i + 1; k < N; ++k)
            {
                if (std::abs(A[k][i]) > max_val)
                {
                    max_val = std::abs(A[k][i]);
                    max_row = k;
                }
            }

            if (max_val < threshold)
            {
                std::array<FloatingPointT, N> zeros{};
                return zeros; // Matrix is singular or nearly singular
            }

            if (max_row != i)
            {
                std::swap(A[i], A[max_row]);
                std::swap(b[i], b[max_row]);
            }

            for (std::size_t k = i + 1; k < N; ++k)
            {
                const FloatingPointT factor = A[k][i] / A[i][i];
                for (std::size_t j = i; j < N; ++j)
                {
                    A[k][j] -= factor * A[i][j];
                }
                b[k] -= factor * b[i];
            }
        }

        std::array<FloatingPointT, N> x{};
        
        // Reverse unsigned loop idiom for back substitution
        for (std::size_t i = N; i-- > 0; )
        {
            FloatingPointT sum{};
            for (std::size_t j = i + 1; j < N; ++j)
            {
                sum += A[i][j] * x[j];
            }
            x[i] = (b[i] - sum) / A[i][i];
        }
        return x;
    }

    //  ImagePixelComparator template struct implementation
    template <typename ElementT>
    struct ImagePixelComparator
    {
        const TinyDIP::Image<ElementT>* image_ptr;

        constexpr bool operator()(const std::size_t a, const std::size_t b) const
        {
            return image_ptr->get(a) < image_ptr->get(b);
        }
    };

    //  GaussianParameterHistory struct implementation
    //  A fixed-capacity container to track the accepted LM steps without dynamic memory allocation.
    template <
        std::size_t MaxIterations,
        std::floating_point FloatingPointT = double,
        typename ParaT = SuperGaussianParameters2D<FloatingPointT>
    >
    requires (gaussian_parameter_model<ParaT, FloatingPointT>)
    struct GaussianParameterHistory
    {
        std::array<ParaT, MaxIterations> parameters{};
        std::size_t valid_count{ 0 };
    };

	//  estimate_gaussian_profile_with_history_2d template function implementation
    //  Test1: https://godbolt.org/z/Px4KcM7d4
    //  Test2: https://godbolt.org/z/vKs1rfnba
    template <
        std::size_t MaxCapacity = 1000,
        class ExecutionPolicy,
        typename ElementT,
        std::floating_point FloatingPointT = double,
        typename ParaT = AsymmetricSuperGaussianParameters2D<FloatingPointT>,
        typename ComparatorT
    >
    requires (
        std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
        std::is_arithmetic_v<ElementT> &&
        gaussian_parameter_model<ParaT, FloatingPointT> &&
        std::strict_weak_order<ComparatorT, std::size_t, std::size_t>
    )
    auto estimate_gaussian_profile_with_history_2d(
        ExecutionPolicy&& execution_policy,
        const TinyDIP::Image<ElementT>& image,
        ComparatorT comparator,
        const std::size_t max_iterations = MaxCapacity,
        const FloatingPointT tolerance = static_cast<FloatingPointT>(1e-7))
    {
        if (image.getDimensionality() != 2)
        {
            throw std::invalid_argument("Input image must be 2-dimensional.");
        }

        GaussianParameterHistory<MaxCapacity, FloatingPointT, ParaT> history{};
        constexpr std::size_t num_params = ParaT::num_params;
        const std::size_t count = image.count();
        const std::size_t width = image.getWidth();
        
        std::vector<std::size_t> indices(count);
        std::ranges::iota(indices, 0);

        // Estimate initial guesses natively using Execution Policies
        auto max_it = std::max_element(
            std::forward<ExecutionPolicy>(execution_policy),
            std::ranges::begin(indices),
            std::ranges::end(indices),
            comparator
        );

        const std::size_t max_idx = *max_it;
        FloatingPointT A = static_cast<FloatingPointT>(image.get(max_idx));
        FloatingPointT x0 = static_cast<FloatingPointT>(max_idx % width);
        FloatingPointT y0 = static_cast<FloatingPointT>(max_idx / width);

        FloatingPointT sum_z{};
        FloatingPointT sum_dx2_z{};
        FloatingPointT sum_dy2_z{};
        FloatingPointT sum_dxdy_z{};
        const std::ptrdiff_t signed_count = static_cast<std::ptrdiff_t>(count);

        #pragma omp parallel for reduction(+:sum_z, sum_dx2_z, sum_dy2_z, sum_dxdy_z)
        for (std::ptrdiff_t i = 0; i < signed_count; ++i)
        {
            const FloatingPointT z_val = static_cast<FloatingPointT>(image.get(static_cast<std::size_t>(i)));
            if (z_val > A * static_cast<FloatingPointT>(0.1)) // Calculate moments over a reasonable threshold
            {
                const FloatingPointT px = static_cast<FloatingPointT>(i % width);
                const FloatingPointT py = static_cast<FloatingPointT>(i / width);
                const FloatingPointT dx = px - x0;
                const FloatingPointT dy = py - y0;
                
                sum_z += z_val;
                sum_dx2_z += (dx * dx) * z_val;
                sum_dy2_z += (dy * dy) * z_val;
                sum_dxdy_z += (dx * dy) * z_val;
            }
        }

        FloatingPointT sigma_x = (sum_z > static_cast<FloatingPointT>(0.0)) ? std::sqrt(sum_dx2_z / sum_z) : static_cast<FloatingPointT>(10.0);
        sigma_x = std::max(static_cast<FloatingPointT>(1e-6), sigma_x);
        
        FloatingPointT sigma_y = (sum_z > static_cast<FloatingPointT>(0.0)) ? std::sqrt(sum_dy2_z / sum_z) : static_cast<FloatingPointT>(10.0);
        sigma_y = std::max(static_cast<FloatingPointT>(1e-6), sigma_y);
        
        FloatingPointT rho = (sum_z > static_cast<FloatingPointT>(0.0)) ? (sum_dxdy_z / sum_z) / (sigma_x * sigma_y) : static_cast<FloatingPointT>(0.0);
        
        // Clamp initial rho to valid bound
        rho = std::max(static_cast<FloatingPointT>(-0.99), std::min(static_cast<FloatingPointT>(0.99), rho));

        FloatingPointT theta = (sum_z > static_cast<FloatingPointT>(0.0)) ? 
            (static_cast<FloatingPointT>(0.5) * std::atan2(static_cast<FloatingPointT>(2.0) * sum_dxdy_z, sum_dx2_z - sum_dy2_z)) : 
            static_cast<FloatingPointT>(0.0);

        FloatingPointT P{ static_cast<FloatingPointT>(1.0) };
        FloatingPointT P_x{ static_cast<FloatingPointT>(1.0) };
        FloatingPointT P_y{ static_cast<FloatingPointT>(1.0) };

        // Levenberg-Marquardt Optimization Loop
        FloatingPointT lambda = static_cast<FloatingPointT>(0.01);
        FloatingPointT current_sse = std::numeric_limits<FloatingPointT>::max();

        const std::size_t safe_iterations = std::min(max_iterations, MaxCapacity);
        ParaT current_params{};
        if constexpr (std::is_same_v<ParaT, AsymmetricSuperGaussianParameters2D<FloatingPointT>>)
        {
            current_params = ParaT{ A, x0, y0, sigma_x, sigma_y, theta, P_x, P_y };
        }
        else if constexpr (std::is_same_v<ParaT, SuperGaussianParameters2D<FloatingPointT>>)
        {
            current_params = ParaT{ A, x0, y0, sigma_x, sigma_y, rho, P };
        }
        else
        {
            current_params = ParaT{ A, x0, y0, sigma_x, sigma_y, rho };
        }
        history.parameters[history.valid_count] = current_params;
        history.valid_count++;
        for (std::size_t iter = 0; iter < safe_iterations; ++iter)
        {
            UniversalLMMapper<ElementT, FloatingPointT, decltype(current_params)> mapper{ &image, current_params };
            LMReducer<ParaT::num_params, FloatingPointT> reducer{};

            // Multithreaded execution evaluating Jacobian and Residuals simultaneously
            LMAccumulator<ParaT::num_params, FloatingPointT> acc = std::transform_reduce(
                std::forward<ExecutionPolicy>(execution_policy),
                std::ranges::begin(indices),
                std::ranges::end(indices),
                LMAccumulator<ParaT::num_params, FloatingPointT>{},
                reducer,
                mapper
            );

            // Marquardt Scaling to prevent ill-conditioning due to disparate parameter scales
            std::array<FloatingPointT, num_params> scale;
            for (std::size_t i = 0; i < num_params; ++i)
            {
                scale[i] = std::sqrt(std::abs(acc.H[i][i]));
                if (scale[i] < static_cast<FloatingPointT>(1e-12))
                {
                    scale[i] = static_cast<FloatingPointT>(1.0); // Prevent division by zero
                }
            }

            std::array<std::array<FloatingPointT, num_params>, num_params> H_scaled{};
            std::array<FloatingPointT, num_params> g_scaled{};

            for (std::size_t i = 0; i < num_params; ++i)
            {
                g_scaled[i] = acc.g[i] / scale[i];
                for (std::size_t j = 0; j < num_params; ++j)
                {
                    H_scaled[i][j] = acc.H[i][j] / (scale[i] * scale[j]);
                }
            }

            // Apply damping to the normalized Hessian
            for (std::size_t i = 0; i < num_params; ++i)
            {
                H_scaled[i][i] += lambda; 
            }

            std::array<FloatingPointT, num_params> delta_scaled = solve_linear_system<num_params, FloatingPointT>(H_scaled, g_scaled);

            std::array<FloatingPointT, num_params> delta;
            for (std::size_t i = 0; i < num_params; ++i)
            {
                delta[i] = delta_scaled[i] / scale[i];
            }

            // Check if gradient is small enough (convergence)
            FloatingPointT delta_sq_sum = std::inner_product(std::ranges::begin(delta), std::ranges::end(delta), std::ranges::begin(delta), static_cast<FloatingPointT>(0.0));
            if (delta_sq_sum < tolerance)
            {
                break;
            }

            const auto new_params = current_params + delta;
            UniversalSSEMapper<ElementT, FloatingPointT, ParaT> sse_mapper{ &image, new_params };
            SSEReducer<FloatingPointT> sse_reducer{};

            FloatingPointT new_sse = std::transform_reduce(
                std::forward<ExecutionPolicy>(execution_policy),
                std::ranges::begin(indices),
                std::ranges::end(indices),
                static_cast<FloatingPointT>(0.0),
                sse_reducer,
                sse_mapper
            );

            if (new_sse < acc.sse)
            {
                current_params = new_params;
                current_sse = new_sse;
                lambda /= static_cast<FloatingPointT>(10.0);
                
                // Log history safely within bounds
                if (history.valid_count < MaxCapacity)
                {
                    history.parameters[history.valid_count] = current_params;
                    history.valid_count++;
                }
            }
            else
            {
                lambda *= static_cast<FloatingPointT>(10.0);
            }
        }

        return history;
    }

    //  estimate_gaussian_profile_with_history_2d template function implementation
    template <
        std::size_t MaxCapacity = 1000,
        class ExecutionPolicy,
        typename ElementT,
        std::floating_point FloatingPointT = double,
        typename ParaT = AsymmetricSuperGaussianParameters2D<FloatingPointT>
    >
    requires (
        std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
        std::is_arithmetic_v<ElementT> &&
        gaussian_parameter_model<ParaT, FloatingPointT>
    )
    auto estimate_gaussian_profile_with_history_2d(
        ExecutionPolicy&& execution_policy,
        const TinyDIP::Image<ElementT>& image,
        const std::size_t max_iterations = MaxCapacity,
        const FloatingPointT tolerance = static_cast<FloatingPointT>(1e-7))
    {
        return estimate_gaussian_profile_with_history_2d<
                MaxCapacity,
                ExecutionPolicy,
                ElementT,
                FloatingPointT,
                ParaT
            >(
                std::forward<ExecutionPolicy>(execution_policy),
                image,
                ImagePixelComparator<ElementT>{ &image },
                max_iterations,
                tolerance
            );
    }

    //  estimate_gaussian_parameters_2d template function implementation
    //  Test1: https://godbolt.org/z/Ee6xjPETE
    //  Test2: https://godbolt.org/z/7rcnqWff6
    //  Test3: https://godbolt.org/z/1fjcK3jYn
    //  Test4: https://godbolt.org/z/rETc7dj54
    //  Test5: https://godbolt.org/z/TqK93rnP4
    //  Test6: https://godbolt.org/z/4ra1n8deW
    template <
        class ExecutionPolicy,
        typename ElementT,
        std::floating_point FloatingPointT = double,
        typename ParaT = AsymmetricSuperGaussianParameters2D<FloatingPointT>,
        typename ComparatorT
    >
    requires (
        std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
        std::is_arithmetic_v<ElementT> &&
        gaussian_parameter_model<ParaT, FloatingPointT> &&
        std::strict_weak_order<ComparatorT, std::size_t, std::size_t>
    )
    auto estimate_gaussian_parameters_2d(
        ExecutionPolicy&& execution_policy,
        const TinyDIP::Image<ElementT>& image,
        ComparatorT comparator,
        const std::size_t max_iterations = 1000,
        const FloatingPointT tolerance = static_cast<FloatingPointT>(1e-7)
    )
    {
        auto estimated_gaussian_2d = estimate_gaussian_profile_with_history_2d<
                1000,
                ExecutionPolicy,
                ElementT,
                FloatingPointT,
                ParaT
            >(
            std::forward<ExecutionPolicy>(execution_policy),
            image,
            comparator,
            max_iterations,
            tolerance
        );
        return estimated_gaussian_2d.parameters[estimated_gaussian_2d.valid_count - 1];
    }

    //  estimate_gaussian_parameters_2d template function implementation
    template <
        class ExecutionPolicy,
        typename ElementT,
        std::floating_point FloatingPointT = double,
        typename ParaT = AsymmetricSuperGaussianParameters2D<FloatingPointT>
    >
    requires (
        std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
        std::is_arithmetic_v<ElementT> &&
        gaussian_parameter_model<ParaT, FloatingPointT>
    )
    auto estimate_gaussian_parameters_2d(
        ExecutionPolicy&& execution_policy,
        const TinyDIP::Image<ElementT>& image,
        const std::size_t max_iterations = 1000,
        const FloatingPointT tolerance = static_cast<FloatingPointT>(1e-7))
    {
        return estimate_gaussian_parameters_2d<
                ExecutionPolicy,
                ElementT,
                FloatingPointT,
                ParaT
            >(
            std::forward<ExecutionPolicy>(execution_policy),
            image,
            ImagePixelComparator<ElementT>{ &image },
            max_iterations,
            tolerance
        );
    }

    template<class InputT>
    constexpr static Image<InputT> add(const Image<InputT>& input1)
    {
        return input1;
    }

	//  add Template Function Implementation (with Execution Policy)
    template <class ExecutionPolicy, typename InputT>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr static auto add(ExecutionPolicy&& exec_policy, InputT&& input)
    {
        (void)exec_policy; // Policy is unused for a single element return
        return std::forward<InputT>(input);
    }

    //  add Template Function Implementation
    template<class InputT, class... Args>
    constexpr static Image<InputT> add(const Image<InputT>& input1, const Args&... inputs)
    {
        return pixelwise_transform(std::plus<>{}, input1, add(inputs...));
    }

    template<class InputT, class... Args>
    constexpr static auto add(const std::vector<Image<InputT>>& input1, const Args&... inputs)
    {
        return recursive_transform<1>(
            [](auto&& input1_element, auto&&... inputs_element)
            {
                return add(input1_element, inputs_element...);
            }, input1, inputs...);
    }

    //  subtract Template Function Implementation
    template<class InputT, typename F = std::minus<std::common_type_t<InputT, InputT>>>
    requires(std::regular_invocable<F, InputT, InputT> and
             (!std::same_as<InputT, RGB>) and
             (!std::same_as<InputT, RGB_DOUBLE>) and
             (!std::same_as<InputT, HSV>))
    static Image<InputT> subtract(const Image<InputT>& input1, const Image<InputT>& input2, F f = {})
    {
        check_size_same(input1, input2);
        return pixelwise_transform(f, input1, input2);
    }

    //  subtract Template Function Implementation
    template<
        std::ranges::input_range RangeT1,
        std::ranges::input_range RangeT2
    >
    requires(is_Image<std::ranges::range_value_t<RangeT1>>::value and
             is_Image<std::ranges::range_value_t<RangeT2>>::value)
    static auto subtract(const RangeT1& input1, const RangeT2& input2)
    {
        if (input1.size() != input2.size())
        {
            throw std::runtime_error("Size mismatched!");
        }
        return recursive_transform<1>(
            [](auto&& input1_element, auto&& input2_element)
            {
                return subtract(input1_element, input2_element);
            }, input1, input2);
    }

    //  subtract Function Implementation
    inline Image<RGB> subtract(const Image<RGB>& input1, const Image<RGB>& input2)
    {
        check_size_same(input1, input2);
        return pixelwise_transform(
                [](RGB x, RGB y)
                {
                    RGB rgb;
                    for(std::size_t channel_index = 0; channel_index < 3; ++channel_index)
                    {
                        rgb.channels[channel_index] = 
                        std::clamp(
                            x.channels[channel_index] - 
                            y.channels[channel_index],
                            0,
                            255);
                    }
                    return rgb;
                },
                input1,
                input2
            );
    }

    //  subtract Template Function Implementation
    template<class InputT>
    requires((std::same_as<InputT, RGB_DOUBLE>) || (std::same_as<InputT, HSV>))
    static auto subtract(const Image<InputT>& input1, const Image<InputT>& input2)
    {
        check_size_same(input1, input2);
        return pixelwise_transform(
                [](InputT x, InputT y)
                {
                    InputT output;
                    for(std::size_t channel_index = 0; channel_index < 3; ++channel_index)
                    {
                        output.channels[channel_index] = x.channels[channel_index] - y.channels[channel_index];
                    }
                    return output;
                },
                input1,
                input2
            );
    }

    //  pixelwise_multiplies Template Function Implementation
    template<class InputT1, class InputT2, typename F = std::multiplies<std::common_type_t<InputT1, InputT2>>>
    requires(std::regular_invocable<F, InputT1, InputT2> and
             (!std::same_as<InputT1, RGB>) and
             (!std::same_as<InputT1, RGB_DOUBLE>) and
             (!std::same_as<InputT1, HSV>))
    constexpr static auto pixelwise_multiplies(const Image<InputT1>& input1, const Image<InputT2>& input2, F f = {})
    {
        if (input1.getSize() != input2.getSize())
        {
            throw std::runtime_error("Size mismatched!");
        }
        return pixelwise_transform(f, input1, input2);
    }

    //  multiplies Template Function Implementation
    template<class InputT, class TimesT>
    requires((std::floating_point<TimesT> || std::integral<TimesT> || is_complex<TimesT>::value) &&
             ((!std::same_as<InputT, RGB>) && (!std::same_as<InputT, RGB_DOUBLE>) && (!std::same_as<InputT, HSV>) && (!is_MultiChannel<InputT>::value)))
    constexpr static auto multiplies(const Image<InputT>& input1, const TimesT times)
    {
        if constexpr (is_complex<TimesT>::value)
        {
            using ScalarInput = get_deep_scalar_t<InputT>;
            using ScalarTimes = get_deep_scalar_t<TimesT>;
            using ComputeScalar = std::common_type_t<ScalarInput, ScalarTimes>;
            using TargetTimesT = std::complex<ComputeScalar>;

            std::vector<TargetTimesT> data;
            data.resize(input1.count());
            auto image = Image<TargetTimesT>(data, input1.getSize());
            image.setAllValue(static_cast<TargetTimesT>(times));

            if constexpr (is_complex<InputT>::value)
            {
                return pixelwise_multiplies(
                    input1.template cast<std::complex<ComputeScalar>>(),
                    image
                );
            }
            else
            {
                return pixelwise_multiplies(
                    input1.template cast<ComputeScalar>(),
                    image
                );
            }
        }
        else if constexpr (is_complex<InputT>::value)
        {
            using ScalarInput = get_deep_scalar_t<InputT>;
            using ScalarTimes = get_deep_scalar_t<TimesT>;
            using ComputeScalar = std::common_type_t<ScalarInput, ScalarTimes>;

            std::vector<ComputeScalar> data;
            data.resize(input1.count());
            auto image = Image<ComputeScalar>(data, input1.getSize());
            image.setAllValue(static_cast<ComputeScalar>(times));

            return pixelwise_multiplies(
                input1.template cast<std::complex<ComputeScalar>>(),
                image
            );
        }
        else
        {
            std::vector<TimesT> data;
            data.resize(input1.count());
            auto image = Image<TimesT>(data, input1.getSize());
            image.setAllValue(times);
            return pixelwise_multiplies(
                input1,
                image
            );
        }
    }

    //  multiplies Template Function Implementation
    template<class InputT, class TimesT>
    requires((std::floating_point<TimesT> || std::integral<TimesT> || is_complex<TimesT>::value) &&
             ((std::same_as<InputT, RGB>) || (std::same_as<InputT, RGB_DOUBLE>) || (std::same_as<InputT, HSV>) || (is_MultiChannel<InputT>::value)))
    constexpr static auto multiplies(const Image<InputT>& input1, const TimesT times)
    {
        return apply_each(input1, [&](auto&& each_plane)
        {
            return multiplies(each_plane, times);
        });
    }

    //  multiplies Template Function Implementation
    template<class InputT, class TimesT>
    requires(std::floating_point<TimesT> || std::integral<TimesT>)
    constexpr static auto multiplies(const TimesT times, const Image<InputT>& input1)
    {
        return multiplies(input1, times);
    }

    //  pixelwise_multiplies Template Function Implementation
    template<class ExPo, class InputT1, class InputT2, typename F = std::multiplies<std::common_type_t<InputT1, InputT2>>>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr static auto pixelwise_multiplies(ExPo&& execution_policy, const Image<InputT1>& input1, const Image<InputT2>& input2, F f = {})
    {
        return pixelwise_transform(std::forward<ExPo>(execution_policy), f, input1, input2);
    }

    //  pixelwise_multiplies Template Function Implementation
    template<class InputT, typename F = std::multiplies<>, class... Args>
    constexpr static auto pixelwise_multiplies(const Image<InputT>& input1, const Args&... inputs)
    {
        return pixelwise_transform(F{}, input1, pixelwise_multiplies(inputs...));
    }

    //  pixelwise_multiplies Template Function Implementation
    template<class ExPo, class InputT, class... Args>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExPo>> and
              std::is_arithmetic_v<InputT> and 
              (sizeof...(Args) > 0))
    constexpr static auto pixelwise_multiplies(ExPo&& execution_policy, const Image<InputT>& input1, const Args&... inputs)
    {
        return pixelwise_transform(std::forward<ExPo>(execution_policy), std::multiplies<>{}, input1, pixelwise_multiplies(inputs...));
    }

    template<image_random_access_range RangeT, class... Args>
    requires (sizeof...(Args) > 0)
    constexpr static auto pixelwise_multiplies(const RangeT& input1, const Args&... inputs)
    {
        return recursive_transform<1>(
            [](auto&& input1_element, auto&&... inputs_element)
            {
                return pixelwise_multiplies(input1_element, inputs_element...);
            }, input1, inputs...);
    }

    //  divides Template Function Implementation
    /*
    template<class ExPo, class InputT>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr static Image<InputT> divides(ExPo&& execution_policy, const Image<InputT>& input1, const Image<InputT>& input2)
    {
        return pixelwise_transform(std::forward<ExPo>(execution_policy), std::divides<>{}, input1, input2);
    }

    //  divides Template Function Implementation
    template<class ExPo, class InputT>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr static auto divides(ExPo&& execution_policy, const std::vector<Image<InputT>>& input1, const std::vector<Image<InputT>>& input2)
    {
        assert(input1.size() == input2.size());
        return recursive_transform<1>(
            [&](auto&& input1_element, auto&& input2_element)
            {
                return divides(std::forward<ExPo>(execution_policy), input1_element, input2_element);
            }, input1, input2);
    }
    */

    //  divides Template Function Implementation
    template<class InputT>
    constexpr static auto divides(const std::vector<Image<InputT>>& input1, const std::vector<Image<InputT>>& input2)
    {
        assert(input1.size() == input2.size());
        return recursive_transform<1>(
            [](auto&& input1_element, auto&& input2_element)
            {
                return divides(input1_element, input2_element);
            }, input1, input2);
    }

    //  divides Template Function Implementation
    template<class InputT>
    constexpr static auto divides(const Image<InputT>& input1, const InputT input2)
    {
        auto image_for_divides = Image<InputT>(input1.getImageData(), input1.getSize());
        image_for_divides.setAllValue(input2);
        return divides(input1, image_for_divides);
    }

    //  divides Template Function Implementation
    template<class InputT>
    constexpr static Image<InputT> divides(const Image<InputT>& input1, const Image<InputT>& input2)
    {
        return pixelwise_transform(std::divides<>{}, input1, input2);
    }
    
    template<class InputT>
    constexpr static Image<InputT> modulus(const Image<InputT>& input1, const Image<InputT>& input2)
    {
        return pixelwise_transform(std::modulus<>{}, input1, input2);
    }

    template<class InputT>
    constexpr static Image<InputT> negate(const Image<InputT>& input1)
    {
        return pixelwise_transform(std::negate<>{}, input1);
    }

    //  negate template function implementation
    template<class ExPo, class InputT>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr static Image<InputT> negate(ExPo&& execution_policy, const Image<InputT>& input1)
    {
        return pixelwise_transform(std::forward<ExPo>(execution_policy), std::negate<>{}, input1);
    }

    namespace dct_detail
    {
        template<complex_or_floating_point OutputT, std::floating_point ScalarT, image_random_access_range RangeT>
        requires (std::convertible_to<ScalarT, OutputT> &&
                  std::constructible_from<OutputT, const extract_image_element_t<std::ranges::range_value_t<RangeT>>&>)
        [[nodiscard]] constexpr OutputT compute_dct3_pixel(
            const RangeT& input,
            const std::size_t x,
            const std::size_t y,
            const std::size_t plane_index,
            const OutputT N1,
            const OutputT N2,
            const OutputT N3,
            const std::size_t N3_size,
            const OutputT alpha1,
            const OutputT alpha2
        )
        {
            constexpr ScalarT PI = std::numbers::pi_v<ScalarT>;
            constexpr ScalarT SQRT2 = std::numbers::sqrt2_v<ScalarT>;
            const OutputT alpha3 = (x == 0) ? (SQRT2 / static_cast<OutputT>(2)) : OutputT{ 1.0 };
            OutputT sum{};
            for (std::size_t inner_z = 0; inner_z < N3_size; ++inner_z)
            {
                const auto& plane = input[inner_z];
                const auto l3 = (PI / (static_cast<OutputT>(2) * N3)) *
                    (static_cast<OutputT>(2) * static_cast<OutputT>(inner_z) + static_cast<OutputT>(1)) *
                    static_cast<OutputT>(plane_index);
                const auto cos_l3 = std::cos(l3);
                for (std::size_t inner_y = 0; inner_y < plane.getHeight(); ++inner_y)
                {
                    const auto l2 = (PI / (static_cast<OutputT>(2) * N2)) *
                        (static_cast<OutputT>(2) * static_cast<OutputT>(inner_y) + static_cast<OutputT>(1)) *
                        static_cast<OutputT>(y);
                    const auto cos_l2_l3 = std::cos(l2) * cos_l3;
                    for (std::size_t inner_x = 0; inner_x < plane.getWidth(); ++inner_x)
                    {
                        const auto l1 = (PI / (static_cast<OutputT>(2) * N1)) *
                            (static_cast<OutputT>(2) * static_cast<OutputT>(inner_x) + static_cast<OutputT>(1)) *
                            static_cast<OutputT>(x);
                        sum += static_cast<OutputT>(plane.at(inner_x, inner_y)) * std::cos(l1) * cos_l2_l3;
                    }
                }
            }
            return static_cast<OutputT>(8) * alpha1 * alpha2 * alpha3 * sum / (N1 * N2 * N3);
        }

        template<complex_or_floating_point OutputT, std::floating_point ScalarT, image_random_access_range RangeT>
        requires (std::convertible_to<ScalarT, OutputT> &&
                  std::constructible_from<OutputT, const extract_image_element_t<std::ranges::range_value_t<RangeT>>&>)
        [[nodiscard]] constexpr OutputT compute_idct3_pixel(
            const RangeT& input,
            const std::size_t x,
            const std::size_t y,
            const std::size_t plane_index,
            const OutputT N1,
            const OutputT N2,
            const std::size_t N3
        )
        {
            constexpr ScalarT PI = std::numbers::pi_v<ScalarT>;
            constexpr ScalarT SQRT2 = std::numbers::sqrt2_v<ScalarT>;
            const OutputT N3_out = static_cast<OutputT>(N3);
            OutputT sum{};
            for (std::size_t inner_z = 0; inner_z < N3; ++inner_z)
            {
                const auto& plane = input[inner_z];
                const OutputT alpha3 = (inner_z == 0) ? (SQRT2 / static_cast<OutputT>(2)) : OutputT{ ScalarT{ 1 } };
                const auto l3 = (PI / (static_cast<OutputT>(2) * N3_out)) *
                    (static_cast<OutputT>(2) * static_cast<OutputT>(plane_index) + static_cast<OutputT>(1)) *
                    static_cast<OutputT>(inner_z);
                const auto factor_z = alpha3 * std::cos(l3);
                for (std::size_t inner_y = 0; inner_y < plane.getHeight(); ++inner_y)
                {
                    const OutputT alpha2 = (inner_y == 0) ? (SQRT2 / static_cast<OutputT>(2)) : OutputT{ ScalarT{ 1 } };
                    const auto l2 = (PI / (static_cast<OutputT>(2) * N2)) *
                        (static_cast<OutputT>(2) * static_cast<OutputT>(y) + static_cast<OutputT>(1)) *
                        static_cast<OutputT>(inner_y);
                    const auto factor_yz = alpha2 * std::cos(l2) * factor_z;
                    for (std::size_t inner_x = 0; inner_x < plane.getWidth(); ++inner_x)
                    {
                        const OutputT alpha1 = (inner_x == 0) ? (SQRT2 / static_cast<OutputT>(2)) : OutputT{ ScalarT{ 1 } };
                        const auto l1 = (PI / (static_cast<OutputT>(2) * N1)) *
                            (static_cast<OutputT>(2) * static_cast<OutputT>(x) + static_cast<OutputT>(1)) *
                            static_cast<OutputT>(inner_x);
                        sum += alpha1 * static_cast<OutputT>(plane.at(inner_x, inner_y)) * std::cos(l1) * factor_yz;
                    }
                }
            }
            return sum;
        }

        template<typename OutputT, typename PixelFn>
        requires (std::semiregular<OutputT> &&
                  (!std::same_as<OutputT, bool>) &&
                  std::invocable<const PixelFn&, std::size_t, std::size_t> &&
                  std::convertible_to<std::invoke_result_t<const PixelFn&, std::size_t, std::size_t>, OutputT>)
        Image<OutputT> fill_plane_2d_omp(
            const std::size_t width,
            const std::size_t height,
            const PixelFn pixel_fn
        )
        {
            Image<OutputT> output(width, height);
            #pragma omp parallel for
            for (std::ptrdiff_t y_idx = 0; y_idx < static_cast<std::ptrdiff_t>(height); ++y_idx)
            {
                const auto y = static_cast<std::size_t>(y_idx);
                for (std::size_t x = 0; x < width; ++x)
                {
                    output.at_without_boundary_check(x, y) = pixel_fn(x, y);
                }
            }
            return output;
        }

        template<class ExecutionPolicy, typename OutputT, typename PixelFn>
        requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
                  std::semiregular<OutputT> &&
                  (!std::same_as<OutputT, bool>) &&
                  std::invocable<const PixelFn&, std::size_t, std::size_t> &&
                  std::convertible_to<std::invoke_result_t<const PixelFn&, std::size_t, std::size_t>, OutputT>)
        Image<OutputT> fill_plane_2d_policy(
            ExecutionPolicy&& execution_policy,
            const std::size_t width,
            const std::size_t height,
            const PixelFn pixel_fn
        )
        {
            Image<OutputT> output(width, height);
            std::vector<std::size_t> y_indices(height);
            std::iota(std::ranges::begin(y_indices), std::ranges::end(y_indices), std::size_t{ 0 });
            std::for_each(
                std::forward<ExecutionPolicy>(execution_policy),
                std::ranges::cbegin(y_indices),
                std::ranges::cend(y_indices),
                [&](const std::size_t y)
                {
                    #pragma omp parallel for
                    for (std::ptrdiff_t x_idx = 0; x_idx < static_cast<std::ptrdiff_t>(width); ++x_idx)
                    {
                        const auto x = static_cast<std::size_t>(x_idx);
                        output.at_without_boundary_check(x, y) = pixel_fn(x, y);
                    }
                }
            );
            return output;
        }

        template<std::semiregular OutputT, std::ranges::sized_range RangeT, typename PlaneFn>
        requires (std::invocable<const PlaneFn&, std::size_t> &&
                  std::convertible_to<std::invoke_result_t<const PlaneFn&, std::size_t>, Image<OutputT>>)
        std::vector<Image<OutputT>> transform_all_planes(const RangeT& input, const PlaneFn plane_fn)
        {
            std::vector<Image<OutputT>> output(std::ranges::size(input));
            for (std::size_t i = 0; i < std::ranges::size(input); ++i)
            {
                output[i] = plane_fn(i);
            }
            return output;
        }
    }

	//  dct3_one_plane template function implementation
    template<
        image_random_access_range RangeT,
        typename ElementT = extract_image_element_t<std::ranges::range_value_t<RangeT>>,
        complex_or_floating_point OutputT = ElementT
    >
    Image<OutputT> dct3_one_plane(
        const RangeT& input,
        const std::size_t plane_index
    )
    {
        using ScalarT = get_scalar_type_t<ElementT>;
        constexpr ScalarT PI = std::numbers::pi_v<ScalarT>;
        constexpr ScalarT SQRT2 = std::numbers::sqrt2_v<ScalarT>;

        const auto N1 = static_cast<OutputT>(input[0].getWidth());
        const auto N2 = static_cast<OutputT>(input[0].getHeight());
        const auto N3 = input.size();
        const auto alpha1 = (plane_index == 0) ? (SQRT2 / static_cast<OutputT>(2)) : (OutputT{1.0});
        auto output = Image<OutputT>(input[plane_index].getWidth(), input[plane_index].getHeight());
        #pragma omp parallel for
        for (std::size_t y = 0; y < output.getHeight(); ++y)
        {
            OutputT alpha2 = (y == 0) ? (SQRT2 / static_cast<OutputT>(2)) : (OutputT{1.0});
            for (std::size_t x = 0; x < output.getWidth(); ++x)
            {
                OutputT sum{};
                OutputT alpha3 = (x == 0) ? (SQRT2 / static_cast<OutputT>(2)) : (OutputT{1.0});
                for (std::size_t inner_z = 0; inner_z < N3; ++inner_z)
                {
                    auto plane = input[inner_z];
                    for (std::size_t inner_y = 0; inner_y < plane.getHeight(); ++inner_y)
                    {
                        for (std::size_t inner_x = 0; inner_x < plane.getWidth(); ++inner_x)
                        {
                            auto l1 = (PI / (static_cast<OutputT>(2) * N1) * (static_cast<OutputT>(2) * static_cast<OutputT>(inner_x) + static_cast<OutputT>(1)) * static_cast<OutputT>(x));
                            auto l2 = (PI / (static_cast<OutputT>(2) * N2) * (static_cast<OutputT>(2) * static_cast<OutputT>(inner_y) + static_cast<OutputT>(1)) * static_cast<OutputT>(y));
                            auto l3 = (PI / (static_cast<OutputT>(2) * static_cast<OutputT>(N3)) * (static_cast<OutputT>(2) * static_cast<OutputT>(inner_z) + static_cast<OutputT>(1)) * static_cast<OutputT>(plane_index));
                            sum += static_cast<OutputT>(plane.at(inner_x, inner_y)) *
                                std::cos(l1) * std::cos(l2) * std::cos(l3);
                        }
                    }
                }
                output.at(x, y) = static_cast<OutputT>(8) * alpha1 * alpha2 * alpha3 * sum / (N1 * N2 * static_cast<OutputT>(N3));
            }
        }
        return output;
    }

    // dct3_one_plane template function implementation
    template<
        class ExecutionPolicy,
        image_random_access_range RangeT,
        typename ElementT = extract_image_element_t<std::ranges::range_value_t<RangeT>>,
        complex_or_floating_point OutputT = ElementT
    >
    requires std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>
    Image<OutputT> dct3_one_plane(
        ExecutionPolicy&& execution_policy,
        const RangeT& input,
        const std::size_t plane_index)
    {
        using ScalarT = get_scalar_type_t<ElementT>;
        const ScalarT PI{std::numbers::pi_v<ScalarT>};
        const ScalarT SQRT2{std::numbers::sqrt2_v<ScalarT>};

        const auto N1 = static_cast<OutputT>(input[0].getWidth());
        const auto N2 = static_cast<OutputT>(input[0].getHeight());
        const auto N3 = static_cast<OutputT>(std::ranges::size(input));
        const auto N3_size = std::ranges::size(input);
        
        const auto alpha1 = (plane_index == 0) ? (SQRT2 / static_cast<OutputT>(2)) : (OutputT{1.0});
        
        Image<OutputT> output(input[plane_index].getWidth(), input[plane_index].getHeight());

        // Standard algorithm leveraging the execution policy for outer dimension iteration
        std::for_each(
            std::forward<ExecutionPolicy>(execution_policy),
            std::views::iota(std::size_t{0}, output.getHeight()).begin(),
            std::views::iota(std::size_t{0}, output.getHeight()).end(),
            [&](const std::size_t y)
            {
                const OutputT alpha2 = (y == 0) ? (SQRT2 / static_cast<OutputT>(2)) : (OutputT{1.0});

                // OpenMP threading utilized alongside standard execution policies for extreme workloads
                #pragma omp parallel for
                for (std::ptrdiff_t x_idx = 0; x_idx < static_cast<std::ptrdiff_t>(output.getWidth()); ++x_idx)
                {
                    const std::size_t x = static_cast<std::size_t>(x_idx);
                    OutputT sum{};
                    const OutputT alpha3 = (x == 0) ? (SQRT2 / static_cast<OutputT>(2)) : (OutputT{1.0});

                    // Static hardware bounds are ideal here; variables dynamic bounds are used for software generalized scaling
                    for (std::size_t inner_z = 0; inner_z < N3_size; ++inner_z)
                    {
                        const auto& plane = input[inner_z];
                        for (std::size_t inner_y = 0; inner_y < plane.getHeight(); ++inner_y)
                        {
                            for (std::size_t inner_x = 0; inner_x < plane.getWidth(); ++inner_x)
                            {
                                const auto l1_term1 = (PI / (static_cast<OutputT>(2) * N1));
                                const auto l1_term2 = (static_cast<OutputT>(2) * static_cast<OutputT>(inner_x) + static_cast<OutputT>(1));
                                const auto l1 = l1_term1 * l1_term2 * static_cast<OutputT>(x);
                                
                                const auto l2_term1 = (PI / (static_cast<OutputT>(2) * N2));
                                const auto l2_term2 = (static_cast<OutputT>(2) * static_cast<OutputT>(inner_y) + static_cast<OutputT>(1));
                                const auto l2 = l2_term1 * l2_term2 * static_cast<OutputT>(y);
                                
                                const auto l3_term1 = (PI / (static_cast<OutputT>(2) * N3));
                                const auto l3_term2 = (static_cast<OutputT>(2) * static_cast<OutputT>(inner_z) + static_cast<OutputT>(1));
                                const auto l3 = l3_term1 * l3_term2 * static_cast<OutputT>(plane_index);
                                
                                sum += static_cast<OutputT>(plane.at(inner_x, inner_y)) *
                                       std::cos(l1) * std::cos(l2) * std::cos(l3);
                            }
                        }
                    }
                    output.at(x, y) = static_cast<OutputT>(8) * alpha1 * alpha2 * alpha3 * sum / (N1 * N2 * N3);
                }
            }
        );
        return output;
    }

    //  dct3 template function implementation
    template<
        image_random_access_range RangeT,
        typename ElementT = extract_image_element_t<std::ranges::range_value_t<RangeT>>,
        complex_or_floating_point OutputT = ElementT
    >
    std::vector<Image<OutputT>> dct3(const RangeT& input)
    {
        std::vector<Image<OutputT>> output;
        output.resize(input.size());
        for (std::size_t i = 0; i < input.size(); ++i)
        {
            output[i] = dct3_one_plane(input, i);
        }
        return output;
    }

    //  idct3_one_plane template function implementation
    template<
        image_random_access_range RangeT,
        complex_or_floating_point ElementT = extract_image_element_t<std::ranges::range_value_t<RangeT>>,
        complex_or_floating_point OutputT = ElementT
    >
    requires (std::convertible_to<get_scalar_type_t<OutputT>, OutputT> &&
              std::constructible_from<OutputT, const extract_image_element_t<std::ranges::range_value_t<RangeT>>&>)
    Image<OutputT> idct3_one_plane(const RangeT& input, const std::size_t plane_index)
    {
        using ScalarT = get_scalar_type_t<OutputT>;
        const auto N1 = static_cast<OutputT>(input[0].getWidth());
        const auto N2 = static_cast<OutputT>(input[0].getHeight());
        const auto N3 = std::ranges::size(input);
        return dct_detail::fill_plane_2d_omp<OutputT>(
            input[plane_index].getWidth(),
            input[plane_index].getHeight(),
            [&](const std::size_t x, const std::size_t y)
            {
                return dct_detail::compute_idct3_pixel<OutputT, ScalarT>(
                    input, x, y, plane_index, N1, N2, N3
                );
            }
        );
    }

    //  idct3_one_plane template function implementation (with ExecutionPolicy)
    template<
        class ExecutionPolicy,
        image_random_access_range RangeT,
        complex_or_floating_point ElementT = extract_image_element_t<std::ranges::range_value_t<RangeT>>,
        complex_or_floating_point OutputT = ElementT
    >
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
              std::convertible_to<get_scalar_type_t<OutputT>, OutputT> &&
              std::constructible_from<OutputT, const extract_image_element_t<std::ranges::range_value_t<RangeT>>&>)
    Image<OutputT> idct3_one_plane(
        ExecutionPolicy&& execution_policy,
        const RangeT& input,
        const std::size_t plane_index)
    {
        using ScalarT = get_scalar_type_t<OutputT>;
        const auto N1 = static_cast<OutputT>(input[0].getWidth());
        const auto N2 = static_cast<OutputT>(input[0].getHeight());
        const auto N3 = std::ranges::size(input);
        return dct_detail::fill_plane_2d_policy<ExecutionPolicy, OutputT>(
            std::forward<ExecutionPolicy>(execution_policy),
            input[plane_index].getWidth(),
            input[plane_index].getHeight(),
            [&](const std::size_t x, const std::size_t y)
            {
                return dct_detail::compute_idct3_pixel<OutputT, ScalarT>(
                    input, x, y, plane_index, N1, N2, N3
                );
            }
        );
    }

    //  idct3 template function implementation
    template<
        image_random_access_range RangeT,
        complex_or_floating_point ElementT = extract_image_element_t<std::ranges::range_value_t<RangeT>>,
        complex_or_floating_point OutputT = ElementT
    >
    requires (std::convertible_to<get_scalar_type_t<OutputT>, OutputT> &&
              std::constructible_from<OutputT, const extract_image_element_t<std::ranges::range_value_t<RangeT>>&>)
    std::vector<Image<OutputT>> idct3(const RangeT& input)
    {
        return dct_detail::transform_all_planes<OutputT>(
            input,
            [&](const std::size_t i) { return idct3_one_plane<RangeT, ElementT, OutputT>(input, i); }
        );
    }

    //  idct3 template function implementation
    template<
        class ExecutionPolicy,
        image_random_access_range RangeT,
        complex_or_floating_point ElementT = extract_image_element_t<std::ranges::range_value_t<RangeT>>,
        complex_or_floating_point OutputT = ElementT
    >
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
              std::convertible_to<get_scalar_type_t<OutputT>, OutputT> &&
              std::constructible_from<OutputT, const extract_image_element_t<std::ranges::range_value_t<RangeT>>&>)
    std::vector<Image<OutputT>> idct3(ExecutionPolicy&& execution_policy, const RangeT& input)
    {
        return dct_detail::transform_all_planes<OutputT>(
            input,
            [&](const std::size_t i)
            {
                return idct3_one_plane<const std::remove_cvref_t<ExecutionPolicy>&, RangeT, ElementT, OutputT>(
                    execution_policy, input, i);
            }
        );
    }

    //  dct2 template function implementation
    template<arithmetic ElementT = double, arithmetic OutputT = ElementT>
    constexpr static auto dct2(const Image<ElementT>& input)
    {
        using ComputeT = std::conditional_t<is_complex_data_v<ElementT>, std::complex<double>, double>;
        std::vector v{ input.template cast<ComputeT>() };
        return dct3_one_plane(v, 0);
    }

    //  dct2 template function implementation
    template<typename ElementT = double>
    requires((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>) || is_MultiChannel<ElementT>::value)
    constexpr static auto dct2(const Image<ElementT>& input)
    {
        return apply_each(input, [&](auto&& each_plane) { return dct2(each_plane); });
    }

    //  idct2 template function implementation
    template<arithmetic ElementT = double, arithmetic OutputT = ElementT>
    constexpr static auto idct2(Image<ElementT> input)
    {
        using ComputeT = std::conditional_t<is_complex_data_v<ElementT>, std::complex<double>, double>;
        std::vector v{ input.template cast<ComputeT>() };
        return idct3_one_plane(v, 0);
    }

    //  idct2 template function implementation
    template<typename ElementT = double>
    requires((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>) || is_MultiChannel<ElementT>::value)
    constexpr static auto idct2(const Image<ElementT>& input)
    {
        return apply_each(input, [&](auto&& each_plane) { return idct2(each_plane); });
    }

    namespace image_math_detail
    {
        template<typename T>
        inline constexpr bool is_multichannel_pixel_v =
            std::same_as<T, RGB> ||
            std::same_as<T, RGB_DOUBLE> ||
            std::same_as<T, HSV> ||
            std::same_as<T, YCbCr> ||
            std::same_as<T, YCoCg> ||
            std::same_as<T, YCoCgR> ||
            is_MultiChannel<T>::value;

        template<typename T>
        struct unary_leaf_pixel
        {
            using type = T;
        };

        template<typename T>
        requires is_multichannel_pixel_v<T>
        struct unary_leaf_pixel<T>
            : unary_leaf_pixel<std::remove_cvref_t<decltype(std::declval<const T&>().channels[0])>>
        {
        };

        template<typename T>
        using unary_leaf_pixel_t = typename unary_leaf_pixel<T>::type;

        template<typename ElementT, typename ScalarOp>
        requires detail::valid_pixelwise_op<1, ScalarOp&, unary_leaf_pixel_t<ElementT>>
        [[nodiscard]] constexpr auto apply_image_unary(const Image<ElementT>& input, ScalarOp&& op)
        {
            if constexpr (is_multichannel_pixel_v<ElementT>)
            {
                return apply_each(input, [&op](const auto& plane)
                {
                    return apply_image_unary(plane, op);
                });
            }
            else
            {
                return pixelwise_transform(std::forward<ScalarOp>(op), input);
            }
        }

        template<class ExecutionPolicy, typename ElementT, typename ScalarOp>
        requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
                  detail::valid_pixelwise_op<1, ScalarOp&, unary_leaf_pixel_t<ElementT>>)
        [[nodiscard]] constexpr auto apply_image_unary(ExecutionPolicy&& policy, const Image<ElementT>& input, ScalarOp&& op)
        {
            if constexpr (is_multichannel_pixel_v<ElementT>)
            {
                const auto& pol = policy;
                return apply_each(input, [&pol, &op](const auto& plane)
                {
                    return apply_image_unary(pol, plane, op);
                });
            }
            else
            {
                return pixelwise_transform(std::forward<ExecutionPolicy>(policy), std::forward<ScalarOp>(op), input);
            }
        }
    }

    //  abs template function implementation
    template<class ElementT = double>
    constexpr static auto abs(const Image<ElementT>& input)
    {
        return pixelwise_transform([](auto&& element) { return abs(element); }, input);
    }

    //  abs template function implementation
    template<class ExPo, class ElementT = double>
    requires ((std::is_execution_policy_v<std::remove_cvref_t<ExPo>>) and
              !(std::same_as<ElementT, RGB>) and !(std::same_as<ElementT, RGB_DOUBLE>) and !(std::same_as<ElementT, HSV>) and !is_MultiChannel<ElementT>::value)
    constexpr static auto abs(ExPo&& execution_policy, const Image<ElementT>& input)
    {
        return pixelwise_transform(
            std::forward<ExPo>(execution_policy),
            [&](auto&& element)
            {
                return abs(std::forward<ExPo>(execution_policy), element);
            },
            input
        );
    }

    //  abs template function implementation
    template<class InputT>
    requires((std::same_as<InputT, RGB>) || (std::same_as<InputT, RGB_DOUBLE>) || (std::same_as<InputT, HSV>) || is_MultiChannel<InputT>::value)
    constexpr static auto abs(const Image<InputT>& input)
    {
        return apply_each(input, [&](auto&& planes) { return abs(planes); });
    }

    //  abs template function implementation
    template<class ExPo, class InputT>
    requires((std::same_as<InputT, RGB>) || (std::same_as<InputT, RGB_DOUBLE>) || (std::same_as<InputT, HSV>) || is_MultiChannel<InputT>::value) and
            (std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr static auto abs(ExPo&& execution_policy, const Image<InputT>& input)
    {
        return apply_each(input, [&](auto&& planes) { return abs(std::forward<ExPo>(execution_policy), planes); });
    }

    //  difference template function implementation
    template<arithmetic ElementT = double>
    constexpr static auto difference(const Image<ElementT>& input1, const Image<ElementT>& input2)
    {
        return pixelwise_transform([](auto&& element1, auto&& element2)
            {
                if (element1 > element2)
                    return element1 - element2;
                return element2 - element1;
            }, input1, input2);
    }

    //  difference Template Function Implementation
    template<class InputT>
    requires((std::same_as<InputT, RGB>) || (std::same_as<InputT, RGB_DOUBLE>) || (std::same_as<InputT, HSV>) || is_MultiChannel<InputT>::value)
    constexpr static auto difference(const Image<InputT>& input1, const Image<InputT>& input2)
    {
        return pixelwise_transform(
            [](InputT element1, InputT element2)
            {
                InputT output;
                for(std::size_t channel_index = 0; channel_index < 3; ++channel_index)
                {
                    output.channels[channel_index] =
                        (element1.channels[channel_index] > element2.channels[channel_index]) ?
                        (element1.channels[channel_index] - element2.channels[channel_index]) :
                        (element2.channels[channel_index] - element1.channels[channel_index]);
                }
                return output;
            }, input1, input2);
    }

    //  difference Template Function Implementation
    template<class ExPo, std::ranges::input_range RangeT>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr static auto difference(ExPo&& execution_policy, const RangeT& input1, const RangeT& input2)
    {
        if (input1.size() != input2.size())
        {
            throw std::runtime_error("Size mismatched!");
        }
        std::vector<std::ranges::range_value_t<RangeT>> difference_vector(input1.size());
        std::transform(
            std::forward<ExPo>(execution_policy),
            std::ranges::cbegin(input1),
            std::ranges::cend(input1),
            std::ranges::cbegin(input2),
            std::ranges::begin(difference_vector),
            [&](auto&& element1, auto&& element2)
            {
                if (element1 > element2)
                {
                    return element1 - element2;
                }
                return element2 - element1;
            }
        );
        return difference_vector;
    }

    //  manhattan_distance Template Function Implementation
    //  https://codereview.stackexchange.com/q/270857/231235
    template<arithmetic ElementT = double, arithmetic OutputT = double>
    constexpr static auto manhattan_distance(const Image<ElementT>& input1, const Image<ElementT>& input2)
    {
        if(input1.getSize() != input2.getSize())
        {
            throw std::runtime_error("Size mismatched!");
        }
        return recursive_reduce(difference(input1, input2).getImageData(), OutputT{});
    }

    //  manhattan_distance Template Function Implementation for RGB, RGB_DOUBLE and HSV
    template<typename ElementT>
    requires ((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>))
    constexpr static auto manhattan_distance(const Image<ElementT>& input1, const Image<ElementT>& input2)
    {
        if(input1.getSize() != input2.getSize())
        {
            throw std::runtime_error("Size mismatched!");
        }
        return apply_each_single_output(3, input1, input2, [&](auto&& each_plane1, auto&& each_plane2) { return manhattan_distance(each_plane1, each_plane2); });
    }

    //  euclidean_distance Template Function Implementation
    template <arithmetic OutputT = double, typename T, std::size_t N>
    constexpr static OutputT euclidean_distance(const std::array<T, N>& p1, const std::array<T, N>& p2)
    {
        std::array<OutputT, N> diff;
        std::transform(p1.begin(), p1.end(), p2.begin(), diff.begin(), std::minus<OutputT>());
        return std::sqrt(std::inner_product(diff.begin(), diff.end(), diff.begin(), OutputT{}));
    }

    //  euclidean_distance Template Function Implementation (with Execution Policy)
    template<
        arithmetic OutputT = double,
        class ExPo,
        typename T,
        std::size_t N
    >
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr static OutputT euclidean_distance(ExPo&& execution_policy, const std::array<T, N>& p1, const std::array<T, N>& p2)
    {
        std::array<OutputT, N> diff;
        std::transform(std::forward<ExPo>(execution_policy), p1.begin(), p1.end(), p2.begin(), diff.begin(), std::minus<OutputT>());
        return std::sqrt(std::inner_product(diff.begin(), diff.end(), diff.begin(), OutputT{}));
    }

    struct squared_euclidean_distance
    {
        /**
         * squared_euclidean_distance Template Function Implementation (with execution policy)
         * @brief Calculates the squared Euclidean distance between two ranges of numbers. (with execution policy)
         *
         * This version uses a C++17 execution policy for potential parallelization. It is constrained
         * to ranges that support at least forward iterators, as required by parallel algorithms.
         *
         * @tparam ExecutionPolicy The type of the execution policy (e.g., std::execution::par).
         * @tparam R1 The type of the first range.
         * @tparam R2 The type of the second range.
         * @param execution_policy The execution policy to use for the calculation.
         * @param range1 The first range of numbers.
         * @param range2 The second range of numbers.
         * @return The squared Euclidean distance between the two ranges.
         * @throws std::runtime_error if the ranges have different sizes.
         */
        template <
            class ExecutionPolicy,
            std::ranges::forward_range R1,
            std::ranges::forward_range R2,
            typename F = std::plus<>
        >
        requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
                arithmetic<std::ranges::range_value_t<R1>> &&
                std::same_as<std::ranges::range_value_t<R1>, std::ranges::range_value_t<R2>>)
        auto operator()(
            ExecutionPolicy&& execution_policy,
            const R1& range1,
            const R2& range2,
            F f = {})
        {
            using ValueType = std::ranges::range_value_t<R1>;
            using ResultType = get_underlying_real_type_t<ValueType>;

            if (std::ranges::distance(range1) != std::ranges::distance(range2))
            {
                throw std::runtime_error("Ranges must have the same size for Euclidean distance calculation.");
            }

            return std::transform_reduce(
                std::forward<ExecutionPolicy>(execution_policy),
                std::ranges::cbegin(range1),
                std::ranges::cend(range1),
                std::ranges::cbegin(range2),
                ResultType{ 0 },
                f,
                [](const ValueType& val1, const ValueType& val2)
                {
                    const auto diff = val1 - val2;
                    if constexpr (is_complex<ValueType>::value)
                    {
                        // For complex numbers, squared distance is the norm (squared magnitude).
                        return std::norm(diff);
                    }
                    else
                    {
                        return diff * diff;
                    }
                });
        }
        
        /**
         * squared_euclidean_distance Template Function Implementation (without execution policy)
         * @brief Calculates the squared Euclidean distance between two ranges of numbers. (Sequential Version)
         *
         * This sequential version is more general and works with any input_range.
         *
         * @tparam R1 The type of the first range.
         * @tparam R2 The type of the second range.
         * @param range1 The first range of numbers.
         * @param range2 The second range of numbers.
         * @return The squared Euclidean distance between the two ranges.
         * @throws std::runtime_error if the ranges have different sizes.
         */
        template <
            std::ranges::input_range R1,
            std::ranges::input_range R2,
            typename F = std::plus<>
        >
        requires(arithmetic<std::ranges::range_value_t<R1>> &&
                std::same_as<std::ranges::range_value_t<R1>, std::ranges::range_value_t<R2>>)
        constexpr auto operator()(
            const R1& range1,
            const R2& range2,
            F f = {})
        {
            // For input_range, a manual loop is the most reliable approach, as std::distance can be O(n)
            // and we need to iterate anyway.
            using ValueType = std::ranges::range_value_t<R1>;
            using ResultType = get_underlying_real_type_t<ValueType>;
            ResultType sum_of_squares{};

            auto it1 = std::ranges::cbegin(range1);
            auto const end1 = std::ranges::cend(range1);
            auto it2 = std::ranges::cbegin(range2);
            auto const end2 = std::ranges::cend(range2);

            while (it1 != end1 && it2 != end2)
            {
                const auto diff = *it1 - *it2;
                if constexpr (is_complex<ValueType>::value)
                {
                    sum_of_squares = std::invoke(f, sum_of_squares, std::norm(diff));
                }
                else
                {
                    sum_of_squares = std::invoke(f, sum_of_squares, diff * diff);
                }
                ++it1;
                ++it2;
            }

            // Ensure both ranges were fully traversed. If not, they had different lengths.
            if (it1 != end1 || it2 != end2)
            {
                throw std::runtime_error("Ranges must have the same size for Euclidean distance calculation.");
            }

            return sum_of_squares;
        }
    };

    /**
     * euclidean_distance Template Function Implementation (with Execution Policy)
     * @brief Calculates the Euclidean distance between two ranges of numbers. (Parallel Version)
     *
     * This function is a convenience wrapper that computes the square root of the result from
     * the squared_euclidean_distance function.
     */
    template <
        class ExecutionPolicy,
        std::ranges::forward_range R1,
        std::ranges::forward_range R2>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
             arithmetic<std::ranges::range_value_t<R1>> &&
             std::same_as<std::ranges::range_value_t<R1>, std::ranges::range_value_t<R2>>)
    constexpr auto euclidean_distance(
        ExecutionPolicy&& execution_policy,
        const R1& range1,
        const R2& range2)
    {
        // To maintain precision, cast to a high-precision float type before sqrt
        using ValueType = std::ranges::range_value_t<R1>;
        using RealType = get_underlying_real_type_t<ValueType>;
        using PromotedType = std::conditional_t<std::is_floating_point_v<RealType>, RealType, double>;

        const auto sq_dist = squared_euclidean_distance(std::forward<ExecutionPolicy>(execution_policy), range1, range2);
        return std::sqrt(static_cast<PromotedType>(sq_dist));
    }

    /**
     * euclidean_distance Template Function Implementation (without Execution Policy)
     * @brief Calculates the Euclidean distance between two ranges of numbers. (Sequential Version)
     */
    template <
        std::ranges::input_range R1,
        std::ranges::input_range R2>
    requires(arithmetic<std::ranges::range_value_t<R1>> &&
             std::same_as<std::ranges::range_value_t<R1>, std::ranges::range_value_t<R2>>)
    constexpr auto euclidean_distance(
        const R1& range1,
        const R2& range2)
    {
        using ValueType = std::ranges::range_value_t<R1>;
        using RealType = get_underlying_real_type_t<ValueType>;
        using PromotedType = std::conditional_t<std::is_floating_point_v<RealType>, RealType, double>;

        const auto sq_dist = squared_euclidean_distance(range1, range2);
        return std::sqrt(static_cast<PromotedType>(sq_dist));
    }

    //  euclidean_distance Template Function Implementation (with Execution Policy)
    template<
        arithmetic OutputT = double,
        class ExPo,
        arithmetic ElementT1 = double,
        arithmetic ElementT2 = double
        >
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr static auto euclidean_distance(
        ExPo&& execution_policy,
        const Image<ElementT1>& input1,
        const Image<ElementT2>& input2,
        const OutputT output = 0.0
        )
    {
        if (input1.getSize() != input2.getSize())
        {
            throw std::runtime_error("Size mismatched!");
        }
        return std::sqrt(two_input_map_reduce(std::forward<ExPo>(execution_policy), input1.getImageData(), input2.getImageData(), OutputT{},
            [&](auto&& element1, auto&& element2) {
                return std::pow(element1 - element2, 2.0);
            }));
    }

    //  euclidean_distance Template Function Implementation
    template<
        arithmetic OutputT = double,
        arithmetic ElementT1 = double,
        arithmetic ElementT2 = double
        >
    constexpr static auto euclidean_distance(
        const Image<ElementT1>& input1,
        const Image<ElementT2>& input2,
        const OutputT output = 0.0
        )
    {
        return euclidean_distance(std::execution::seq, input1, input2, output);
    }

    //  euclidean_distance Template Function Implementation for multiple channel image
    template<
        class ExPo,
        class ElementT1,
        class ElementT2
        >
    requires((std::same_as<ElementT1, RGB>) || (std::same_as<ElementT1, RGB_DOUBLE>) || (std::same_as<ElementT1, HSV>)) and
            ((std::same_as<ElementT2, RGB>) || (std::same_as<ElementT2, RGB_DOUBLE>) || (std::same_as<ElementT2, HSV>)) and
            (std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr static auto euclidean_distance(
        ExPo&& execution_policy,
        const Image<ElementT1>& input1,
        const Image<ElementT2>& input2
        )
    {
        return sqrt(execution_policy, two_input_map_reduce(std::forward<ExPo>(execution_policy), input1.getImageData(), input2.getImageData(), MultiChannel<double>{},
            [&](auto&& element1, auto&& element2) {
                return pow(execution_policy, element1 - element2, 2.0);
            }));
    }

    //  euclidean_distance Template Function Implementation for multiple channel image
    template<
        class ExPo,
        class ElementT1,
        class ElementT2,
        std::size_t Size
        >
    constexpr static auto euclidean_distance(
        ExPo&& execution_policy,
        const Image<MultiChannel<ElementT1, Size>>& input1,
        const Image<MultiChannel<ElementT2, Size>>& input2
        )
    {
        return sqrt(std::forward<ExPo>(execution_policy), two_input_map_reduce(std::forward<ExPo>(execution_policy), input1.getImageData(), input2.getImageData(), MultiChannel<ElementT1, Size>{},
            [&](auto&& element1, auto&& element2) {
                return pow(execution_policy, element1 - element2, 2.0);
            }));
    }

    //  euclidean_distance Template Function Implementation for multiple channel image
    template<
        class ElementT1,
        class ElementT2
        >
    requires((std::same_as<ElementT1, RGB>) || (std::same_as<ElementT1, RGB_DOUBLE>) || (std::same_as<ElementT1, HSV>) || (is_MultiChannel<ElementT1>::value)) and
            ((std::same_as<ElementT2, RGB>) || (std::same_as<ElementT2, RGB_DOUBLE>) || (std::same_as<ElementT2, HSV>) || (is_MultiChannel<ElementT2>::value))
    constexpr static auto euclidean_distance(
        const Image<ElementT1>& input1,
        const Image<ElementT2>& input2
        )
    {
        return euclidean_distance(std::execution::seq, input1, input2);
    }

    template<arithmetic ElementT = double, arithmetic ExpT = double>
    constexpr static auto pow(const Image<ElementT>& input, ExpT exp)
    {
        return pixelwise_transform([&](auto&& element) { return std::pow(element, exp); }, input);
    }

    //  pow template function implementation
    template<class ExPo, arithmetic ElementT = double, arithmetic ExpT = double>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr static auto pow(ExPo&& execution_policy, const Image<ElementT>& input, ExpT exp)
    {
        return pixelwise_transform(std::forward<ExPo>(execution_policy), [&](auto&& element) { return std::pow(element, exp); }, input);
    }

    //  pow template function implementation
    template<class InputT, arithmetic ExpT = double>
    requires((std::same_as<InputT, RGB>) || (std::same_as<InputT, RGB_DOUBLE>) || (std::same_as<InputT, HSV>) || is_MultiChannel<InputT>::value)
    constexpr static auto pow(const Image<InputT>& input, ExpT exp)
    {
        return apply_each(input, [&](auto&& planes) { return pow(planes, exp); });
    }

    //  pow template function implementation
    template<class ExPo, class InputT, arithmetic ExpT = double>
    requires((std::same_as<InputT, RGB>) || (std::same_as<InputT, RGB_DOUBLE>) || (std::same_as<InputT, HSV>) || is_MultiChannel<InputT>::value) and
            (std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr static auto pow(ExPo&& execution_policy, const Image<InputT>& input, ExpT exp)
    {
        return apply_each(input, [&](auto&& planes) { return pow(std::forward<ExPo>(execution_policy), planes, exp); });
    }

    //  sum template function implementation
    template<typename ElementT = double, typename F = std::plus<std::common_type_t<ElementT, ElementT>>>
    requires(std::regular_invocable<F, ElementT, ElementT>)
    constexpr static auto sum(const Image<ElementT>& input, F f = {})
    {
        auto image_data = input.getImageData();
        return std::reduce(std::ranges::cbegin(image_data), std::ranges::cend(image_data), ElementT{}, f);
    }

    //  sum template function implementation with execution policy
    template<class ExecutionPolicy, typename ElementT = double, typename F = std::plus<std::common_type_t<ElementT, ElementT>>>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
              std::regular_invocable<F, ElementT, ElementT>)
    constexpr static auto sum(ExecutionPolicy&& execution_policy, const Image<ElementT>& input, F f = {})
    {
        auto image_data = input.getImageData();
        return std::reduce(std::forward<ExecutionPolicy>(execution_policy), std::ranges::cbegin(image_data), std::ranges::cend(image_data), ElementT{}, f);
    }

    // mean template function implementation
    template<
        typename ElementT = double,
        typename F_PLUS = std::plus<>,
        typename F_DIVIDES = std::divides<>
    >
    requires (
        std::regular_invocable<F_PLUS, ElementT, ElementT> and
        std::regular_invocable<F_DIVIDES, ElementT, std::conditional_t<std::is_floating_point_v<ElementT>, ElementT, double>>
    )
    constexpr static auto mean(
        const Image<ElementT>& input,
        F_PLUS f_plus = {},
        F_DIVIDES f_divides = {}
    )
    {
        // Determine the optimal floating-point type to ensure maximum precision
        using PrecisionT = std::conditional_t<std::is_floating_point_v<ElementT>, ElementT, double>;
        
        // Cast the count to avoid integer division truncation using brace initialization
        PrecisionT divisor{ static_cast<PrecisionT>(input.count()) };
        
        return std::invoke(f_divides, sum(input, f_plus), divisor);
    }

    //  mean template function implementation
    template<
        class ExecutionPolicy,
        typename ElementT = double,
        typename F_PLUS = std::plus<>,
        typename F_DIVIDES = std::divides<>
    >
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> and
             std::regular_invocable<F_PLUS, ElementT, ElementT> and
             std::regular_invocable<F_DIVIDES, ElementT, std::conditional_t<std::is_floating_point_v<ElementT>, ElementT, double>>
    )
    constexpr static auto mean(
        ExecutionPolicy&& execution_policy,
        const Image<ElementT>& input,
        F_PLUS f_plus = {},
        F_DIVIDES f_divides = {}
    )
    {
        // Determine the optimal floating-point type to ensure maximum precision
        using PrecisionT = std::conditional_t<std::is_floating_point_v<ElementT>, ElementT, double>;
        
        // Cast the count to avoid integer division truncation using brace initialization
        PrecisionT divisor{ static_cast<PrecisionT>(input.count()) };
        
        return std::invoke(f_divides, sum(std::forward<ExecutionPolicy>(execution_policy), input, f_plus), divisor);
    }

    //  min template function implementation
    template<std::totally_ordered ElementT = double>
    constexpr static auto min(const Image<ElementT>& input)
    {
        return std::ranges::min(input.getImageData());
    }

    //  min template function implementation
    template<class ElementT = RGB>
    requires ((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>) || is_MultiChannel<ElementT>::value)
    constexpr static auto min(const Image<ElementT>& input)
    {
        return apply_each_single_output(3, input, [&](auto&& each_plane) { return min(each_plane); });
    }

    //  max template function implementation
    template<std::totally_ordered ElementT = double>
    constexpr static auto max(const Image<ElementT>& input)
    {
        return std::ranges::max(input.getImageData());
    }

    //  max template function implementation
    template<class ElementT = RGB>
    requires ((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>) || is_MultiChannel<ElementT>::value)
    constexpr static auto max(const Image<ElementT>& input)
    {
        return apply_each_single_output(3, input, [&](auto&& each_plane) { return max(each_plane); });
    }

    //  minmax template function implementation
    template<std::totally_ordered ElementT = double>
    constexpr static auto minmax(const Image<ElementT>& input)
    {
        return std::ranges::minmax(input.getImageData());
    }

    //  count template function implementation
    template<typename ElementT>
    requires(std::equality_comparable<ElementT>)
    constexpr static auto count(const Image<ElementT>& input, const std::type_identity_t<ElementT>& target)
    {
        return std::ranges::count(input.getImageData(), target);
    }

    //  count template function implementation (Execution Policy)
    template <class ExPo, class ElementT, class TargetT>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExPo>> and
              (requires(const ElementT& e, const std::remove_cvref_t<TargetT>& t) { { e == t } -> std::convertible_to<bool>; }))
    constexpr static auto count(ExPo&& execution_policy, const Image<ElementT>& input, TargetT&& target)
    {
        const auto& image_data = input.getImageData();
        return std::count(
            std::forward<ExPo>(execution_policy),
            std::ranges::cbegin(image_data),
            std::ranges::cend(image_data),
            std::forward<TargetT>(target)
        );
    }

    // ------------------------------------------------------------------------------------
    //  Replace Template Function Implementations
    // ------------------------------------------------------------------------------------

    //  replace template function implementation (Execution Policy)
    template<class ExPo, class ElementT>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExPo>> && std::equality_comparable<ElementT>)
    constexpr static auto replace(ExPo&& execution_policy, const Image<ElementT>& input, const std::type_identity_t<ElementT> target, const std::type_identity_t<ElementT> new_val)
    {
        // Deep copy the original image structure to safely mutate the output
        Image<ElementT> result = input;
    
        // C++20 Metaprogramming Firewall: Dispatch to SIMD-optimized std::replace ONLY if mutable vector access is natively available
        if constexpr (requires { std::replace(std::forward<ExPo>(execution_policy), std::ranges::begin(result.getImageData()), std::ranges::end(result.getImageData()), target, new_val); })
        {
            std::replace(std::forward<ExPo>(execution_policy), std::ranges::begin(result.getImageData()), std::ranges::end(result.getImageData()), target, new_val);
        }
        else
        {
            auto indices = std::views::iota(std::size_t{0}, result.count());
            std::for_each(
                std::forward<ExPo>(execution_policy), 
                std::ranges::begin(indices), 
                std::ranges::end(indices),
                [&](const std::size_t idx)
                {
                    if (result.get(idx) == target)
                    {
                        result.set(idx, new_val);
                    }
                }
            );
        }
        return result;
    }

    //  replace template function implementation (Sequential Default)
    template<class ElementT>
    requires(std::equality_comparable<ElementT>)
    constexpr static Image<ElementT> replace(const Image<ElementT>& input, const std::type_identity_t<ElementT> target, const std::type_identity_t<ElementT> new_val)
    {
        return replace(std::execution::seq, input, target, new_val);
    }

    //  unique_value template function implementation
    template<typename ElementT>
    constexpr static bool unique_value(const Image<ElementT>& input, ElementT target)
    {
        return count(input, target) == 1;
    }

    //  butterworth_fisheye template function implementation
    template<arithmetic ElementT, std::floating_point FloatingType = double>
    constexpr static auto butterworth_fisheye(const Image<ElementT>& input, ElementT D0, ElementT N)
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        
        Image<ElementT> output(input.getWidth(), input.getHeight());
        for (std::size_t y = 0; y < input.getHeight(); ++y)
        {
            for (std::size_t x = 0; x < input.getWidth(); ++x)
            {
                FloatingType distance_x = x - static_cast<FloatingType>(input.getWidth()) / 2.0;
                FloatingType distance_y = y - static_cast<FloatingType>(input.getHeight()) / 2.0;
                FloatingType distance = std::hypot(distance_x, distance_y);
                FloatingType angle = std::atan2(distance_y, distance_x);
                FloatingType weight = 1 / std::pow((1 + std::pow(distance / D0, 2 * N)), 0.5);
                FloatingType new_distance = distance * weight;
                FloatingType new_distance_x = new_distance * std::cos(angle);
                FloatingType new_distance_y = new_distance * std::sin(angle);
                output.at(
                    static_cast<std::size_t>(new_distance_x + static_cast<FloatingType>(input.getWidth()) / 2.0),
                    static_cast<std::size_t>(new_distance_y + static_cast<FloatingType>(input.getHeight()) / 2.0)) = 
                    input.at(x, y);
            }
        }
        return output;
    }

    // GaussianFisheyeInverseRootFinder struct implementation
    // Functor used as a default lambda object for finding the inverse root
    template <std::floating_point FloatingType = double>
    struct GaussianFisheyeInverseRootFinder
    {
        constexpr FloatingType operator()(const FloatingType r_out, const FloatingType D0) const
        {
            if (r_out <= static_cast<FloatingType>(0.0))
            {
                return static_cast<FloatingType>(0.0);
            }

            FloatingType low = static_cast<FloatingType>(0.0);
            FloatingType high = D0;
            
            // The maximum output radius is reached at R_in = D0
            const FloatingType max_r_out = D0 * std::exp(static_cast<FloatingType>(-0.5));

            if (r_out >= max_r_out)
            {
                return D0;
            }

            // Binary search to find R_in for maximum precision
            for (std::size_t iter = 0; iter < 50; ++iter)
            {
                FloatingType mid = low + (high - low) / static_cast<FloatingType>(2.0);
                FloatingType f_mid = mid * std::exp(-(mid * mid) / (static_cast<FloatingType>(2.0) * D0 * D0));

                if (f_mid < r_out)
                {
                    low = mid;
                }
                else
                {
                    high = mid;
                }
            }
            
            return low + (high - low) / static_cast<FloatingType>(2.0);
        }
    };

    // FisheyePixelMapper struct implementation
    // Functor to handle the core pixel mapping logic, reusable across multi-threading implementations
    template <typename ElementT, std::floating_point FloatingType, typename RootFinder>
    requires(std::invocable<RootFinder, FloatingType, FloatingType>)
    struct FisheyePixelMapper
    {
        const Image<ElementT>& input;
        Image<ElementT>& output;
        FloatingType D0;
        RootFinder root_finder;

        constexpr void operator()(const std::size_t x, const std::size_t y) const
        {
            FloatingType distance_x = static_cast<FloatingType>(x) - static_cast<FloatingType>(output.getWidth()) / static_cast<FloatingType>(2.0);
            FloatingType distance_y = static_cast<FloatingType>(y) - static_cast<FloatingType>(output.getHeight()) / static_cast<FloatingType>(2.0);
            FloatingType r_out = std::hypot(distance_x, distance_y);

            FloatingType r_in = root_finder(r_out, D0);

            FloatingType scale = (r_out == static_cast<FloatingType>(0.0)) ? static_cast<FloatingType>(1.0) : (r_in / r_out);

            FloatingType in_x_f = distance_x * scale + static_cast<FloatingType>(input.getWidth()) / static_cast<FloatingType>(2.0);
            FloatingType in_y_f = distance_y * scale + static_cast<FloatingType>(input.getHeight()) / static_cast<FloatingType>(2.0);

            auto in_x = static_cast<std::size_t>(std::round(in_x_f));
            auto in_y = static_cast<std::size_t>(std::round(in_y_f));

            if (in_x < input.getWidth() && in_y < input.getHeight())
            {
                output.at_without_boundary_check(x, y) = input.at_without_boundary_check(in_x, in_y);
            }
        }
    };

    //  gaussian_fisheye template function implementation (Execution Policy Overload)
    //  Reference: https://codereview.stackexchange.com/q/291059/231235
    template<
        class ExecutionPolicy,
        arithmetic ElementT,
        std::floating_point FloatingType = double,
        typename RootFinder = GaussianFisheyeInverseRootFinder<FloatingType>,
        typename FisheyePixelMapperT = FisheyePixelMapper<ElementT, FloatingType, RootFinder>
    >
    requires std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
             std::invocable<RootFinder, FloatingType, FloatingType>
    constexpr static auto gaussian_fisheye(
        ExecutionPolicy&& policy,
        const Image<ElementT>& input,
        const FloatingType D0,
        RootFinder root_finder = GaussianFisheyeInverseRootFinder<FloatingType>{}
    )
    {
        if (input.getDimensionality() != 2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }

        Image<ElementT> output(input.getWidth(), input.getHeight());
        
        std::vector<std::size_t> indices(output.count());
        std::ranges::iota(indices, 0);

        FisheyePixelMapperT mapper{input, output, D0, root_finder};

        std::for_each(
            std::forward<ExecutionPolicy>(policy),
            std::ranges::begin(indices),
            std::ranges::end(indices),
            [&](const std::size_t index)
            {
                const std::size_t x = index % output.getWidth();
                const std::size_t y = index / output.getWidth();
                mapper(x, y);
            }
        );

        return output;
    }

    //  gaussian_fisheye template function implementation (OpenMP default fallback)
    template<
        arithmetic ElementT,
        std::floating_point FloatingType = double,
        typename RootFinder = GaussianFisheyeInverseRootFinder<FloatingType>
    >
    requires std::invocable<RootFinder, FloatingType, FloatingType>
    inline static auto gaussian_fisheye(
        const Image<ElementT>& input,
        const FloatingType D0,
        RootFinder root_finder = GaussianFisheyeInverseRootFinder<FloatingType>{}
    )
    {
        if (input.getDimensionality() != 2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }

        Image<ElementT> output(input.getWidth(), input.getHeight());
        
        FisheyePixelMapper<ElementT, FloatingType, RootFinder> mapper{input, output, D0, root_finder};

        #pragma omp parallel for collapse(2)
        for (std::ptrdiff_t y = 0; y < static_cast<std::ptrdiff_t>(output.getHeight()); ++y)
        {
            for (std::ptrdiff_t x = 0; x < static_cast<std::ptrdiff_t>(output.getWidth()); ++x)
            {
                mapper(static_cast<std::size_t>(x), static_cast<std::size_t>(y));
            }
        }

        return output;
    }

    //  gaussian_fisheye template function implementation for the types other than std::floating_point
    template<arithmetic ElementT, std::integral T = int>
    constexpr static auto gaussian_fisheye(const Image<ElementT>& input, T D0)
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        return gaussian_fisheye(input, static_cast<double>(D0));
    }

    //  gaussian_fisheye template function implementation
    template<typename ElementT, class FloatingType = double>
    requires ((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>))
    constexpr static auto gaussian_fisheye(const Image<ElementT>& input, FloatingType D0)
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        return apply_each(input, [&](auto&& planes) { return gaussian_fisheye(planes, D0); });
    }

    //  paste2D template function implementation
    template<typename ElementT>
    constexpr static auto paste2D(
        const Image<ElementT>& background,
        const Image<ElementT>& target,
        const std::size_t x_location,
        const std::size_t y_location,
        const ElementT default_value = ElementT{})
    {
        return paste2D(std::execution::seq, background, target, x_location, y_location, default_value);
    }

    //  paste2D template function implementation (with execution policy)
    //  Test: https://godbolt.org/z/5hjns1nGP
    template<class ExecutionPolicy, typename ElementT>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr static auto paste2D(
        ExecutionPolicy&& execution_policy,
        const Image<ElementT>& background,
        const Image<ElementT>& target,
        const std::size_t x_location,
        const std::size_t y_location,
        const ElementT default_value = ElementT{})
    {
        if (background.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        if (target.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        if((background.getWidth() >= target.getWidth() + x_location) &&
           (background.getHeight() >= target.getHeight() + y_location))
        {
            auto output = background;
            for (std::size_t y = 0; y < target.getHeight(); ++y)
            {
                for (std::size_t x = 0; x < target.getWidth(); ++x)
                {
                    output.at_without_boundary_check(x_location + x, y_location + y) = target.at_without_boundary_check(x, y);
                }
            }
            return output;
        }
        else
        {
            std::vector<ElementT> data;
            auto xsize = (background.getWidth() >= target.getWidth() + x_location)?
                    background.getWidth():
                    (target.getWidth() + x_location);
            auto ysize = (background.getHeight() >= target.getHeight() + y_location)?
                    background.getHeight():
                    (target.getHeight() + y_location);
            data.resize(xsize * ysize);
            std::fill(std::forward<ExecutionPolicy>(execution_policy), std::ranges::begin(data), std::ranges::end(data), default_value);
            Image<ElementT> output(data, xsize, ysize);
            for (std::size_t y = 0; y < background.getHeight(); ++y)
            {
                for (std::size_t x = 0; x < background.getWidth(); ++x)
                {
                    output.at_without_boundary_check(x, y) = background.at_without_boundary_check(x, y);
                }
            }
            for (std::size_t y = 0; y < target.getHeight(); ++y)
            {
                for (std::size_t x = 0; x < target.getWidth(); ++x)
                {
                    output.at_without_boundary_check(x_location + x, y_location + y) = target.at_without_boundary_check(x, y);
                }
            }
            return output;
        }
    }

    //  rotate_detail template function implementation
    //  rotate_detail template function performs image rotation between 0° to 90°
    template<arithmetic ElementT, arithmetic FloatingType = double>
    constexpr static auto rotate_detail(const Image<ElementT>& input, FloatingType radians)
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        //  if 0° rotation case
        if (radians == 0)
        {
            return input;
        }
        //  if 90° rotation case
        if(radians == std::numbers::pi_v<long double> / 2.0)
        {
            Image<ElementT> output(input.getHeight(), input.getWidth());
            for (std::size_t y = 0; y < input.getHeight(); ++y)
            {
                for (std::size_t x = 0; x < input.getWidth(); ++x)
                {
                    output.at(input.getHeight() - y - 1, x) = 
                        input.at(x, y);
                }
            }
            return output;
        }
        
        FloatingType half_width = static_cast<FloatingType>(input.getWidth()) / 2.0;
        FloatingType half_height = static_cast<FloatingType>(input.getHeight()) / 2.0;
        FloatingType new_width = 2 * 
            std::hypot(half_width, half_height) *
            std::abs(std::sin(std::atan2(half_width, half_height) + radians));
        FloatingType new_height = 2 *
            std::hypot(half_width, half_height) *
            std::abs(std::sin(std::atan2(half_height, half_width) + radians));
        
        Image<ElementT> output(input.getWidth(), input.getHeight());
        for (std::size_t y = 0; y < input.getHeight(); ++y)
        {
            for (std::size_t x = 0; x < input.getWidth(); ++x)
            {
                
                FloatingType distance_x = x - half_width;
                FloatingType distance_y = y - half_height;
                FloatingType distance = std::hypot(distance_x, distance_y);
                FloatingType angle = std::atan2(distance_y, distance_x) + radians;
                
                FloatingType width_ratio = new_width / static_cast<FloatingType>(input.getWidth());
                FloatingType height_ratio = new_height / static_cast<FloatingType>(input.getHeight());
                FloatingType distance_weight = (input.getWidth() > input.getHeight())?(1 / height_ratio):(1 / width_ratio);
                FloatingType new_distance = distance * distance_weight;
                FloatingType new_distance_x = new_distance * std::cos(angle);
                FloatingType new_distance_y = new_distance * std::sin(angle);
                output.at(
                    static_cast<std::size_t>(new_distance_x + half_width),
                    static_cast<std::size_t>(new_distance_y + half_height)) = 
                    input.at(x, y);
            }
        }
        return output;
    }

    //  bilinear_interpolate template function implementation
    template <class ElementT, arithmetic FloatingType = double>
    constexpr ElementT bilinear_interpolate(const Image<ElementT>& image, const FloatingType x, const FloatingType y)
    {
        const auto width = static_cast<FloatingType>(image.getWidth());
        const auto height = static_cast<FloatingType>(image.getHeight());

        // Boundary check
        if (x < 0 || x > width - 1 || y < 0 || y > height - 1)
        {
            return ElementT{0}; // Return black/zero for out-of-bounds pixels
        }

        // Get the integer coordinates of the four surrounding pixels
        auto x1 = static_cast<std::size_t>(x);
        auto y1 = static_cast<std::size_t>(y);
        auto x2 = x1 + 1;
        auto y2 = y1 + 1;

        // Ensure the second set of coordinates are within bounds
        if (x2 >= image.getWidth())
        {
            x2 = x1;
        }
        if (y2 >= image.getHeight())
        {
            y2 = y1;
        }

        // Get the values of the four corner pixels
        const ElementT& q11 = image.at(x1, y1);
        const ElementT& q21 = image.at(x2, y1);
        const ElementT& q12 = image.at(x1, y2);
        const ElementT& q22 = image.at(x2, y2);

        // Calculate fractional parts (weights)
        const FloatingType dx = x - static_cast<FloatingType>(x1);
        const FloatingType dy = y - static_cast<FloatingType>(y1);

        // Dynamically deduce the accumulator type to properly handle std::complex<...>
        using AccumulatorType = std::conditional_t<
            is_complex<ElementT>::value,
            std::complex<FloatingType>,
            FloatingType
        >;

        // Interpolate in the x-direction
        const auto r1 = static_cast<AccumulatorType>(q11) * static_cast<AccumulatorType>(1.0 - dx) + static_cast<AccumulatorType>(q21) * static_cast<AccumulatorType>(dx);
        const auto r2 = static_cast<AccumulatorType>(q12) * static_cast<AccumulatorType>(1.0 - dx) + static_cast<AccumulatorType>(q22) * static_cast<AccumulatorType>(dx);

        // Interpolate in the y-direction and cast back to the element type
        const AccumulatorType total_value = r1 * static_cast<AccumulatorType>(1.0 - dy) + r2 * static_cast<AccumulatorType>(dy);

        // Clamp the result to the valid range of the element type to prevent overshoot issues
        if constexpr (std::is_integral_v<ElementT>)
        {
            if (total_value > static_cast<AccumulatorType>(std::numeric_limits<ElementT>::max()))
            {
                return std::numeric_limits<ElementT>::max();
            }
            if (total_value < static_cast<AccumulatorType>(std::numeric_limits<ElementT>::min()))
            {
                return std::numeric_limits<ElementT>::min();
            }
        }

        return static_cast<ElementT>(total_value);
    }

    //  bilinear_interpolate template function implementation
    template<typename ElementT, arithmetic FloatingType>
    requires ((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>))
    constexpr auto bilinear_interpolate(const Image<ElementT>& image, const FloatingType x, const FloatingType y)
    {
        ElementT result;
        for (size_t i = 0; i < 3; ++i)
        {
            result.channels[i] = bilinear_interpolate(getPlane(image, i), x, y);
        }
        return result;
    }

    /**
     * cubic_kernel template function implementation
     * @brief The cubic convolution kernel used for interpolation.
     * @param x The distance from the sample point.
     * @param a The alpha parameter, typically -0.5 (Catmull-Rom) or -0.75.
     */
    template<arithmetic FloatingType = double>
    constexpr FloatingType cubic_kernel(const FloatingType x, const FloatingType a = -0.5)
    {
        const FloatingType abs_x = std::abs(x);
        const FloatingType abs_x2 = abs_x * abs_x;
        const FloatingType abs_x3 = abs_x2 * abs_x;

        if (abs_x <= 1.0)
        {
            return (a + 2.0) * abs_x3 - (a + 3.0) * abs_x2 + 1.0;
        }
        else if (abs_x < 2.0)
        {
            return a * abs_x3 - 5.0 * a * abs_x2 + 8.0 * a * abs_x - 4.0 * a;
        }
        return 0.0;
    }

    //  default_bicubic_interpolator template struct implementation
    // Define a struct to act as default interpolator
    template<class ElementT, arithmetic FloatingType = double>
    struct default_bicubic_interpolator
    {
        // The call operator contains the interpolation logic
        constexpr auto operator()(const Image<ElementT>& image, const FloatingType x, const FloatingType y) const
        {
            if constexpr (std::same_as<ElementT, RGB>)
            {
                ElementT result;
                for (std::size_t i = 0; i < 3; ++i)
                {
                    result.channels[i] = default_bicubic_interpolator<GrayScale, FloatingType>{}(getPlane(image, i), x, y);
                }
                return result;
            }
            else if constexpr ((std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>))
            {
                ElementT result;
                for (std::size_t i = 0; i < 3; ++i)
                {
                    result.channels[i] = default_bicubic_interpolator<double, FloatingType>{}(getPlane(image, i), x, y);
                }
                return result;
            }
            else
            {
                const auto width = static_cast<FloatingType>(image.getWidth());
                const auto height = static_cast<FloatingType>(image.getHeight());

                // For bicubic, we need to be further from the boundary
                if (x < 1 || x >= width - 2 || y < 1 || y >= height - 2)
                {
                    // Fallback to bilinear for pixels near the edge
                    return bilinear_interpolate(image, x, y);
                }

                const auto x_floor = static_cast<std::size_t>(x);
                const auto y_floor = static_cast<std::size_t>(y);

                // Dynamically deduce the accumulator type to properly handle std::complex<...>
                using AccumulatorType = std::conditional_t<
                    is_complex<ElementT>::value,
                    std::complex<FloatingType>,
                    FloatingType
                >;

                AccumulatorType total_value{};

                // Iterate over the 4x4 neighborhood
                for (std::size_t j = 0; j <= 3; ++j)
                {
                    const auto v = y_floor - 1 + j;
                    AccumulatorType row_value{};
                    
                    for (std::size_t i = 0; i <= 3; ++i)
                    {
                        const auto u = x_floor - 1 + i;
                        // Weighted sum for the row (safely cast using AccumulatorType)
                        row_value += static_cast<AccumulatorType>(image.at(u, v)) * static_cast<AccumulatorType>(cubic_kernel(x - u));
                    }
                    
                    // Weighted sum for the columns using the row results
                    total_value += row_value * static_cast<AccumulatorType>(cubic_kernel(y - v));
                }

                // Clamp the result to the valid range of the element type to prevent overshoot issues
                if constexpr (std::is_integral_v<ElementT>)
                {
                    if (total_value > static_cast<AccumulatorType>(std::numeric_limits<ElementT>::max()))
                    {
                        return std::numeric_limits<ElementT>::max();
                    }
                    if (total_value < static_cast<AccumulatorType>(std::numeric_limits<ElementT>::min()))
                    {
                        return std::numeric_limits<ElementT>::min();
                    }
                }

                // Safely convert back to ElementT (imaginary component preserved if complex)
                return static_cast<ElementT>(total_value);
            }
        }
    };

    //  rotate_detail_shear_transformation template function implementation
    //  rotate_detail_shear_transformation template function performs image rotation
    //  Reference: https://gautamnagrawal.medium.com/rotating-image-by-any-angle-shear-transformation-using-only-numpy-d28d16eb5076
    template<
        arithmetic ElementT,
        arithmetic FloatingType = double,
        typename InterpolationFunc = default_bicubic_interpolator<ElementT, FloatingType>
    >
    requires std::invocable<InterpolationFunc, const Image<ElementT>&, FloatingType, FloatingType> &&
         std::convertible_to<
             std::invoke_result_t<InterpolationFunc, const Image<ElementT>&, FloatingType, FloatingType>,
             ElementT
         >
    constexpr static auto rotate_detail_shear_transformation(
        const Image<ElementT>& input,
        FloatingType radians,
        InterpolationFunc&& interpolator = {})
    {
        if (input.getDimensionality() != 2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        radians = std::fmod(radians, 2 * std::numbers::pi_v<long double>);
        if (radians < 0)
        {
            radians = radians + 2 * std::numbers::pi_v<long double>;
        }
        // Handle 0-degree rotation
        if (radians == 0)
        {
            return input;
        }
        // Handle 90-degree rotation (can still be optimized for speed)
        if (radians == std::numbers::pi_v<long double> / 2.0)
        {
            Image<ElementT> output(input.getHeight(), input.getWidth());
            for (std::size_t y = 0; y < input.getHeight(); ++y)
            {
                for (std::size_t x = 0; x < input.getWidth(); ++x)
                {
                    output.at(input.getHeight() - y - 1, x) = input.at(x, y);
                }
            }
            return output;
        }

        auto cosine = std::cos(radians);
        auto sine = std::sin(radians);

        auto height = static_cast<FloatingType>(input.getHeight());
        auto width = static_cast<FloatingType>(input.getWidth());

        // Calculate original image center
        FloatingType original_centre_width = (width - 1.0) / 2.0;
        FloatingType original_centre_height = (height - 1.0) / 2.0;

        // Calculate the dimensions of the new image
        auto new_height_f = std::abs(height * cosine) + std::abs(width * sine);
        auto new_width_f = std::abs(width * cosine) + std::abs(height * sine);
        auto new_height = static_cast<std::size_t>(std::ceil(new_height_f));
        auto new_width = static_cast<std::size_t>(std::ceil(new_width_f));

        Image<ElementT> output(new_width, new_height);
        output.setAllValue(ElementT{ 0 }); // Initialize with a background color

        // Calculate new image center
        FloatingType new_centre_width = (static_cast<FloatingType>(new_width) - 1.0) / 2.0;
        FloatingType new_centre_height = (static_cast<FloatingType>(new_height) - 1.0) / 2.0;

        // Reverse Mapping: Iterate over the destination image
        for (std::size_t y_new = 0; y_new < new_height; ++y_new)
        {
            for (std::size_t x_new = 0; x_new < new_width; ++x_new)
            {
                // Translate coordinates to be relative to the new image's center
                auto x_prime = static_cast<FloatingType>(x_new) - new_centre_width;
                auto y_prime = static_cast<FloatingType>(y_new) - new_centre_height;

                // Apply the inverse rotation to find the corresponding source coordinate
                // x = x'cos(θ) + y'sin(θ)
                // y = -x'sin(θ) + y'cos(θ)
                auto x_original_centered = x_prime * cosine + y_prime * sine;
                auto y_original_centered = -x_prime * sine + y_prime * cosine;

                // Translate back to the original image's coordinate system
                auto x_source = x_original_centered + original_centre_width;
                auto y_source = y_original_centered + original_centre_height;

                // Use lambda to get the pixel value
                output.at(x_new, y_new) = std::invoke(
                    std::forward<InterpolationFunc>(interpolator),
                    input,
                    x_source,
                    y_source
                );
            }
        }
        return output;
    }

    //  rotate_detail_shear_transformation template function implementation
    template<typename ElementT, arithmetic FloatingType = double>
    requires ((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>) || is_MultiChannel<ElementT>::value)       //  TODO: Create a base class for both RGB and HSV
    constexpr static auto rotate_detail_shear_transformation(const Image<ElementT>& input, const FloatingType radians)
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        return apply_each(input, [&](auto&& planes) { return rotate_detail_shear_transformation(planes, radians); });
    }

    //  rotate_detail_shear_transformation_degree template function implementation
    template<typename ElementT, arithmetic T = double>
    constexpr static auto rotate_detail_shear_transformation_degree(const Image<ElementT>& input, const T degrees)
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        return rotate_detail_shear_transformation(input, static_cast<double>(degrees) * std::numbers::pi_v<long double> / 180.0);
    }

    //  rotate template function implementation
    template<arithmetic ElementT, std::floating_point FloatingType = double>
    constexpr static auto rotate(const Image<ElementT>& input, FloatingType radians)
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        auto output = input;
        radians = std::fmod(radians, std::numbers::pi_v<long double> / 2.0);
        while(radians > std::numbers::pi_v<long double> / 2.0)
        {
            output = rotate_detail(output, std::numbers::pi_v<long double> / 2.0);
            radians-=(std::numbers::pi_v<long double> / 2.0);
        }
        output = rotate_detail(output, radians);
        return output;
    }

    //  rotate template function implementation
    template<typename ElementT, arithmetic FloatingType = double>
    requires ((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>) || is_MultiChannel<ElementT>::value)
    constexpr static auto rotate(const Image<ElementT>& input, const FloatingType radians)
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        return apply_each(input, [&](auto&& planes) { return rotate(planes, radians); });
    }

    //  rotate template function implementation
    template<arithmetic ElementT, std::integral T = int>
    constexpr static auto rotate(const Image<ElementT>& input, const T radians)
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        return rotate(input, static_cast<double>(radians));
    }

    //  rotate_degree template function implementation
    template<typename ElementT, arithmetic T = double>
    constexpr static auto rotate_degree(const Image<ElementT>& input, const T degrees)
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        return rotate(input, static_cast<double>(degrees) * std::numbers::pi_v<long double> / 180.0);
    }

    //  transpose template function implementation
    template<typename ElementT>
    constexpr static auto transpose(const Image<ElementT>& input)
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        Image<ElementT> output(input.getHeight(), input.getWidth());
        for (std::size_t y = 0; y < input.getHeight(); ++y)
        {
            for (std::size_t x = 0; x < input.getWidth(); ++x)
            {
                output.at(y, x) = 
                    input.at(x, y);
            }
        }
        return output;
    }

    //  transpose template function implementation with Execution Policy
    template<class ExecutionPolicy, typename ElementT>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr static auto transpose(ExecutionPolicy&& execution_policy, const Image<ElementT>& input)
    {
        if (input.getDimensionality() != 2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }

        const auto width = input.getWidth();
        const auto height = input.getHeight();
        Image<ElementT> output(height, width);
        // Create a range for the y-indices
        auto y_range = std::views::iota(std::size_t{ 0 }, height);

        // Parallelize the outer loop
        std::for_each(
            std::forward<ExecutionPolicy>(execution_policy),
            std::ranges::begin(y_range),
            std::ranges::end(y_range),
            [&](const std::size_t y) {
                for (std::size_t x = 0; x < width; ++x) {
                    output.at(y, x) = input.at(x, y);
                }
            }
        );
        return output;
    }

    //  flip_horizontal template function implementation
    template<typename ElementT>
    static auto flip_horizontal(const Image<ElementT>& input)
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        Image<ElementT> output = input;
        const auto height = input.getHeight();
        const auto width = input.getWidth();
        #pragma omp parallel for collapse(2)
        for(std::size_t y = 0; y < height; ++y)
        {
            for(std::size_t x = 0; x < width; ++x)
            {
                output.at_without_boundary_check(input.getWidth() - x - 1, y) = input.at_without_boundary_check(x, y);
            }
        }
        return output;
    }

    //  flip_vertical template function implementation
    template<typename ElementT>
    static auto flip_vertical(const Image<ElementT>& input)
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        Image<ElementT> output = input;
        auto height = input.getHeight();
        auto width = input.getWidth();
        #pragma omp parallel for collapse(2)
        for(std::size_t y = 0; y < height; ++y)
        {
            for(std::size_t x = 0; x < width; ++x)
            {
                output.at_without_boundary_check(x, input.getHeight() - y - 1) = input.at_without_boundary_check(x, y);
            }
        }
        return output;
    }

    //  flip_horizontal_vertical template function implementation
    template<typename ElementT>
    static auto flip_horizontal_vertical(const Image<ElementT>& input)
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        Image<ElementT> output = input;
        auto height = input.getHeight();
        auto width = input.getWidth();
        #pragma omp parallel for collapse(2)
        for(std::size_t y = 0; y < height; ++y)
        {
            for(std::size_t x = 0; x < width; ++x)
            {
                output.at_without_boundary_check(
                    input.getWidth() - x - 1,
                    input.getHeight() - y - 1
                    ) = input.at_without_boundary_check(x, y);
            }
        }
        return output;
    }

    //  generate_constant_padding_image template function implementation
    template<typename ElementT>
    constexpr static auto generate_constant_padding_image(
        const Image<ElementT>& input,
        const std::size_t width_expansion,
        const std::size_t height_expansion,
        const ElementT default_value = ElementT{})
    {
        return generate_constant_padding_image(std::execution::seq, input, width_expansion, height_expansion, default_value);
    }
    
    //  generate_constant_padding_image template function implementation (with Execution Policy)
    template<class ExecutionPolicy, typename ElementT>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr static auto generate_constant_padding_image(
        ExecutionPolicy&& execution_policy, 
        const Image<ElementT>& input,
        const std::size_t width_expansion,
        const std::size_t height_expansion,
        const ElementT default_value = ElementT{})
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        Image<ElementT> output(input.getWidth() + 2 * width_expansion, input.getHeight() + 2 * height_expansion);
        output.setAllValue(default_value);
        output = paste2D(std::forward<ExecutionPolicy>(execution_policy), output, input, width_expansion, height_expansion, default_value);
        return output;
    }

    //  generate_mirror_padding_image template function implementation
    template<typename ElementT>
    constexpr static auto generate_mirror_padding_image(
        const Image<ElementT>& input,
        const std::size_t width_expansion,
        const std::size_t height_expansion,
        const ElementT default_value = ElementT{})
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        return generate_mirror_padding_image(std::execution::seq, input, width_expansion, height_expansion, default_value);
    }

    //  generate_mirror_padding_image template function implementation (with Execution Policy)
    template<class ExecutionPolicy, typename ElementT>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr static auto generate_mirror_padding_image(
        ExecutionPolicy&& execution_policy, 
        const Image<ElementT>& input,
        const std::size_t width_expansion,
        const std::size_t height_expansion,
        const ElementT default_value = ElementT{})
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        auto output = generate_constant_padding_image(std::forward<ExecutionPolicy>(execution_policy), input, width_expansion, height_expansion, default_value);
        auto flipped_vertical = flip_vertical(input);
        output = paste2D(
            std::forward<ExecutionPolicy>(execution_policy),
            output,
            subimage2(flipped_vertical, 0, flipped_vertical.getWidth() - 1, input.getHeight() - height_expansion - 1, flipped_vertical.getHeight() - 1),
            width_expansion,
            0,
            default_value);
        output = paste2D(
            std::forward<ExecutionPolicy>(execution_policy),
            output,
            subimage2(flipped_vertical, 0, flipped_vertical.getWidth() - 1, 0, height_expansion),
            width_expansion,
            input.getHeight() + height_expansion - 1,
            default_value);
        auto flipped_horizontal = flip_horizontal(input);
        output = paste2D(
            std::forward<ExecutionPolicy>(execution_policy),
            output,
            subimage2(flipped_horizontal, input.getWidth() - width_expansion - 1, flipped_horizontal.getWidth() - 1, 0, flipped_horizontal.getHeight() - 1),
            0,
            height_expansion,
            default_value);
        output = paste2D(
            std::forward<ExecutionPolicy>(execution_policy),
            output,
            subimage2(flipped_horizontal, 0, width_expansion, 0, flipped_horizontal.getHeight() - 1),
            input.getWidth() + width_expansion - 1,
            height_expansion,
            default_value);
        auto flipped_horizontal_vertical = flip_horizontal_vertical(input);
        output = paste2D(
            std::forward<ExecutionPolicy>(execution_policy),
            output,
            subimage2(
                flipped_horizontal_vertical,
                flipped_horizontal_vertical.getWidth() - width_expansion - 1,
                flipped_horizontal_vertical.getWidth() - 1,
                flipped_horizontal_vertical.getHeight() - height_expansion - 1,
                flipped_horizontal_vertical.getHeight() - 1),
            0,
            0,
            default_value);
        output = paste2D(
            std::forward<ExecutionPolicy>(execution_policy),
            output,
            subimage2(
                flipped_horizontal_vertical,
                0,
                width_expansion,
                flipped_horizontal_vertical.getHeight() - height_expansion - 1,
                flipped_horizontal_vertical.getHeight() - 1),
            input.getWidth() + width_expansion - 1,
            0,
            default_value);
        output = paste2D(
            std::forward<ExecutionPolicy>(execution_policy),
            output,
            subimage2(
                flipped_horizontal_vertical,
                flipped_horizontal_vertical.getWidth() - width_expansion - 1,
                flipped_horizontal_vertical.getWidth() - 1,
                0,
                height_expansion),
            0,
            input.getHeight() + height_expansion - 1,
            default_value);
        output = paste2D(
            std::forward<ExecutionPolicy>(execution_policy),
            output,
            subimage2(
                flipped_horizontal_vertical,
                0,
                width_expansion,
                0,
                height_expansion),
            input.getWidth() + width_expansion - 1,
            input.getHeight() + height_expansion - 1,
            default_value);
        return output;
    }

    //  generate_replicate_padding_image template function implementation
    template<typename ElementT>
    constexpr static auto generate_replicate_padding_image(
        const Image<ElementT>& input,
        const std::size_t width_expansion,
        const std::size_t height_expansion,
        const ElementT default_value = ElementT{})
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        return generate_replicate_padding_image(std::execution::seq, input, width_expansion, height_expansion, default_value);
    }

    //  generate_replicate_padding_image template function implementation (with Execution Policy)
    //  Test: https://godbolt.org/z/1hebz7hEh
    template<class ExecutionPolicy, typename ElementT>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr static auto generate_replicate_padding_image(
        ExecutionPolicy&& execution_policy, 
        const Image<ElementT>& input,
        const std::size_t width_expansion,
        const std::size_t height_expansion,
        const ElementT default_value = ElementT{})
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        auto output = generate_constant_padding_image(std::forward<ExecutionPolicy>(execution_policy), input, width_expansion, height_expansion, default_value);
        //  Top block
        for(std::size_t y = 0; y < height_expansion; ++y)
        {
            output = paste2D(
                std::forward<ExecutionPolicy>(execution_policy),
                output,
                subimage2(input, 0, input.getWidth() - 1, 0, 0),
                width_expansion,
                y,
                default_value);
        }
        //  Bottom block
        for(std::size_t y = input.getHeight() + height_expansion; y < input.getHeight() + 2 * height_expansion; ++y)
        {
            output = paste2D(
                std::forward<ExecutionPolicy>(execution_policy),
                output,
                subimage2(input, 0, input.getWidth() - 1, input.getHeight() - 1, input.getHeight() - 1),
                width_expansion,
                y,
                default_value);
        }
        //  Left block
        for(std::size_t x = 0; x < width_expansion; ++x)
        {
            output = paste2D(
                std::forward<ExecutionPolicy>(execution_policy),
                output,
                subimage2(input, 0, 0, 0, input.getHeight() - 1),
                x,
                height_expansion,
                default_value);
        }
        //  Right block
        for(std::size_t x = input.getWidth() + width_expansion; x < input.getWidth() + 2 * width_expansion; ++x)
        {
            output = paste2D(
                std::forward<ExecutionPolicy>(execution_policy),
                output,
                subimage2(input, input.getWidth() - 1, input.getWidth() - 1, 0, input.getHeight() - 1),
                x,
                height_expansion,
                default_value);
        }
        Image<ElementT> temp(width_expansion, height_expansion);
        //  Left-top corner
        temp.setAllValue(input.at(static_cast<std::size_t>(0), static_cast<std::size_t>(0)));
        output = paste2D(
            std::forward<ExecutionPolicy>(execution_policy),
            output,
            temp,
            0,
            0,
            default_value);
        //  Right-top corner
        temp.setAllValue(input.at(input.getWidth() - static_cast<std::size_t>(1), static_cast<std::size_t>(0)));
        output = paste2D(
            std::forward<ExecutionPolicy>(execution_policy),
            output,
            temp,
            width_expansion + input.getWidth(),
            0,
            default_value);
        //  Left-bottom corner
        temp.setAllValue(input.at(static_cast<std::size_t>(0), input.getHeight() - static_cast<std::size_t>(1)));
        output = paste2D(
            std::forward<ExecutionPolicy>(execution_policy),
            output,
            temp,
            0,
            height_expansion + input.getHeight(),
            default_value);
        //  Right-bottom corner
        temp.setAllValue(input.at(input.getWidth() - static_cast<std::size_t>(1), input.getHeight() - static_cast<std::size_t>(1)));
        output = paste2D(
            std::forward<ExecutionPolicy>(execution_policy),
            output,
            temp,
            width_expansion + input.getWidth(),
            height_expansion + input.getHeight(),
            default_value);
        return output;
    }

    //  computeFilterSizeFromSigma template function implementation
    template<typename ElementT>
    constexpr static auto computeFilterSizeFromSigma(const ElementT sigma)
    {
        return 2 * std::ceil(2 * sigma) + 1;
    }

    //  generate_padded_image template function implementation
    template<class ExecutionPolicy, typename ElementT>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr static auto generate_padded_image(
        ExecutionPolicy&& execution_policy,
        const Image<ElementT>& input,
        const std::size_t width_expansion,
        const std::size_t height_expansion,
        const BoundaryCondition boundaryCondition = BoundaryCondition::mirror,
        const ElementT& value_for_constant_padding = ElementT{}
    )
    {
        Image<ElementT> padded_image;
        switch (boundaryCondition)
        {
        case constant:
            padded_image = generate_constant_padding_image(std::forward<ExecutionPolicy>(execution_policy), input, width_expansion, height_expansion, value_for_constant_padding);
            break;
        case mirror:
            padded_image = generate_mirror_padding_image(std::forward<ExecutionPolicy>(execution_policy), input, width_expansion, height_expansion, value_for_constant_padding);
            break;
        case replicate:
            padded_image = generate_replicate_padding_image(std::forward<ExecutionPolicy>(execution_policy), input, width_expansion, height_expansion, value_for_constant_padding);
            break;
        }
        return padded_image;
    }

    //  imgaussfilt template function implementation
    //  https://codereview.stackexchange.com/q/292985/231235
    //  giving filter_size a default value of 0, and having the function compute an appropriate size unless the user specifies a positive value.
    template<typename ElementT, typename SigmaT = double, std::integral SizeT = int>
    requires(std::floating_point<SigmaT> || std::integral<SigmaT>)
    constexpr static auto imgaussfilt(
        const Image<ElementT>& input,
        const SigmaT sigma,
        const SizeT filter_size = 0,
        const BoundaryCondition boundaryCondition = BoundaryCondition::mirror,
        const ElementT& value_for_constant_padding = ElementT{})
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        if (filter_size == 0)
        {
            return imgaussfilt(
                std::execution::seq,
                input,
                sigma,
                sigma,
                static_cast<int>(computeFilterSizeFromSigma(sigma)),
                static_cast<int>(computeFilterSizeFromSigma(sigma)),
                boundaryCondition,
                value_for_constant_padding);
        }
        return imgaussfilt(
                        std::execution::seq,
                        input,
                        sigma,
                        sigma,
                        filter_size,
                        filter_size,
                        boundaryCondition,
                        value_for_constant_padding);
    }

    //  imgaussfilt template function implementation
    //  https://codereview.stackexchange.com/q/292985/231235
    template<class ExecutionPolicy, typename ElementT, typename SigmaT = double, std::integral SizeT = int>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)&&
            (std::floating_point<SigmaT> || std::integral<SigmaT>)
    constexpr static auto imgaussfilt(
        ExecutionPolicy&& execution_policy,
        const Image<ElementT>& input,
        const SigmaT sigma1,
        const SigmaT sigma2,
        const SizeT filter_size1,
        const SizeT filter_size2,
        const BoundaryCondition boundaryCondition = BoundaryCondition::mirror,
        const ElementT& value_for_constant_padding = ElementT{})
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        Image<ElementT> padded_image = generate_padded_image(
            std::forward<ExecutionPolicy>(execution_policy), input,
            filter_size1,
            filter_size2,
            boundaryCondition,
            value_for_constant_padding
        );
        auto filter_mask_x = gaussianFigure1D(
                                    filter_size1,
                                    (static_cast<double>(filter_size1) + 1.0) / 2.0,
                                    sigma1);
        auto sum_result = sum(std::forward<ExecutionPolicy>(execution_policy), filter_mask_x);
        filter_mask_x = divides(filter_mask_x, sum_result);             //  Normalization
        auto output = conv2(padded_image, filter_mask_x, true);
        auto filter_mask_y = transpose(std::forward<ExecutionPolicy>(execution_policy), gaussianFigure1D(
                                        filter_size2,
                                        (static_cast<double>(filter_size2) + 1.0) / 2.0,
                                        sigma2));
        sum_result = sum(filter_mask_y);
        filter_mask_y = divides(filter_mask_y, sum_result);             //  Normalization
        output = conv2(output, filter_mask_y, true);
        output = subimage(output, input.getWidth(), input.getHeight(), static_cast<double>(output.getWidth()) / 2.0, static_cast<double>(output.getHeight()) / 2.0);
        return output;
    }

    //  imgaussfilt template function implementation
    template<class ExecutionPolicy, arithmetic ElementT, typename SigmaT = double, std::integral SizeT = std::size_t>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)&&
            (std::floating_point<SigmaT> || std::integral<SigmaT>)
    constexpr static auto imgaussfilt(
        ExecutionPolicy&& execution_policy,
        const Image<ElementT>& input,
        const SigmaT sigma1,
        const SigmaT sigma2,
        const SigmaT radians,
        const SizeT filter_size1,
        const SizeT filter_size2,
        const BoundaryCondition boundaryCondition = BoundaryCondition::mirror,
        const ElementT& value_for_constant_padding = ElementT{}
        )
    {
        if (input.getDimensionality()!=2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        if (sigma1 <= 0 || sigma2 <= 0)
        {
            throw std::runtime_error("Sigma values must be positive");
        }
        auto rotated_image = rotate_detail_shear_transformation(input, radians);
        auto output = imgaussfilt(
            std::forward<ExecutionPolicy>(execution_policy),
            rotated_image,
            sigma1,
            sigma2,
            filter_size1,
            filter_size2,
            boundaryCondition,
            value_for_constant_padding);
        output = rotate_detail_shear_transformation(output, -radians);
        output = subimage(output, input.getWidth(), input.getHeight(), output.getWidth() / 2, output.getHeight() / 2);
        return output;
    }
    
    //  imgaussfilt template function implementation
    template <class ExecutionPolicy, typename ElementT = RGB, typename SigmaT = double, std::integral SizeT = std::size_t>
    requires( (std::same_as<ElementT, RGB>) ||
              (std::same_as<ElementT, RGB_DOUBLE>) ||
              (std::same_as<ElementT, HSV>) ||
              (is_MultiChannel<ElementT>::value)) and
             (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr Image<ElementT> imgaussfilt(
        ExecutionPolicy&& execution_policy,
        const Image<ElementT>& input,
        const SigmaT sigma1,
        const SigmaT sigma2,
        const SigmaT radians,
        const SizeT filter_size1,
        const SizeT filter_size2,
        const BoundaryCondition boundaryCondition = BoundaryCondition::mirror
    )
    {
        return apply_each(
            input,
            [&](auto&& each_plane)
            {
                return imgaussfilt(
                    std::forward<ExecutionPolicy>(execution_policy),
                    each_plane,
                    sigma1,
                    sigma2,
                    radians,
                    filter_size1,
                    filter_size2,
                    boundaryCondition
                    );
            });
    }

    //  difference_of_gaussian template function implementation
    template<typename ElementT, typename SigmaT = double>
    requires(std::floating_point<SigmaT> || std::integral<SigmaT>)
    constexpr static auto difference_of_gaussian(
        const Image<ElementT>& input,
        const SigmaT sigma1,
        const SigmaT sigma2)
    {
        return subtract(
            imgaussfilt(input, sigma1, static_cast<int>(computeFilterSizeFromSigma(sigma1))),
            imgaussfilt(input, sigma2, static_cast<int>(computeFilterSizeFromSigma(sigma2)))
            );
    }

    //  get_center_location template function implementation (with Execution Policy)
    template<typename ElementT, class ExecutionPolicy>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr static auto get_center_location(
        ExecutionPolicy&& execution_policy,
        const Image<ElementT>& input
    )
    {
        const auto& image_size = input.getSize();
        auto center_location = image_size;
        std::transform(
            std::forward<ExecutionPolicy>(execution_policy),
            std::ranges::cbegin(image_size),
            std::ranges::cend(image_size),
            std::ranges::begin(center_location),
            [&](auto&& size) { return static_cast<double>(size) / 2.0; }
        );
        return center_location;
    }

    //  get_center_pixel template function implementation (with Execution Policy)
    //  return center pixel value for N-dimensional image
    template<typename ElementT, class ExecutionPolicy>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr static auto get_center_pixel(
        ExecutionPolicy&& execution_policy,
        const Image<ElementT>& input
    )
    {
        return input.at_without_boundary_check(get_center_location(std::forward<ExecutionPolicy>(execution_policy), input));
    }

    //  get_center_pixel template function implementation
    template<typename ElementT>
    constexpr static auto get_center_pixel(
        const Image<ElementT>& input
    )
    {
        return get_center_pixel(std::execution::seq, input);
    }

    //  windowed_filter template function implementation
    template<
        class ElementT,
        class ExecutionPolicy,
        class Filter,
        std::ranges::input_range SizeRange,
        typename Callback = void(*)(double)
    >
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> and
             std::invocable<Filter, Image<ElementT>> and
             (std::same_as<std::ranges::range_value_t<SizeRange>, std::size_t> or
              std::same_as<std::ranges::range_value_t<SizeRange>, int>))
    constexpr static auto windowed_filter(
        ExecutionPolicy&& execution_policy,
        const Image<ElementT>& input,
        const SizeRange& window_sizes,
        const Filter filter,
        const BoundaryCondition boundaryCondition = BoundaryCondition::mirror,
        const ElementT& value_for_constant_padding = ElementT{},
        Callback progress_callback = nullptr
    )
    {
        const std::size_t dim = input.getDimensionality();
        
        if (dim != window_sizes.size())
        {
            throw std::runtime_error("windowed_filter: window_sizes.size() must match input dimensionality");
        }
        auto padded_image = input;
        if (dim == 2)                   //  padding algorithm supported
        {
            padded_image = generate_padded_image(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                window_sizes[0],
                window_sizes[1],
                boundaryCondition,
                value_for_constant_padding
            );
        }
        // Iterate over all elements in the original image
        const std::size_t total_elements = input.count();
        #ifndef USE_OPENMP
        auto indices_view = std::views::iota(std::size_t{ 0 }, total_elements);
        // Progress tracking variables
        std::atomic<std::size_t> processed_count = 0;
        std::atomic<std::size_t> next_report = 0;
        std::mutex report_mutex;
        const std::size_t report_step = std::max<std::size_t>(1, total_elements / 100);
        auto process_element = [&](auto&& idx) {
            // Convert linear index to N-D indices (original image)
            auto indices = linear_index_to_indices(idx, input.getSize());

            // Convert to padded indices
            std::vector<std::size_t> padded_indices = indices;
            if (dim == 2)
            {
                for (std::size_t i = 0; i < indices.size(); ++i)
                {
                    padded_indices[i] = (indices[i] + window_sizes[i]);
                }
            }

            // Extract window
            auto window = subimage(
                std::forward<ExecutionPolicy>(execution_policy),
                padded_image,
                window_sizes,
                padded_indices
            );

            // Apply filter and store result
            padded_image.at(padded_indices) =
                std::invoke(filter, window);

            // Progress reporting
            if (progress_callback) {
                auto count = ++processed_count;
                if (count >= next_report.load(std::memory_order_relaxed)) {
                    std::lock_guard lock(report_mutex);
                    if (count >= next_report.load(std::memory_order_relaxed)) {
                        double progress = static_cast<double>(count) / total_elements;
                        progress_callback(progress);
                        next_report.store(count + report_step, std::memory_order_relaxed);
                    }
                }
            }
            };
        std::for_each(
            std::forward<ExecutionPolicy>(execution_policy),
            std::ranges::begin(indices_view),
            std::ranges::end(indices_view),
            process_element
        );
        #else
        #pragma omp parallel for
        for (std::size_t idx = 0; idx < total_elements; ++idx)
        {
            // Convert linear index to N-D indices (original image)
            auto indices = linear_index_to_indices(idx, input.getSize());

            // Convert to padded indices
            std::vector<std::size_t> padded_indices = indices;
            if (dim == 2)
            {
                for (std::size_t i = 0; i < indices.size(); ++i)
                {
                    padded_indices[i] = (indices[i] + window_sizes[i]);
                }
            }

            // Extract window
            auto window = subimage(
                std::forward<ExecutionPolicy>(execution_policy),
                padded_image,
                window_sizes,
                padded_indices
            );

            // Apply filter and store result
            padded_image.at_without_boundary_check(padded_indices) =
                std::invoke(filter, window);
        }
        #endif
        // Crop padded image to original size
        std::vector<std::size_t> original_sizes = input.getSize();
        std::vector<std::size_t> centers;
        for (auto& s : padded_image.getSize())
        {
            centers.emplace_back(s / 2);  // Center of padded image
        }
        auto output = subimage(std::forward<ExecutionPolicy>(execution_policy), padded_image, original_sizes, centers);
        return output;
    }

    //  bilateral_filter_detail template function implementation
    template<
        typename ElementT,
        class RangeKernel,
        class RangeDistance,
        class FloatingType = double>
    requires(std::invocable<RangeKernel, ElementT>)
    constexpr static auto bilateral_filter_detail(
        const Image<ElementT>& input,
        const RangeKernel range_kernel,
        const RangeDistance range_distance,
        const Image<FloatingType>& spatial_kernel_weight
    )
    {
        const ElementT center_pixel = get_center_pixel(std::execution::seq, input);
        std::invoke_result_t<RangeKernel, std::invoke_result_t<RangeDistance, ElementT, ElementT>> sum{};
        if constexpr (is_complex<std::invoke_result_t<RangeKernel, std::invoke_result_t<RangeDistance, ElementT, ElementT>>>::value)
        {
            std::invoke_result_t<RangeKernel, std::invoke_result_t<RangeDistance, ElementT, ElementT>> weight_sum{};
            const std::size_t total_elements = input.count();
            for (std::size_t idx = 0; idx < total_elements; ++idx)
            {
                // Convert linear index to N-D indices (original image)
                auto indices = linear_index_to_indices(idx, input.getSize());
                auto range_kernel_result = std::invoke(
                    range_kernel,
                    std::invoke(range_distance, input.at_without_boundary_check(indices), center_pixel)
                );
                auto spatial_kernel_result = std::complex{ spatial_kernel_weight.at_without_boundary_check(indices) , 0.0 };          //  Precompute spatial_kernel
                sum += input.at_without_boundary_check(indices) * range_kernel_result * spatial_kernel_result;
                weight_sum += range_kernel_result * spatial_kernel_result;
            }
            return static_cast<ElementT>(sum / weight_sum);
        }
        else
        {
            FloatingType weight_sum{};
            const std::size_t total_elements = input.count();
            for (std::size_t idx = 0; idx < total_elements; ++idx)
            {
                // Convert linear index to N-D indices (original image)
                auto indices = linear_index_to_indices(idx, input.getSize());
                auto range_kernel_result = std::invoke(
                    range_kernel,
                    std::invoke(range_distance, input.at_without_boundary_check(indices), center_pixel)
                );
                auto spatial_kernel_result = spatial_kernel_weight.at_without_boundary_check(indices);          //  Precompute spatial_kernel
                sum += input.at_without_boundary_check(indices) * range_kernel_result * spatial_kernel_result;
                weight_sum += range_kernel_result * spatial_kernel_result;
            }
            return static_cast<ElementT>(sum / weight_sum);
        }
    }

    //  bilateral_filter_spatial_kernel template function implementation
    template<
        std::ranges::input_range SizeRange,
        class SpatialKernel,
        class SpatialDistance,
        class FloatingType = double
    >
    requires(std::same_as<std::ranges::range_value_t<SizeRange>, std::size_t> ||
             std::same_as<std::ranges::range_value_t<SizeRange>, int>)
    constexpr static auto bilateral_filter_spatial_kernel(
        const SizeRange& window_sizes,
        const SpatialKernel spatial_kernel,
        const SpatialDistance spatial_distance
        )
    {
        Image<FloatingType> output(window_sizes);
        const auto& center_location = get_center_location(std::execution::seq, output);
        const std::size_t total_elements = output.count();
        for (std::size_t idx = 0; idx < total_elements; ++idx)
        {
            const auto& indices = linear_index_to_indices(idx, output.getSize());
            const auto distance = std::invoke(spatial_distance, indices, center_location);
            output.at_without_boundary_check(indices) =
                std::invoke(spatial_kernel, distance);
        }
        return output;
    }

    //  bilateral_filter template function implementation
    template<typename ElementT, class ExecutionPolicy, class RangeKernel, class SpatialKernel, std::ranges::input_range SizeRange>
    requires((std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>) and
             (std::floating_point<ElementT> || std::integral<ElementT> || is_complex<ElementT>::value) and
             (std::same_as<std::ranges::range_value_t<SizeRange>, std::size_t> ||
              std::same_as<std::ranges::range_value_t<SizeRange>, int>))
    constexpr static auto bilateral_filter(
        ExecutionPolicy&& execution_policy,
        const Image<ElementT>& input,
        const SizeRange& window_sizes,
        const RangeKernel range_kernel,
        const SpatialKernel spatial_kernel,
        const BoundaryCondition boundaryCondition = BoundaryCondition::mirror,
        std::function<void(double)> progress_callback = nullptr,
        const ElementT value_for_constant_padding = ElementT{}
        )
    {
        return windowed_filter(
            std::forward<ExecutionPolicy>(execution_policy),
            input,
            window_sizes,
            [&](auto&& window)
            {
                return bilateral_filter_detail(
                    window,
                    range_kernel,
                    [&](auto&& element1, auto&& element2)
                    {
                        return std::sqrt(std::pow(element1 - element2, 2.0));
                    },
                    bilateral_filter_spatial_kernel(
                        window_sizes,
                        spatial_kernel,
                        //  Reference: https://stackoverflow.com/a/62932369/6667035
                        [&]
                        <std::ranges::input_range Range1, std::ranges::input_range Range2>
                        (const Range1& vector1, const Range2& vector2)         //  Spatial Distance Function, L2 norm
                        {
                            if (vector1.size() != vector2.size())
                            {
                                throw std::runtime_error("Size not matched!");
                            }
                            double sum_of_squares = 0.0;
                            for (std::size_t i = 0; i < vector1.size(); i++)
                            {
                                sum_of_squares += std::pow(vector1[i] - vector2[i], 2.0);
                            }
                            return std::sqrt(sum_of_squares);
                        }
                    )
                );
            },
            boundaryCondition,
            value_for_constant_padding,
            progress_callback
        );
    }

    //  bilateral_filter template function implementation
    template<class ExecutionPolicy, typename ElementT, class RangeKernel, class SpatialKernel, std::ranges::input_range SizeRange, typename Callback = void(*)(double)>
    requires ((std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>) and
              ((std::same_as<ElementT, RGB>) ||
              (std::same_as<ElementT, RGB_DOUBLE>) ||
              (std::same_as<ElementT, HSV>) ||
              (is_MultiChannel<ElementT>::value)) and
              (std::same_as<std::ranges::range_value_t<SizeRange>, std::size_t> ||
               std::same_as<std::ranges::range_value_t<SizeRange>, int>))
    constexpr static auto bilateral_filter(
        ExecutionPolicy&& execution_policy,
        const Image<ElementT>& input,
        const SizeRange& window_sizes,
        RangeKernel range_kernel,
        SpatialKernel spatial_kernel,
        BoundaryCondition boundaryCondition = BoundaryCondition::mirror,
        Callback progress_callback = nullptr
    )
    {
        return apply_each(
            input,
            [&](auto&& each_plane)
            {
                return bilateral_filter(
                    std::forward<ExecutionPolicy>(execution_policy),
                    each_plane,
                    window_sizes,
                    range_kernel,
                    spatial_kernel,
                    boundaryCondition,
                    progress_callback
                    );
            });
    }

    //  bilateral_filter template function implementation (without Execution Policy)
    template<typename ElementT, class RangeKernel, class SpatialKernel, std::ranges::input_range SizeRange>
    requires(std::same_as<std::ranges::range_value_t<SizeRange>, std::size_t> ||
             std::same_as<std::ranges::range_value_t<SizeRange>, int>)
    constexpr static auto bilateral_filter(
        const Image<ElementT>& input,
        const SizeRange& window_sizes,
        const RangeKernel range_kernel,
        const SpatialKernel spatial_kernel,
        const BoundaryCondition boundaryCondition = BoundaryCondition::mirror
    )
    {
        return bilateral_filter(
            std::execution::seq,
            input,
            window_sizes,
            range_kernel,
            spatial_kernel,
            boundaryCondition
        );
    }

    //  DefaultPatchDistance template struct implementation
    //  Default lambda struct implementation to calculate Mean Squared Error between two patches
    template<typename ElementT, class FloatingType = double>
    struct DefaultPatchDistance
    {
        template<std::ranges::input_range SizeRange, std::ranges::input_range PCenterRange, std::ranges::input_range QCenterRange>
        requires((std::same_as<std::ranges::range_value_t<SizeRange>, std::size_t> or
                  std::same_as<std::ranges::range_value_t<SizeRange>, int>) and
                 (std::same_as<std::ranges::range_value_t<PCenterRange>, std::size_t> or
                  std::same_as<std::ranges::range_value_t<PCenterRange>, int>) and
                 (std::same_as<std::ranges::range_value_t<QCenterRange>, std::size_t> or
                  std::same_as<std::ranges::range_value_t<QCenterRange>, int>))
        constexpr FloatingType operator()(
            const Image<ElementT>& large_window,
            const PCenterRange& p_center,
            const QCenterRange& q_center,
            const SizeRange& patch_sizes) const
        {
            auto p_image = subimage(std::execution::seq, large_window, patch_sizes, p_center);
            auto q_image = subimage(std::execution::seq, large_window, patch_sizes, q_center);
            
            auto diff_image = pixelwise_transform(
                [](const auto& pixel1, const auto& pixel2)
                {
                    if constexpr (is_complex<ElementT>::value)
                    {
                        auto diff = pixel1 - pixel2;
                        auto diff_sq = static_cast<FloatingType>(std::norm(diff));
                        return diff_sq;
                    }
                    else
                    {
                        FloatingType diff = static_cast<FloatingType>(pixel1) - static_cast<FloatingType>(pixel2);
                        auto diff_sq = diff * diff;
                        return diff_sq;
                    }
                },
                p_image,
                q_image
            );
            
            return static_cast<FloatingType>(mean(diff_image));
        }
    };

    //  DefaultWeightCalculation template struct implementation
    // Default lambda struct implementation to calculate weight based on distance
    template<class FloatingType = double>
    struct DefaultWeightCalculation
    {
        FloatingType h;

        constexpr DefaultWeightCalculation(const FloatingType h_val) : h(h_val)
        {
        }

        constexpr FloatingType operator()(const FloatingType dist) const
        {
            return std::exp(-dist / (h * h));
        }
    };

    //  increase_intensity template function implementation
    template<typename ElementT, class TimesT>
    requires (std::same_as<ElementT, RGB> || std::same_as<ElementT, RGB_DOUBLE>)
    constexpr static auto increase_intensity(const Image<ElementT>& input, const TimesT times)
    {
        auto HSV_image = TinyDIP::rgb2hsv(input);
        auto Hplane = TinyDIP::getHplane(HSV_image);
        auto Splane = TinyDIP::getSplane(HSV_image);
        auto Vplane = TinyDIP::getVplane(HSV_image);
        return hsv2rgb(constructHSV(Hplane, Splane, multiplies(Vplane, times)));
    }

    //  sort template function implementation
    template<class ElementT>
    constexpr static auto sort(const Image<ElementT>& input)
    {
        auto input_vector = input.getImageData();
        std::ranges::sort(input_vector);
        return input_vector;
    }

    //  draw_point template function implementation
    template<typename ElementT, std::size_t dimension = 2>
    static auto draw_point(
        const Image<ElementT>& input,
        Point<dimension> point,
        ElementT draw_value = ElementT{},
        std::size_t radius = 3
        )
    {
        auto point_x = point.p[0];
        auto point_y = point.p[1];
        auto output = input;
        auto height = input.getHeight();
        auto width = input.getWidth();
        #pragma omp parallel for collapse(2)
        for (std::size_t y = point_y - radius; y <= point_y + radius; ++y)
        {
            for (std::size_t x = point_x - radius; x <= point_x + radius; ++x)
            {
                if (x >= width || y >= height)
                {
                    continue;
                }
                if(std::pow(static_cast<double>(x) - static_cast<double>(point_x), 2.0) +
                   std::pow(static_cast<double>(y) - static_cast<double>(point_y), 2.0) < std::pow(radius, 2))
                {
                    output.at_without_boundary_check(x, y) = draw_value;
                }
            }
        }
        return output;
    }

    //  draw_points template function implementation
    template<typename ElementT, std::size_t dimension = 2>
    constexpr static auto draw_points(
        const Image<ElementT>& input,
        std::vector<Point<dimension>> points,
        ElementT draw_value = ElementT{},
        std::size_t radius = 3
    )
    {
        auto output = input;
        for (auto&& each_point : points)
        {
            output = draw_point(output, each_point, draw_value, radius);
        }
        return output;
    }
    
    //  draw_circle template function implementation
    //  https://codereview.stackexchange.com/q/293417/231235
    //  Test: https://godbolt.org/z/7zKfhG3x9
    //  Test with output.set: https://godbolt.org/z/1GYdrbs5q
    template<typename ElementT>
    constexpr static auto draw_circle(
        const Image<ElementT>& input,
        std::tuple<std::size_t, std::size_t> central_point,
        std::size_t radius = 2,
        ElementT draw_value = ElementT{}
    )
    {
        if (input.getDimensionality() != 2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        auto point_x = std::get<0>(central_point);
        auto point_y = std::get<1>(central_point);
        auto output = input;
        auto height = input.getHeight();
        auto width = input.getWidth();
        if (radius <= 0)
        {
            // early out avoids y going negative in loop
            return output;
        }
        for (std::ptrdiff_t x = 0, y = radius; x <= y; x++)
        {
            // try to decrement y, then accept or revert
            y--;
            if (x * x + y * y < radius * radius)
            {
                y++;
            }
            // do nothing if out of bounds, otherwise draw
            output.set(std::make_tuple(point_x + x, point_y + y), draw_value);
            output.set(std::make_tuple(point_x - x, point_y + y), draw_value);
            output.set(std::make_tuple(point_x + x, point_y - y), draw_value);
            output.set(std::make_tuple(point_x - x, point_y - y), draw_value);
            output.set(std::make_tuple(point_x + y, point_y + x), draw_value);
            output.set(std::make_tuple(point_x - y, point_y + x), draw_value);
            output.set(std::make_tuple(point_x + y, point_y - x), draw_value);
            output.set(std::make_tuple(point_x - y, point_y - x), draw_value);
        }
        return output;
    }

    /**
    * draw_line template function implementation
    * @brief Draws a line on an image canvas using Bresenham's algorithm.
    */
    template<typename ElementT>
    Image<ElementT> draw_line(const Image<ElementT>& canvas, Point<2> p1, Point<2> p2, const ElementT color)
    {
        if (canvas.getDimensionality() != 2)
        {
            throw std::runtime_error("Unsupported dimension!");
        }
        auto output = canvas;
        auto x1 = static_cast<long>(p1.p[0]);
        auto y1 = static_cast<long>(p1.p[1]);
        auto x2 = static_cast<long>(p2.p[0]);
        auto y2 = static_cast<long>(p2.p[1]);

        const long dx = std::abs(x2 - x1);
        const long dy = -std::abs(y2 - y1);
        long sx = (x1 < x2) ? 1 : -1;
        long sy = (y1 < y2) ? 1 : -1;
        long err = dx + dy;

        while (true)
        {
            if (x1 >= 0 && x1 < output.getWidth() && y1 >= 0 && y1 < output.getHeight())
            {
                output.at(static_cast<std::size_t>(x1), static_cast<std::size_t>(y1)) = color;
            }

            if (x1 == x2 && y1 == y2) break;
            
            long e2 = 2 * err;
            if (e2 >= dy)
            {
                err += dy;
                x1 += sx;
            }
            if (e2 <= dx)
            {
                err += dx;
                y1 += sy;
            }
        }
        return output;
    }

    //  to_complex template function implementation
    template<class ExecutionPolicy, typename ElementT, std::size_t Size>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr static auto to_complex(ExecutionPolicy&& execution_policy, const MultiChannel<ElementT, Size> input)
    {
        std::array<std::complex<ElementT>, Size> output;
        std::transform(
            std::forward<ExecutionPolicy>(execution_policy),
            std::ranges::cbegin(input.channels),
            std::ranges::cend(input.channels),
            std::ranges::begin(output),
            [&](auto&& element) { return static_cast<std::complex<ElementT>>(element); }
        );
        return MultiChannel<std::complex<ElementT>, Size>{output};
    }

    //  to_complex template function implementation
    template<typename ElementT, std::size_t Size>
    constexpr static auto to_complex(const MultiChannel<ElementT, Size> input)
    {
        return to_complex(std::execution::seq, input);
    }
    
    //  to_complex template function implementation
    template<typename ElementT = double>
    constexpr static auto to_complex(const Image<ElementT>& input)
    {
        if constexpr ((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>) || is_MultiChannel<ElementT>::value)
        {
            return apply_each(input, [&](auto&& planes) { return to_complex(planes); });
        }
        else
        {
            Image<std::complex<ElementT>> output_image(
                TinyDIP::recursive_transform<1>([](auto&& _input) { return std::complex{ _input, ElementT{} }; }, input.getImageData()),
                input.getSize()
            );
            return output_image;
        }
    }

    //  to_complex template function implementation (with Execution Policy)
    template<class ExecutionPolicy, typename ElementT = double>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr static auto to_complex(ExecutionPolicy&& execution_policy, const Image<ElementT>& input)
    {
        if constexpr ((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>))
        {
            return apply_each(input, [&](auto&& planes) { return to_complex(std::forward<ExecutionPolicy>(execution_policy), planes); });
        }
        else
        {
            Image<std::complex<ElementT>> output_image(
                TinyDIP::recursive_transform<1>(std::forward<ExecutionPolicy>(execution_policy), [](auto&& _input) { return std::complex{ _input, ElementT{} }; }, input.getImageData()),
                input.getSize()
            );
            return output_image;
        }
    }

    //  to_double template function implementation (with Execution Policy)
    template<class ExecutionPolicy, typename ElementT = double>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr static auto to_double(ExecutionPolicy&& execution_policy, const Image<ElementT>& input)
    {
        if constexpr ((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>))
        {
            return apply_each(input, [&](auto&& planes) { return to_double(std::forward<ExecutionPolicy>(execution_policy), planes); });
        }
        else
        {
            Image<double> output_image(
                TinyDIP::recursive_transform<1>(std::forward<ExecutionPolicy>(execution_policy), [](auto&& _input) { return static_cast<double>(_input); }, input.getImageData()),
                input.getSize()
            );
            return output_image;
        }
    }

    //  to_double template function implementation
    template<typename ElementT = double>
    constexpr static auto to_double(const Image<ElementT>& input)
    {
        return to_double(std::execution::seq, input);
    }

    //  to_string template function implementation
    template<typename ElementT = double>
    constexpr static auto to_string(const Image<ElementT>& input)
    {
        Image<std::string> output_image(
            TinyDIP::recursive_transform<1>([](auto&& _input) { return std::to_string(_input); }, input.getImageData()),
            input.getSize()
        );
        return output_image;
    }



    //  sin template function implementation
    template<typename ElementT = double>
    constexpr static auto sin(const Image<ElementT>& input)
    {
        if constexpr ((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>) || is_MultiChannel<ElementT>::value)
        {
            return apply_each(input, [&](auto&& planes) { return sin(planes); });
        }
        else
        {
            Image<ElementT> output_image(
                TinyDIP::recursive_transform<1>([](auto&& _input) { return std::sin(_input); }, input.getImageData()),
                input.getSize()
            );
            return output_image;
        }
    }

    //  cos template function implementation
    template<typename ElementT = double>
    constexpr static auto cos(const Image<ElementT>& input)
    {
        if constexpr ((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>) || is_MultiChannel<ElementT>::value)
        {
            return apply_each(input, [&](auto&& planes) { return cos(planes); });
        }
        else
        {
            Image<ElementT> output_image(
                TinyDIP::recursive_transform<1>([](auto&& _input) { return std::cos(_input); }, input.getImageData()),
                input.getSize()
            );
            return output_image;
        }
    }

    //  tan template function implementation
    template<typename ElementT = double>
    constexpr static auto tan(const Image<ElementT>& input)
    {
        if constexpr ((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>) || is_MultiChannel<ElementT>::value)
        {
            return apply_each(input, [&](auto&& planes) { return tan(planes); });
        }
        else
        {
            Image<ElementT> output_image(
                TinyDIP::recursive_transform<1>([&](auto&& _input) { return std::tan(_input); }, input.getImageData()),
                input.getSize()
            );
            return output_image;
        }
    }

    //  cot template function implementation
    template<typename ElementT = double>
    constexpr static auto cot(const Image<ElementT>& input)
    {
        if constexpr ((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>) || is_MultiChannel<ElementT>::value)
        {
            return apply_each(input, [&](auto&& planes) { return cot(planes); });
        }
        else if constexpr (is_complex<ElementT>::value)
        {
            Image<ElementT> output_image(
                TinyDIP::recursive_transform<1>([&](auto&& _input) { return std::complex{ static_cast<ElementT>(1) } / std::tan(_input); }, input.getImageData()),
                input.getSize()
            );
            return output_image;
        }
        else
        {
            Image<ElementT> output_image(
                TinyDIP::recursive_transform<1>([&](auto&& _input) { return 1 / std::tan(_input); }, input.getImageData()),
                input.getSize()
            );
            return output_image;
        }
    }

    //  sec template function implementation
    template<typename ElementT = double>
    constexpr static auto sec(const Image<ElementT>& input)
    {
        if constexpr ((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>) || is_MultiChannel<ElementT>::value)
        {
            return apply_each(input, [&](auto&& planes) { return sec(planes); });
        }
        else if constexpr (is_complex<ElementT>::value)
        {
            Image<ElementT> output_image(
                TinyDIP::recursive_transform<1>([&](auto&& _input) { return std::complex{ static_cast<ElementT>(1) } / std::cos(_input); }, input.getImageData()),
                input.getSize()
            );
            return output_image;
        }
        else
        {
            Image<ElementT> output_image(
                TinyDIP::recursive_transform<1>([&](auto&& _input) { return 1 / std::cos(_input); }, input.getImageData()),
                input.getSize()
            );
            return output_image;
        }
    }

    //  csc template function implementation
    template<typename ElementT = double>
    constexpr static auto csc(const Image<ElementT>& input)
    {
        if constexpr ((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>) || is_MultiChannel<ElementT>::value)
        {
            return apply_each(input, [&](auto&& planes) { return csc(planes); });
        }
        else if constexpr (is_complex<ElementT>::value)
        {
            Image<ElementT> output_image(
                TinyDIP::recursive_transform<1>([&](auto&& _input) { return std::complex{ static_cast<ElementT>(1) } / std::sin(_input); }, input.getImageData()),
                input.getSize()
            );
            return output_image;
        }
        else
        {
            Image<ElementT> output_image(
                TinyDIP::recursive_transform<1>([&](auto&& _input) { return 1 / std::sin(_input); }, input.getImageData()),
                input.getSize()
            );
            return output_image;
        }
    }

    //  asin template function implementation
    template<typename ElementT = double>
    constexpr static auto asin(const Image<ElementT>& input)
    {
        if constexpr ((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>) || is_MultiChannel<ElementT>::value)
        {
            return apply_each(input, [&](auto&& planes) { return asin(planes); });
        }
        else
        {
            Image<ElementT> output_image(
                TinyDIP::recursive_transform<1>([&](auto&& _input) { return std::asin(_input); }, input.getImageData()),
                input.getSize()
            );
            return output_image;
        }
    }

    //  acos template function implementation
    template<typename ElementT = double>
    constexpr static auto acos(const Image<ElementT>& input)
    {
        if constexpr ((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>) || is_MultiChannel<ElementT>::value)
        {
            return apply_each(input, [&](auto&& planes) { return acos(planes); });
        }
        else
        {
            Image<ElementT> output_image(
                TinyDIP::recursive_transform<1>([&](auto&& _input) { return std::acos(_input); }, input.getImageData()),
                input.getSize()
            );
            return output_image;
        }
    }

    /**
     * SubpixelPoint2D struct template definition
     * @brief Continuous floating-point 2D image coordinate preserving sub-pixel precision.
     */
    template<std::floating_point FloatingType = double>
    struct SubpixelPoint2D
    {
        FloatingType x{};
        FloatingType y{};

        constexpr bool operator==(const SubpixelPoint2D&) const noexcept = default;

        [[nodiscard]] constexpr operator Point<2>() const noexcept
        {
            const std::size_t rx = (x > FloatingType{})
                ? static_cast<std::size_t>(x + static_cast<FloatingType>(0.5))
                : std::size_t{ 0 };
            const std::size_t ry = (y > FloatingType{})
                ? static_cast<std::size_t>(y + static_cast<FloatingType>(0.5))
                : std::size_t{ 0 };
            return Point<2>{ rx, ry };
        }
    };

    /**
     * Keypoint2D struct template definition
     * @brief Sub-pixel scale- and orientation-aware 2D feature keypoint.
     */
    template<std::floating_point FloatingType = double>
    struct Keypoint2D
    {
        FloatingType x{};
        FloatingType y{};
        FloatingType scale = static_cast<FloatingType>(1.6);
        FloatingType orientation = FloatingType{};
        FloatingType response = FloatingType{};
        std::size_t octave = 0;
        std::size_t scale_level = 0;

        [[nodiscard]] constexpr SubpixelPoint2D<FloatingType> position() const noexcept
        {
            return SubpixelPoint2D<FloatingType>{ x, y };
        }

        [[nodiscard]] constexpr operator Point<2>() const noexcept
        {
            return static_cast<Point<2>>(position());
        }
    };

    namespace SIFT_impl {
        /*  is_it_extremum template function implementation
            input1, input2 and input3 are 3 * 3 images. If the center pixel (at location (1,1) ) of input2 is the largest / smallest one, 
            return true; otherwise, return false.
            Test: https://godbolt.org/z/Kb34EW5Yj
            Test [Updated]: https://godbolt.org/z/bsG96hEn9
        */
        template<typename ElementT>
        requires ((std::floating_point<ElementT> || std::integral<ElementT>) &&
                  (!std::same_as<std::remove_cv_t<ElementT>, bool>))
        constexpr static bool is_it_extremum(
            const Image<ElementT>& input1,
            const Image<ElementT>& input2,
            const Image<ElementT>& input3,
            const double threshold = 0.03)
        {
            for (auto* input : { &input1, &input2, &input3 })
            {
                if (input->getDimensionality() != 2)
                {
                    throw std::runtime_error("Unsupported dimensionality");
                }
                if (input->getWidth() != 3 || input->getHeight() != 3)
                {
                    throw std::runtime_error("Unsupported size");
                }
            }
            auto center_pixel = input2.at(static_cast<std::size_t>(1), static_cast<std::size_t>(1));
            auto input2_img_data = input2.getImageData();
            input2_img_data.erase(std::ranges::cbegin(input2_img_data) + 4);                         //  https://stackoverflow.com/a/875117/6667035
            if (abs(center_pixel) <= threshold)
            {
                return false;
            }
            auto image_datas = { input1.getImageData(), input2_img_data, input3.getImageData() };
            if (recursive_all_of<2>(image_datas, [&](auto&& i) { return center_pixel > i; }))
            {
                return true;
            }
            if (recursive_all_of<2>(image_datas, [&](auto&& i) { return center_pixel < i; }))
            {
                return true;
            }
            return false;
        }

        // Allocation-free 3x3x3 scale-space extremum check at interior pixel (x, y)
        template<typename ElementT>
        requires ((std::floating_point<ElementT> || std::integral<ElementT>) &&
                  (!std::same_as<std::remove_cv_t<ElementT>, bool>))
        [[nodiscard]] constexpr static bool is_extremum_3d_at(
            const Image<ElementT>& prev_img,
            const Image<ElementT>& curr_img,
            const Image<ElementT>& next_img,
            const std::size_t x,
            const std::size_t y,
            const double threshold) noexcept
        {
            const ElementT c = curr_img.at_without_boundary_check(x, y);
            if (std::abs(static_cast<double>(c)) <= threshold)
            {
                return false;
            }

            if (c > prev_img.at_without_boundary_check(x, y))
            {
                for (std::ptrdiff_t dy = -1; dy <= 1; ++dy)
                {
                    const std::size_t ny = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(y) + dy);
                    for (std::ptrdiff_t dx = -1; dx <= 1; ++dx)
                    {
                        const std::size_t nx = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(x) + dx);
                        if (!(c > prev_img.at_without_boundary_check(nx, ny)) ||
                            !(c > next_img.at_without_boundary_check(nx, ny)))
                        {
                            return false;
                        }
                        if ((dx != 0 || dy != 0) && !(c > curr_img.at_without_boundary_check(nx, ny)))
                        {
                            return false;
                        }
                    }
                }
                return true;
            }
            else if (c < prev_img.at_without_boundary_check(x, y))
            {
                for (std::ptrdiff_t dy = -1; dy <= 1; ++dy)
                {
                    const std::size_t ny = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(y) + dy);
                    for (std::ptrdiff_t dx = -1; dx <= 1; ++dx)
                    {
                        const std::size_t nx = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(x) + dx);
                        if (!(c < prev_img.at_without_boundary_check(nx, ny)) ||
                            !(c < next_img.at_without_boundary_check(nx, ny)))
                        {
                            return false;
                        }
                        if ((dx != 0 || dy != 0) && !(c < curr_img.at_without_boundary_check(nx, ny)))
                        {
                            return false;
                        }
                    }
                }
                return true;
            }
            return false;
        }

        template<typename ElementT>
        requires ((std::floating_point<ElementT> || std::integral<ElementT>) &&
                  (!std::same_as<std::remove_cv_t<ElementT>, bool>))
        struct Hessian2D
        {
            ElementT dxx;
            ElementT dyy;
            ElementT dxy;
            ElementT det;
        };

        template<typename ElementT>
        requires ((std::floating_point<ElementT> || std::integral<ElementT>) &&
                  (!std::same_as<std::remove_cv_t<ElementT>, bool>))
        [[nodiscard]] constexpr Hessian2D<ElementT> compute_hessian_2d(const Image<ElementT>& input)
        {
            const ElementT center2 = 2.0 * input.at(std::size_t{ 1 }, std::size_t{ 1 });
            const ElementT dxx = input.at(std::size_t{ 2 }, std::size_t{ 1 }) + input.at(std::size_t{ 0 }, std::size_t{ 1 }) - center2;
            const ElementT dyy = input.at(std::size_t{ 1 }, std::size_t{ 2 }) + input.at(std::size_t{ 1 }, std::size_t{ 0 }) - center2;
            const ElementT dxy = (
                input.at(std::size_t{ 2 }, std::size_t{ 2 }) -
                input.at(std::size_t{ 2 }, std::size_t{ 0 }) -
                input.at(std::size_t{ 0 }, std::size_t{ 2 }) +
                input.at(std::size_t{ 0 }, std::size_t{ 0 })
            ) / 4.0;
            return Hessian2D<ElementT>{ dxx, dyy, dxy, dxx * dyy - dxy * dxy };
        }

        // Exact 3x3 linear solver with partial pivoting for 3D (x, y, scale) Taylor Hessian system H * delta = rhs
        template<std::floating_point FloatingType = double>
        [[nodiscard]] constexpr static bool solve_3x3_linear_system(
            std::array<std::array<FloatingType, 4>, 3> aug,
            std::array<FloatingType, 3>& out_sol) noexcept
        {
            for (std::size_t col = 0; col < 3; ++col)
            {
                std::size_t pivot_row = col;
                FloatingType max_abs = std::abs(aug[col][col]);
                for (std::size_t r = col + 1; r < 3; ++r)
                {
                    const FloatingType cand = std::abs(aug[r][col]);
                    if (cand > max_abs)
                    {
                        max_abs = cand;
                        pivot_row = r;
                    }
                }
                if (max_abs <= static_cast<FloatingType>(1e-12))
                {
                    return false;
                }
                if (pivot_row != col)
                {
                    std::swap(aug[col], aug[pivot_row]);
                }
                const FloatingType inv_piv = static_cast<FloatingType>(1) / aug[col][col];
                for (std::size_t r = col + 1; r < 3; ++r)
                {
                    const FloatingType factor = aug[r][col] * inv_piv;
                    for (std::size_t c = col; c < 4; ++c)
                    {
                        aug[r][c] -= factor * aug[col][c];
                    }
                }
            }
            for (int r = 2; r >= 0; --r)
            {
                const auto ur = static_cast<std::size_t>(r);
                FloatingType s = aug[ur][3];
                for (std::size_t c = ur + 1; c < 3; ++c)
                {
                    s -= aug[ur][c] * out_sol[c];
                }
                out_sol[ur] = s / aug[ur][ur];
            }
            return std::isfinite(out_sol[0]) && std::isfinite(out_sol[1]) && std::isfinite(out_sol[2]);
        }

        template<std::ranges::range ContainerT, std::ranges::input_range SourceRangeT>
        requires (std::movable<std::ranges::range_value_t<SourceRangeT>> &&
                  std::constructible_from<std::ranges::range_value_t<ContainerT>, std::ranges::range_rvalue_reference_t<SourceRangeT>> &&
                  requires(ContainerT& dst, SourceRangeT& src) {
                      dst.insert(std::ranges::end(dst), std::make_move_iterator(std::ranges::begin(src)), std::make_move_iterator(std::ranges::end(src)));
                  })
        void append_keypoints_move(ContainerT& dst, SourceRangeT& src)
        {
            #ifdef __cpp_lib_containers_ranges
            dst.append_range(src | std::views::as_rvalue);
            #else
            dst.insert(
                std::ranges::end(dst),
                std::make_move_iterator(std::ranges::begin(src)),
                std::make_move_iterator(std::ranges::end(src))
            );
            #endif
        }

        //  keypoint_refinement template function implementation
        //  refine the given keypoint's location using Taylor expansion
        template<typename ElementT = double>
        constexpr static auto keypoint_refinement(
            const Image<ElementT>& input,
            const std::tuple<std::size_t, std::size_t>& point
            )
        {
            //  Calculate the gradient at the keypoint (x, y)
            const ElementT first_derivative_x = (input.at(std::size_t{ 2 }, std::size_t{ 1 }) - input.at(std::size_t{ 0 }, std::size_t{ 1 })) / 2.0;
            const ElementT first_derivative_y = (input.at(std::size_t{ 1 }, std::size_t{ 2 }) - input.at(std::size_t{ 1 }, std::size_t{ 0 })) / 2.0;
            const ElementT second_derivative_x = (input.at(std::size_t{ 2 }, std::size_t{ 1 }) + input.at(std::size_t{ 0 }, std::size_t{ 1 }) - 2.0 * input.at(std::size_t{ 1 }, std::size_t{ 1 }));
            const ElementT second_derivative_y = (input.at(std::size_t{ 1 }, std::size_t{ 2 }) + input.at(std::size_t{ 1 }, std::size_t{ 0 }) - 2.0 * input.at(std::size_t{ 1 }, std::size_t{ 1 }));
            const ElementT second_derivative_xy = (input.at(std::size_t{ 2 }, std::size_t{ 2 }) - input.at(std::size_t{ 2 }, std::size_t{ 0 }) - input.at(std::size_t{ 0 }, std::size_t{ 2 }) + input.at(std::size_t{ 0 }, std::size_t{ 0 })) / 4.0;
            const ElementT A = -second_derivative_x / (second_derivative_x * second_derivative_y - second_derivative_xy * second_derivative_xy);
            const ElementT B = second_derivative_xy / (second_derivative_x * second_derivative_y - second_derivative_xy * second_derivative_xy);
            const ElementT C = B;
            const ElementT D = -second_derivative_y / (second_derivative_x * second_derivative_y - second_derivative_xy * second_derivative_xy);
            const ElementT offset_x = A * first_derivative_x + B * first_derivative_y;
            const ElementT offset_y = C * first_derivative_x + D * first_derivative_y;
            return std::make_tuple(
                static_cast<ElementT>(std::get<0>(point)) + offset_x,
                static_cast<ElementT>(std::get<1>(point)) + offset_y);
        }

        //  keypoint_filtering template function implementation
        template<typename ElementT = double>
        constexpr static bool keypoint_filtering(
            const Image<ElementT>& input,
            const ElementT contrast_check_threshold = 8,
            const ElementT edge_response_threshold = 12.1)
        {
            //  Calculate Hessian matrix at the keypoint (x, y)
            const ElementT second_derivative_x = (input.at(std::size_t{ 2 }, std::size_t{ 1 }) + input.at(std::size_t{ 0 }, std::size_t{ 1 }) - 2.0 * input.at(std::size_t{ 1 }, std::size_t{ 1 }));                    //  D_{xx}
            const ElementT second_derivative_y = (input.at(std::size_t{ 1 }, std::size_t{ 2 }) + input.at(std::size_t{ 1 }, std::size_t{ 0 }) - 2.0 * input.at(std::size_t{ 1 }, std::size_t{ 1 }));                    //  D_{yy}
            const ElementT second_derivative_xy = (input.at(std::size_t{ 2 }, std::size_t{ 2 }) - input.at(std::size_t{ 2 }, std::size_t{ 0 }) - input.at(std::size_t{ 0 }, std::size_t{ 2 }) + input.at(std::size_t{ 0 }, std::size_t{ 0 })) / 4.0;  //  D_{xy}
            const ElementT trace_Hessian_matrix = second_derivative_x + second_derivative_y;
            const ElementT determinant_Hessian_matrix = second_derivative_x * second_derivative_y - second_derivative_xy * second_derivative_xy;
            const ElementT principal_curvature_ratio = trace_Hessian_matrix * trace_Hessian_matrix / determinant_Hessian_matrix;
            if (input.at(std::size_t{ 1 }, std::size_t{ 1 }) <= contrast_check_threshold || principal_curvature_ratio >= edge_response_threshold)
            {
                return false;
            }
            return true;
        }

        //  mapping_point template function implementation
        template<class FloatingType = double>
        constexpr static auto mapping_point(
            const std::tuple<FloatingType, FloatingType>& input_location,
            const std::size_t input_width,
            const std::size_t input_height,
            const std::size_t target_width,
            const std::size_t target_height)
        {
            const FloatingType width_percentage = static_cast<FloatingType>(std::get<0>(input_location)) / static_cast<FloatingType>(input_width);
            const FloatingType height_percentage = static_cast<FloatingType>(std::get<1>(input_location)) / static_cast<FloatingType>(input_height);
            return Point<2>{
                static_cast<std::size_t>(width_percentage * static_cast<FloatingType>(target_width)),
                static_cast<std::size_t>(height_percentage * static_cast<FloatingType>(target_height))
            };
        }

        //  find_local_extrema template function implementation
        template<typename ElementT>
        requires ((std::floating_point<ElementT> || std::integral<ElementT>) &&
                  (!std::same_as<std::remove_cv_t<ElementT>, bool>))
        static auto find_local_extrema(
            const Image<ElementT>& input1,
            const Image<ElementT>& input2,
            const Image<ElementT>& input3,
            const std::size_t octave_index,
            const std::size_t scale_index,
            const ElementT contrast_check_threshold = 8,
            const ElementT edge_response_threshold = 12.1,
            const bool perform_keypoint_filtering = true
        )
        {
            if (input1.getDimensionality() != 2 || input2.getDimensionality() != 2 || input3.getDimensionality() != 2)
            {
                throw std::runtime_error("Unsupported dimension!");
            }
            check_size_same(input1, input2, input3);
            if (input1.getWidth() < 3 || input1.getHeight() < 3)
            {
                return std::vector<std::tuple<std::size_t, std::size_t, ElementT, ElementT>>{};
            }

            const int block_size = 3;
            std::vector<std::tuple<std::size_t, std::size_t, ElementT, ElementT>> output;
            const auto width = input1.getWidth() - 1;
            const auto height = input1.getHeight() - 1;

            #pragma omp parallel
            {
                std::vector<std::tuple<std::size_t, std::size_t, ElementT, ElementT>> local_output;

                #pragma omp for nowait
                for (std::ptrdiff_t y_idx = 1; y_idx < static_cast<std::ptrdiff_t>(height); ++y_idx)
                {
                    const auto y = static_cast<std::size_t>(y_idx);
                    for (std::size_t x = 1; x < width; ++x)
                    {
                        if (!is_extremum_3d_at(input1, input2, input3, x, y, static_cast<double>(contrast_check_threshold)))
                        {
                            continue;
                        }
                        const auto subimage2 = subimage(input2, block_size, block_size, x, y);
                        if (!perform_keypoint_filtering || keypoint_filtering(subimage2, contrast_check_threshold, edge_response_threshold))
                        {
                            const auto new_location = keypoint_refinement(subimage2, std::make_tuple(x, y));
                            local_output.emplace_back(
                                octave_index,
                                scale_index,
                                std::get<0>(new_location),
                                std::get<1>(new_location)
                            );
                        }
                    }
                }

                #pragma omp critical
                {
                    append_keypoints_move(output, local_output);
                }
            }

            return output;
        }

        //  generate_octave template function implementation
        template<typename ElementT, typename SigmaT = double>
        requires ((std::floating_point<ElementT> || std::integral<ElementT>) &&
                  (!std::same_as<std::remove_cv_t<ElementT>, bool>) &&
                  (std::floating_point<SigmaT> || std::integral<SigmaT>) &&
                  (!std::same_as<std::remove_cv_t<SigmaT>, bool>))
        static auto generate_octave(
            const Image<ElementT>& input,
            std::size_t number_of_scale_levels = 5,
            SigmaT initial_sigma = 1.6,
            double k = std::numbers::sqrt2_v<double>)
        {
            using DiffImageT = decltype(difference_of_gaussian(input, initial_sigma, initial_sigma));
            std::vector<DiffImageT> difference_of_gaussian_images;
            if (number_of_scale_levels < 2)
            {
                return difference_of_gaussian_images;
            }
            difference_of_gaussian_images.resize(number_of_scale_levels - 1);
            #pragma omp parallel for
            for (int index = 0; index < static_cast<int>(number_of_scale_levels) - 1; ++index)
            {
                difference_of_gaussian_images[static_cast<std::size_t>(index)] =
                    difference_of_gaussian(input, initial_sigma * std::pow(k, index), initial_sigma * std::pow(k, index + 1));
            }
            return difference_of_gaussian_images;
        }

        //  generate_octave template function implementation (Multi-Channel Overload)
        template<typename ElementT, typename SigmaT = double>
        requires((std::floating_point<SigmaT> || std::integral<SigmaT>) and
                 ((std::same_as<ElementT, RGB>) || (std::same_as<ElementT, RGB_DOUBLE>) || (std::same_as<ElementT, HSV>) || (is_MultiChannel<ElementT>::value)) and
                 (!is_bool_data_v<ElementT>) and
                 (!is_complex_data_v<ElementT>) and
                 (std::same_as<image_math_detail::unary_leaf_pixel_t<ElementT>, double> ||
                  requires(const Image<ElementT>& img) { TinyDIP::im2double(img); })
        )
        static auto generate_octave(
            const Image<ElementT>& input,
            const std::size_t number_of_scale_levels = 5,
            const SigmaT initial_sigma = 1.6,
            const double k = std::numbers::sqrt2_v<double>)
        {
            using ScalarT = image_math_detail::unary_leaf_pixel_t<ElementT>;

            // Elegantly elevate raw multi-channel structs directly to double-precision
            // to mathematically prevent apply_each plane-reconstruction mismatches!
            if constexpr (!std::same_as<ScalarT, double>)
            {
                if constexpr (requires { TinyDIP::im2double(input); })
                {
                    return generate_octave(TinyDIP::im2double(input), number_of_scale_levels, initial_sigma, k);
                }
                else
                {
                    // Compile-time firewall preventing recursive descent into unsupported structures
                    static_assert(!std::same_as<ElementT, ElementT>, "Unsupported multi-channel type cannot be dynamically elevated to double precision for DoG.");
                }
            }
            else
            {
                // Safely deduce the exact returned multi-channel image type directly
                auto deduce_type_lambda = [&](auto&& each_plane) 
                {
                    return TinyDIP::difference_of_gaussian(std::forward<decltype(each_plane)>(each_plane), initial_sigma, initial_sigma);
                };
                using MultiChannelDiffT = decltype(apply_each(input, deduce_type_lambda));

                std::vector<MultiChannelDiffT> octaves;

                if (number_of_scale_levels < 2)
                {
                    return octaves;
                }

                // Resize the vector directly for thread-safe assignment in OpenMP
                octaves.resize(number_of_scale_levels - 1);

                #pragma omp parallel for
                for (int i = 0; i < static_cast<int>(number_of_scale_levels) - 1; ++i)
                {
                    // Safely capture 'i' by value and the rest by reference to prevent race conditions
                    octaves[static_cast<std::size_t>(i)] = apply_each(input, [&, i](auto&& each_plane)
                    {
                        const double sig1 = static_cast<double>(initial_sigma) * std::pow(k, static_cast<double>(i));
                        const double sig2 = static_cast<double>(initial_sigma) * std::pow(k, static_cast<double>(i + 1));
                        
                        return TinyDIP::difference_of_gaussian(
                            std::forward<decltype(each_plane)>(each_plane),
                            sig1,
                            sig2
                        );
                    });
                }

                return octaves;
            }
        }

        //  get_potential_keypoint template function implementation
        template<
            typename ExecutionPolicy,
            typename ElementT = double,
            typename SigmaT = double,
            typename ResamplingFunc = default_lanczos_resample<ElementT>
        >
        requires(    std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
                     ((std::floating_point<ElementT> || std::integral<ElementT>) &&
                     (std::floating_point<SigmaT> || std::integral<SigmaT>)) &&
                     (std::invocable<ResamplingFunc, const Image<ElementT>&, std::size_t, std::size_t>) &&
                     (std::convertible_to<
                         std::invoke_result_t<ResamplingFunc, const Image<ElementT>&, std::size_t, std::size_t>,
                         Image<ElementT>
                     >)
            )
        static auto get_potential_keypoint(
            ExecutionPolicy&& exec,
            const Image<ElementT>& input,
            const std::size_t octaves_count = 4,
            const std::size_t number_of_scale_levels = 5,
            const SigmaT initial_sigma = 1.6,           //  sigma is selected to 1.6 based on paper https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf page 10
            const double k = std::numbers::sqrt2_v<double>,
            const ElementT contrast_check_threshold = 8,
            const ElementT edge_response_threshold = 12.1,
            ResamplingFunc&& resampling_function = {}
        )
        {
            if (input.getDimensionality() != 2)
            {
                throw std::runtime_error("Unsupported dimension!");
            }
            //  Generate octaves
            std::vector<std::vector<Image<ElementT>>> octaves;
            octaves.reserve(octaves_count);
            Image<ElementT> base_image = input;
            for (std::size_t octave_index = 0; octave_index < octaves_count; ++octave_index)
            {
                if ((static_cast<double>(base_image.getWidth()) / 2.0) < 10 ||
                    (static_cast<double>(base_image.getHeight()) / 2.0) < 10)
                {
                    break;
                }
                std::cout << "new_width:" << static_cast<std::size_t>(static_cast<double>(base_image.getWidth()) / 2.0) << '\n'
                    << "new_height:" << static_cast<std::size_t>(static_cast<double>(base_image.getHeight()) / 2.0) << '\n';
                octaves.emplace_back(generate_octave(base_image, number_of_scale_levels, initial_sigma, k));
                base_image = std::invoke(
                    std::forward<ResamplingFunc>(resampling_function),
                    base_image,
                    static_cast<std::size_t>(static_cast<double>(base_image.getWidth()) / 2.0),
                    static_cast<std::size_t>(static_cast<double>(base_image.getHeight()) / 2.0)
                );
            }

            //  Find potential KeyPoints
            /*  KeyPoint structure: octave_index, scale_index + 1, location_x, location_y
            */
            std::vector<std::tuple<std::size_t, std::size_t, ElementT, ElementT>> keypoints;
            // Check the execution policy at compile-time
            if constexpr (
                std::is_same_v<std::remove_cvref_t<ExecutionPolicy>, std::execution::sequenced_policy>
            )
            {
                // SERIAL VERSION (for std::execution::seq)
                // No OpenMP, just plain loops.
                for (int octave_index = 0; octave_index < octaves_count; ++octave_index)
                {
                    auto each_octave = octaves[octave_index];
                    for (int scale_index = 0; scale_index < each_octave.size() - 2; ++scale_index)
                    {
                        //  `find_local_extrema` function is already parallelized with OpenMP,
                        //  so we can call it directly here without additional parallelization.
                        auto new_points = find_local_extrema(
                            each_octave[scale_index],
                            each_octave[scale_index + 1],
                            each_octave[scale_index + 2],
                            octave_index,
                            scale_index,
                            contrast_check_threshold,
                            edge_response_threshold,
                            false);                         //  set `perform_keypoint_filtering` to false here, since we want to keep more keypoints to the original image
                        //if `append_range` function is supported
                        #ifdef __cpp_lib_containers_ranges
                        keypoints.append_range(new_points | std::views::as_rvalue);
                        #else
                        for (auto&& element : new_points)
                        {
                            keypoints.emplace_back(element);
                        }
                        #endif
                    }
                }
            }
            else
            {
                // PARALLEL VERSION (for std::execution::par, par_unseq)
                #pragma omp parallel for
                for (int octave_index = 0; octave_index < octaves_count; ++octave_index)
                {
                    auto each_octave = octaves[octave_index];
                    #pragma omp parallel for
                    for (int scale_index = 0; scale_index < each_octave.size() - 2; ++scale_index)
                    {
                        auto new_points = find_local_extrema(
                            each_octave[scale_index],
                            each_octave[scale_index + 1],
                            each_octave[scale_index + 2],
                            octave_index,
                            scale_index,
                            contrast_check_threshold,
                            edge_response_threshold,
                            false);                     //  set `perform_keypoint_filtering` to false here, since we want to keep more keypoints to the original image
                        // This block ensures only one thread at a time
                        // can modify the 'keypoints' vector.
                        #pragma omp critical
                        {
                            //if `append_range` function is supported
                            #ifdef __cpp_lib_containers_ranges
                            keypoints.append_range(new_points | std::views::as_rvalue);
                            #else
                            for (auto&& element : new_points)
                            {
                                keypoints.emplace_back(element);
                            }
                            #endif
                        }
                    }
                }
            }

            //  mapping keypoints in different scale to the original image
            std::vector<Point<2>> mapped_keypoints;
            for (auto&& each_keypoint : keypoints)
            {
                auto input_width = octaves[std::get<0>(each_keypoint)][0].getWidth();
                auto input_height = octaves[std::get<0>(each_keypoint)][0].getHeight();
                mapped_keypoints.emplace_back(
                    mapping_point(
                        std::make_tuple(std::get<2>(each_keypoint), std::get<3>(each_keypoint)),
                        input_width,
                        input_height,
                        input.getWidth(),
                        input.getHeight()
                    ));
            }

            return mapped_keypoints;
        }

        //  get_potential_keypoint template function implementation
        template<
            typename ElementT = double,
            typename SigmaT = double,
            typename ResamplingFunc = default_lanczos_resample<ElementT>
        >
        requires(   ((std::floating_point<ElementT> || std::integral<ElementT>) &&
                     (std::floating_point<SigmaT> || std::integral<SigmaT>)) &&
                     (std::invocable<ResamplingFunc, const Image<ElementT>&, std::size_t, std::size_t>) &&
                     (std::convertible_to<
                         std::invoke_result_t<ResamplingFunc, const Image<ElementT>&, std::size_t, std::size_t>,
                         Image<ElementT>
                     >)
            )
        static auto get_potential_keypoint(
            const Image<ElementT>& input,
            const std::size_t octaves_count = 4,
            const std::size_t number_of_scale_levels = 5,
            const SigmaT initial_sigma = 1.6,           //  sigma is selected to 1.6 based on paper https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf page 10
            const double k = std::numbers::sqrt2_v<double>,
            const ElementT contrast_check_threshold = 8,
            const ElementT edge_response_threshold = 12.1,
            ResamplingFunc&& resampling_function = {}
        )
        {
            return get_potential_keypoint(
                std::execution::seq,
                input,
                octaves_count,
                number_of_scale_levels,
                initial_sigma,
                k,
                contrast_check_threshold,
                edge_response_threshold,
                resampling_function
            );
        }

        //  compute_each_pixel_orientation template function implementation
        /*  input is 3 * 3 image, calculate the gradient magnitude
        *    M(1, 1) = ((input(2, 1) - input(0, 1))^(2) + (input(1, 2) - input(1, 0))^(2))^(1/2)
        *   orientation
        *    θ(1, 1) = tan^(-1)((input(1, 2) - input(1, 0)) / (input(2, 1) - input(0, 1)))
        *   the value range of orientation is 0° ~ 360°
		*   Reference: https://en.wikipedia.org/wiki/Scale-invariant_feature_transform
        *   Reference: https://codereview.stackexchange.com/a/298302/231235
        */
        template<typename ElementT, class FloatingType = double>
        constexpr static auto compute_each_pixel_orientation(const Image<ElementT>& input)
        {
            if (input.getDimensionality() != 2)
            {
                throw std::runtime_error("Unsupported dimension!");
            }
            if (input.getWidth() != 3 || input.getHeight() != 3)
                throw std::runtime_error("Input size error!");
            auto dx = (static_cast<FloatingType>(input.at_without_boundary_check(static_cast<std::size_t>(2), static_cast<std::size_t>(1))) - static_cast<FloatingType>(input.at_without_boundary_check(static_cast<std::size_t>(0), static_cast<std::size_t>(1))));
            auto dy = (static_cast<FloatingType>(input.at_without_boundary_check(static_cast<std::size_t>(1), static_cast<std::size_t>(2))) - static_cast<FloatingType>(input.at_without_boundary_check(static_cast<std::size_t>(1), static_cast<std::size_t>(0))));
            FloatingType gradient_magnitude = std::hypot(dx, dy);
            FloatingType orientation = std::atan2(dy, dx);
            orientation *= (180.0 / std::numbers::pi_v<FloatingType>);
            orientation += 180;
            return std::make_tuple(gradient_magnitude, orientation);
        }

        //  get_orientation_histogram template function implementation
        template<typename ElementT>
        requires((std::floating_point<ElementT> || std::integral<ElementT>))
        constexpr static auto get_orientation_histogram(
            const Image<ElementT>& input,
            const Point<2> point,
            std::size_t block_size = 3
        )
        {
            if (input.getDimensionality() != 2)
            {
                throw std::runtime_error("Unsupported dimension!");
            }
            std::vector<double> raw_histogram;
            raw_histogram.resize(37);
            for (std::size_t y = point.p[1] - block_size; y <= point.p[1] + block_size; ++y)
            {
                for (std::size_t x = point.p[0] - block_size; x <= point.p[0] + block_size; ++x)
                {
                    if (x >= input.getWidth() || y >= input.getHeight())
                    {
                        continue;
                    }
                    auto each_pixel_orientation = compute_each_pixel_orientation(subimage(input, 3, 3, x, y));
                    std::size_t bin_index = static_cast<std::size_t>(std::get<1>(each_pixel_orientation) / 10.0);
                    raw_histogram[bin_index] += std::get<0>(each_pixel_orientation);
                }
            }
            return raw_histogram;
        }

        //  get_keypoint_descriptor template function implementation
        template<typename ElementT, class FloatingType = double>
        requires((std::floating_point<ElementT> || std::integral<ElementT>))
        constexpr static auto get_keypoint_descriptor(
            const Image<ElementT>& input,
            const Point<2>& keypoint_location,
            const std::size_t block_size = 8
        )
        {
            //  Calculate Gradient Magnitudes and Orientations for 16x16 neighborhood
            Image<std::tuple<FloatingType, FloatingType>> pixel_orientations(block_size * 2, block_size * 2);
            const auto center_x = keypoint_location.p[0];
            const auto center_y = keypoint_location.p[1];
            for (std::size_t y = center_y - block_size; y < center_y + block_size; ++y)
            {
                for (std::size_t x = center_x - block_size; x < center_x + block_size; ++x)
                {
                    if (x >= input.getWidth() || y >= input.getHeight())
                    {
                        continue;
                    }
                    pixel_orientations.at(x - center_x + block_size, y - center_y + block_size) =
                        compute_each_pixel_orientation<ElementT, FloatingType>(subimage(input, 3, 3, x, y));
                }
            }
            
            //  Group Pixels into 4x4 Subregions
            Image<std::vector<double>> subregion_orientations(4, 4);
            for (std::size_t subregion_y = 0; subregion_y < 4; ++subregion_y)
            {
                for (std::size_t subregion_x = 0; subregion_x < 4; ++subregion_x)
                {
                    std::vector<double> raw_histogram;
                    raw_histogram.resize(8);
                    for (std::size_t y = 0; y < 4; ++y)
                    {
                        for (std::size_t x = 0; x < 4; ++x)
                        {
                            auto each_pixel_orientation =
                                pixel_orientations.at(subregion_x * 4 + x, subregion_y * 4 + y);
                            std::size_t bin_index = static_cast<std::size_t>(std::get<1>(each_pixel_orientation) / 45.0);
                            bin_index = bin_index == 8 ? 7 : bin_index;
                            raw_histogram[bin_index] += std::get<0>(each_pixel_orientation);
                        }
                    }
                    subregion_orientations.at(subregion_x, subregion_y) = raw_histogram;
                }
            }
            std::vector<double> feature_vector;
            feature_vector.reserve(128);
            for (std::size_t subregion_y = 0; subregion_y < subregion_orientations.getHeight(); ++subregion_y)
            {
                for (std::size_t subregion_x = 0; subregion_x < subregion_orientations.getWidth(); ++subregion_x)
                {
                    #ifdef USE_APPEND_RANGE
                    feature_vector.append_range(subregion_orientations.at(subregion_x, subregion_y));
                    #else
                    for (auto&& element : subregion_orientations.at(subregion_x, subregion_y))
                    {
                        feature_vector.emplace_back(element);
                    }
                    #endif
                }
            }
            return feature_vector;
        }
    }                                   //  namespace SIFT_impl

    // A type alias for clarity
    using SiftDescriptor = std::vector<double>;

    /**
     * @brief An enumeration to select the robust model estimation algorithm.
     */
    enum class RobustEstimatorMethod
    {
        RANSAC, // Random Sample Consensus
        MSAC    // M-Estimator Sample Consensus
    };

    /**
     * SiftParams struct template definition
     * @brief A struct to hold all tunable parameters for the SIFT feature detector.
     */
    template<std::floating_point FloatingType = double>
    struct SiftParams
    {
        std::size_t octaves_count = 4;
        std::size_t number_of_scale_levels = 5;
        FloatingType initial_sigma = 1.6;
		FloatingType k = std::numbers::sqrt2_v<FloatingType>;
        FloatingType contrast_check_threshold = 8;
        FloatingType edge_response_threshold = 12.1;
    };

    /**
     * operator<< overload for SiftParams template struct
     * @brief Overloads the stream insertion operator for SiftParams for easy printing.
     */
    template<std::floating_point FloatingType, typename OStreamT = std::ostream>
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    std::ostream& operator<<(OStreamT& os, const SiftParams<FloatingType>& params)
    {
        os << "SiftParams:\n"
            << "  - Octaves Count:          " << params.octaves_count << '\n'
            << "  - Scale Levels:           " << params.number_of_scale_levels << '\n'
            << "  - Initial Sigma:          " << params.initial_sigma << '\n'
			<< "  - K (Scale Multiplier):   " << params.k << '\n'
            << "  - Contrast Threshold:     " << params.contrast_check_threshold << '\n'
            << "  - Edge Threshold:         " << params.edge_response_threshold;
        return os;
    }

    /**
     * find_keypoint_matches template function implementation
     * @brief Finds matching keypoints between two sets of SIFT descriptors using Lowe's ratio test.
     */
    template<
        class ExecutionPolicy,
		class FloatingType = double,
        typename DescriptorT = SiftDescriptor,
        typename DistanceFunction = squared_euclidean_distance,
        std::ranges::input_range RangeType1 = std::vector<DescriptorT>,
        std::ranges::input_range RangeType2 = std::vector<DescriptorT>>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> and
             std::invocable<DistanceFunction, DescriptorT, DescriptorT> &&
             std::convertible_to<
                 std::invoke_result_t<DistanceFunction, DescriptorT, DescriptorT>,
                 FloatingType
             > &&
             std::same_as<std::ranges::range_value_t<RangeType1>, DescriptorT> &&
             std::same_as<std::ranges::range_value_t<RangeType2>, DescriptorT>)
    std::vector<std::pair<std::size_t, std::size_t>> find_keypoint_matches(
        ExecutionPolicy&& policy,
        const RangeType1& descriptors1,
        const RangeType2& descriptors2,
        const FloatingType ratio_threshold,
        DistanceFunction&& dist_func = DistanceFunction{}
        )
    {
        if (descriptors1.empty() || descriptors2.empty())
        {
            return {};
        }

        std::vector<std::pair<std::size_t, std::size_t>> matches;
        std::vector<std::size_t> indices(descriptors1.size());
        std::ranges::iota(indices, 0);

        std::mutex mtx; // Mutex to protect access to the shared 'matches' vector

        std::for_each(std::forward<ExecutionPolicy>(policy), std::ranges::begin(indices), std::ranges::end(indices),
            [&](std::size_t i)
            {
                FloatingType best_dist_sq = std::numeric_limits<FloatingType>::max();
                FloatingType second_best_dist_sq = std::numeric_limits<FloatingType>::max();
                std::size_t best_match_index = static_cast<std::size_t>(-1);

                for (std::size_t j = 0; j < descriptors2.size(); ++j)
                {
                    const FloatingType dist_sq = std::invoke(std::forward<DistanceFunction>(dist_func), descriptors1[i], descriptors2[j]);

                    if (dist_sq < best_dist_sq)
                    {
                        second_best_dist_sq = best_dist_sq;
                        best_dist_sq = dist_sq;
                        best_match_index = j;
                    }
                    else if (dist_sq < second_best_dist_sq)
                    {
                        second_best_dist_sq = dist_sq;
                    }
                }

                // Apply Lowe's ratio test
                if (best_dist_sq < ratio_threshold * ratio_threshold * second_best_dist_sq)
                {
                    std::lock_guard<std::mutex> lock(mtx);
                    matches.emplace_back(i, best_match_index);
                }
            });

        return matches;
    }

    /**
     * find_raw_matches template function implementation
     * @brief Finds initial ("raw") matching keypoints between two sets of SIFT descriptors using Lowe's ratio test.
     * This is a building block for the more robust cross-checking matcher.
     */
    template<
        class ExecutionPolicy,
        class DescriptorT = SiftDescriptor,
        std::ranges::input_range RangeDescriptors,
        std::floating_point FloatingType = double,
        typename DistanceFunction = squared_euclidean_distance
        >
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
             std::same_as<std::ranges::range_value_t<RangeDescriptors>, DescriptorT> &&
             std::invocable<DistanceFunction, DescriptorT, DescriptorT> &&
             std::convertible_to<
                 std::invoke_result_t<DistanceFunction, DescriptorT, DescriptorT>,
                 FloatingType
             >)
    std::vector<std::pair<std::size_t, std::size_t>> find_raw_matches(
        ExecutionPolicy&& policy,
        const RangeDescriptors& descriptors1,
        const RangeDescriptors& descriptors2,
        const FloatingType ratio_threshold,
        DistanceFunction&& dist_func = DistanceFunction{}
    )
    {
        if (descriptors1.empty() || descriptors2.empty())
        {
            return {};
        }

        std::vector<std::pair<std::size_t, std::size_t>> matches;
        std::vector<std::size_t> indices(descriptors1.size());
        std::ranges::iota(indices, 0);

        std::mutex mtx; // Mutex to protect access to the shared 'matches' vector

        std::for_each(std::forward<ExecutionPolicy>(policy), std::ranges::begin(indices), std::ranges::end(indices),
            [&](const std::size_t i)
            {
                FloatingType best_dist_sq = std::numeric_limits<FloatingType>::max();
                FloatingType second_best_dist_sq = std::numeric_limits<FloatingType>::max();
                std::size_t best_match_index = static_cast<std::size_t>(-1);

                for (std::size_t j = 0; j < descriptors2.size(); ++j)
                {
                    const FloatingType dist_sq = static_cast<FloatingType>(
                        std::invoke(std::forward<DistanceFunction>(dist_func), descriptors1[i], descriptors2[j])
                    );

                    if (dist_sq < best_dist_sq)
                    {
                        second_best_dist_sq = best_dist_sq;
                        best_dist_sq = dist_sq;
                        best_match_index = j;
                    }
                    else if (dist_sq < second_best_dist_sq)
                    {
                        second_best_dist_sq = dist_sq;
                    }
                }

                // Apply Lowe's ratio test
                if (best_dist_sq < ratio_threshold * ratio_threshold * second_best_dist_sq)
                {
                    std::lock_guard<std::mutex> lock(mtx);
                    matches.emplace_back(i, best_match_index);
                }
            });

        return matches;
    }

    /**
     * find_raw_matches template function implementation without execution policy
     * @brief Finds initial ("raw") matching keypoints between two sets of SIFT descriptors using Lowe's ratio test.
     * This is a building block for the more robust cross-checking matcher.
     */
    template<
        class DescriptorT = SiftDescriptor,
        std::ranges::input_range RangeDescriptors,
        std::floating_point FloatingType = double,
        typename DistanceFunction = squared_euclidean_distance
        >
    requires(std::same_as<std::ranges::range_value_t<RangeDescriptors>, DescriptorT> &&
             std::invocable<DistanceFunction, DescriptorT, DescriptorT> &&
             std::convertible_to<
                 std::invoke_result_t<DistanceFunction, DescriptorT, DescriptorT>,
                 FloatingType
             >)
    std::vector<std::pair<std::size_t, std::size_t>> find_raw_matches(
        const RangeDescriptors& descriptors1,
        const RangeDescriptors& descriptors2,
        const FloatingType ratio_threshold,
        DistanceFunction&& dist_func = DistanceFunction{}
    )
    {
        return find_raw_matches(
            std::execution::seq,
            descriptors1,
            descriptors2,
            ratio_threshold,
            std::forward<DistanceFunction>(dist_func)
        );
    }

    /**
     * find_robust_matches template function implementation
     * @brief Refines feature matches using a symmetry/cross-check test for higher precision.
     */
    template<
        class ExecutionPolicy,
        class DescriptorT = SiftDescriptor,
        std::ranges::input_range RangeDescriptors,
        std::floating_point FloatingType = double
        >
    requires(std::same_as<std::ranges::range_value_t<RangeDescriptors>, DescriptorT>)
    std::vector<std::pair<std::size_t, std::size_t>> find_robust_matches(
        ExecutionPolicy&& policy,
        const RangeDescriptors& descriptors1,
        const RangeDescriptors& descriptors2,
        const FloatingType ratio_threshold
    )
    {
        // Step 1: Match from image 1 to image 2
        auto matches1to2 = find_raw_matches<
                                decltype(policy)&,
                                DescriptorT,
                                RangeDescriptors,
                                FloatingType
                                >(std::forward<ExecutionPolicy>(policy), descriptors1, descriptors2, ratio_threshold);

        // Step 2: Match from image 2 to image 1
        auto matches2to1 = find_raw_matches<
                                decltype(policy)&,
                                DescriptorT,
                                RangeDescriptors,
                                FloatingType
                                >(std::forward<ExecutionPolicy>(policy), descriptors2, descriptors1, ratio_threshold);

        std::vector<std::pair<std::size_t, std::size_t>> robust_matches;
        
        // Step 3: Cross-check. A match is good only if it's found in both directions.
        for(const auto& match1 : matches1to2)
        {
            for(const auto& match2 : matches2to1)
            {
                if(match1.first == match2.second && match1.second == match2.first)
                {
                    robust_matches.emplace_back(match1);
                    break; // Found the symmetric match, no need to check further for this one
                }
            }
        }

        std::cout << "Found " << matches1to2.size() << " raw matches (1->2), " 
                  << matches2to1.size() << " raw matches (2->1). Kept " 
                  << robust_matches.size() << " robust matches after cross-checking.\n";

        return robust_matches;
    }

    /**
     * find_robust_matches template function implementation without execution policy
     * @brief Refines feature matches using a symmetry/cross-check test for higher precision.
     */
    template<
        class DescriptorT = SiftDescriptor,
        std::ranges::input_range RangeDescriptors,
        std::floating_point FloatingType = double
        >
    requires(std::same_as<std::ranges::range_value_t<RangeDescriptors>, DescriptorT>)
    std::vector<std::pair<std::size_t, std::size_t>> find_robust_matches(
        const RangeDescriptors& descriptors1,
        const RangeDescriptors& descriptors2,
        const FloatingType ratio_threshold
    )
    {
        return find_robust_matches(std::execution::seq, descriptors1, descriptors2, ratio_threshold);
    }

    namespace homography_point_detail
    {
        template<typename P>
        inline constexpr bool has_xy_members_v =
            requires(const P& pt)
            {
                { pt.x } -> std::convertible_to<double>;
                { pt.y } -> std::convertible_to<double>;
            };

        template<typename P>
        inline constexpr bool is_2d_tuple_like_v =
            (!has_xy_members_v<P>) &&
            requires(const P& pt)
            {
                requires (std::tuple_size<std::remove_cvref_t<P>>::value == 2);
                { std::get<0>(pt) } -> std::convertible_to<double>;
                { std::get<1>(pt) } -> std::convertible_to<double>;
            };

        template<typename P>
        inline constexpr bool is_2d_point_like_v =
            has_xy_members_v<P> ||
            std::same_as<std::remove_cvref_t<P>, Point<2>> ||
            is_2d_tuple_like_v<P> ||
            std::convertible_to<const P&, Point<2>>;

        template<std::floating_point FloatingType, typename P>
        requires is_2d_point_like_v<P>
        [[nodiscard]] constexpr SubpixelPoint2D<FloatingType> extract_xy(const P& pt) noexcept
        {
            if constexpr (has_xy_members_v<P>)
            {
                return SubpixelPoint2D<FloatingType>{
                    static_cast<FloatingType>(pt.x),
                    static_cast<FloatingType>(pt.y)
                };
            }
            else if constexpr (std::same_as<std::remove_cvref_t<P>, Point<2>>)
            {
                return SubpixelPoint2D<FloatingType>{
                    static_cast<FloatingType>(pt.p[0]),
                    static_cast<FloatingType>(pt.p[1])
                };
            }
            else if constexpr (is_2d_tuple_like_v<P>)
            {
                return SubpixelPoint2D<FloatingType>{
                    static_cast<FloatingType>(std::get<0>(pt)),
                    static_cast<FloatingType>(std::get<1>(pt))
                };
            }
            else
            {
                const Point<2> ip = static_cast<Point<2>>(pt);
                return SubpixelPoint2D<FloatingType>{
                    static_cast<FloatingType>(ip.p[0]),
                    static_cast<FloatingType>(ip.p[1])
                };
            }
        }

        template<typename PairT>
        inline constexpr bool is_point_pair_v =
            requires(const PairT& pr)
            {
                pr.first;
                pr.second;
                requires is_2d_point_like_v<decltype(pr.first)>;
                requires is_2d_point_like_v<decltype(pr.second)>;
            };
    }

    /**
     * compute_homography template function implementation
     * @brief Computes the homography matrix from 4 or more point correspondences using Hartley-normalized
     *        Direct Linear Transform (DLT) solved via Ah = 0. Supports both integer Point<2> and sub-pixel points.
     * Reference: Hartley, "In Defense of the Eight-Point Algorithm", IEEE TPAMI 1997.
     */
    template<std::ranges::random_access_range PointRange, std::floating_point FloatingType = double>
    requires(std::ranges::sized_range<PointRange> &&
             homography_point_detail::is_point_pair_v<std::ranges::range_value_t<PointRange>>)
    bool compute_homography(
        const PointRange& points,
        linalg::Matrix<FloatingType>& H
    )
    {
        const std::size_t n = points.size();
        if (n < 4)
        {
            return false;
        }

        // Hartley isotropic normalization: translate centroids to (0, 0) and scale mean radius to sqrt(2)
        FloatingType cx1{}, cy1{}, cx2{}, cy2{};
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto p1 = homography_point_detail::extract_xy<FloatingType>(points[i].first);
            const auto p2 = homography_point_detail::extract_xy<FloatingType>(points[i].second);
            cx1 += p1.x;
            cy1 += p1.y;
            cx2 += p2.x;
            cy2 += p2.y;
        }
        const FloatingType inv_n = static_cast<FloatingType>(1) / static_cast<FloatingType>(n);
        cx1 *= inv_n;
        cy1 *= inv_n;
        cx2 *= inv_n;
        cy2 *= inv_n;

        FloatingType mean_d1{}, mean_d2{};
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto p1 = homography_point_detail::extract_xy<FloatingType>(points[i].first);
            const auto p2 = homography_point_detail::extract_xy<FloatingType>(points[i].second);
            mean_d1 += std::hypot(p1.x - cx1, p1.y - cy1);
            mean_d2 += std::hypot(p2.x - cx2, p2.y - cy2);
        }
        mean_d1 *= inv_n;
        mean_d2 *= inv_n;

        if (mean_d1 <= static_cast<FloatingType>(1e-12) || mean_d2 <= static_cast<FloatingType>(1e-12))
        {
            return false;
        }

        const FloatingType sqrt2 = std::numbers::sqrt2_v<FloatingType>;
        const FloatingType s1 = sqrt2 / mean_d1;
        const FloatingType s2 = sqrt2 / mean_d2;

        linalg::Matrix<FloatingType> A(2 * n, 9);
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto p1 = homography_point_detail::extract_xy<FloatingType>(points[i].first);
            const auto p2 = homography_point_detail::extract_xy<FloatingType>(points[i].second);
            const FloatingType x1 = (p1.x - cx1) * s1;
            const FloatingType y1 = (p1.y - cy1) * s1;
            const FloatingType x2 = (p2.x - cx2) * s2;
            const FloatingType y2 = (p2.y - cy2) * s2;

            const std::size_t row1 = 2 * i;
            const std::size_t row2 = 2 * i + 1;

            A.at(row1, 0) = -x1;
            A.at(row1, 1) = -y1;
            A.at(row1, 2) = static_cast<FloatingType>(-1);
            A.at(row1, 3) = FloatingType{};
            A.at(row1, 4) = FloatingType{};
            A.at(row1, 5) = FloatingType{};
            A.at(row1, 6) = x2 * x1;
            A.at(row1, 7) = x2 * y1;
            A.at(row1, 8) = x2;

            A.at(row2, 0) = FloatingType{};
            A.at(row2, 1) = FloatingType{};
            A.at(row2, 2) = FloatingType{};
            A.at(row2, 3) = -x1;
            A.at(row2, 4) = -y1;
            A.at(row2, 5) = static_cast<FloatingType>(-1);
            A.at(row2, 6) = y2 * x1;
            A.at(row2, 7) = y2 * y1;
            A.at(row2, 8) = y2;
        }

        const std::vector<FloatingType> h = linalg::svd_solve_ah_zero(A);
        if (h.empty() || h.size() != 9)
        {
            return false;
        }

        linalg::Matrix<FloatingType> H_norm(3, 3);
        for (std::size_t i = 0; i < 3; ++i)
        {
            for (std::size_t j = 0; j < 3; ++j)
            {
                H_norm.at(i, j) = h[i * 3 + j];
            }
        }

        // Denormalize: H = T2^{-1} * H_norm * T1
        linalg::Matrix<FloatingType> T1(3, 3);
        T1.at(0, 0) = s1;
        T1.at(1, 1) = s1;
        T1.at(0, 2) = -s1 * cx1;
        T1.at(1, 2) = -s1 * cy1;
        T1.at(2, 2) = static_cast<FloatingType>(1);

        const FloatingType inv_s2 = static_cast<FloatingType>(1) / s2;
        linalg::Matrix<FloatingType> T2_inv(3, 3);
        T2_inv.at(0, 0) = inv_s2;
        T2_inv.at(1, 1) = inv_s2;
        T2_inv.at(0, 2) = cx2;
        T2_inv.at(1, 2) = cy2;
        T2_inv.at(2, 2) = static_cast<FloatingType>(1);

        H = linalg::multiply(T2_inv, linalg::multiply(H_norm, T1));
        const FloatingType scale = H.at(2, 2);
        if (std::abs(scale) < std::numeric_limits<FloatingType>::epsilon())
        {
            return false;
        }
        for (std::size_t i = 0; i < 3; ++i)
        {
            for (std::size_t j = 0; j < 3; ++j)
            {
                H.at(i, j) /= scale;
            }
        }

        return true;
    }

    namespace internal
    {
        // Scorer for the RANSAC algorithm
        template<std::floating_point FloatingType>
        struct RansacScorer
        {
            FloatingType operator()(const FloatingType dist_sq, const FloatingType threshold_sq) const
            {
                // Cost is 0 for an inlier, 1 for an outlier. We minimize cost.
                return dist_sq < threshold_sq ? 0.0 : 1.0;
            }
        };

        // Scorer for the MSAC algorithm
        template<std::floating_point FloatingType>
        struct MsacScorer
        {
            FloatingType operator()(const FloatingType dist_sq, const FloatingType threshold_sq) const
            {
                // Cost is the actual squared error for inliers, and a fixed penalty for outliers.
                return std::min(dist_sq, threshold_sq);
            }
        };

        template<std::floating_point FloatingType, typename P1, typename P2>
        requires (homography_point_detail::is_2d_point_like_v<P1> &&
                  homography_point_detail::is_2d_point_like_v<P2>)
        [[nodiscard]] constexpr bool try_compute_reprojection_error_sq(
            const linalg::Matrix<FloatingType>& H,
            const P1& p1,
            const P2& p2,
            FloatingType& out_dist_sq
        ) noexcept
        {
            const auto c1 = homography_point_detail::extract_xy<FloatingType>(p1);
            const auto c2 = homography_point_detail::extract_xy<FloatingType>(p2);

            const FloatingType w = H.at(2, 0) * c1.x + H.at(2, 1) * c1.y + H.at(2, 2);
            if (TinyDIP::abs(w) < std::numeric_limits<FloatingType>::epsilon())
            {
                return false;
            }
            const FloatingType x_proj = (H.at(0, 0) * c1.x + H.at(0, 1) * c1.y + H.at(0, 2)) / w;
            const FloatingType y_proj = (H.at(1, 0) * c1.x + H.at(1, 1) * c1.y + H.at(1, 2)) / w;
            const FloatingType dx = x_proj - c2.x;
            const FloatingType dy = y_proj - c2.y;
            out_dist_sq = dx * dx + dy * dy;
            return true;
        }
        
        /**
		 * find_homography_robust_impl template function implementation
         * @brief Generic implementation for robust homography estimation (RANSAC, MSAC, etc.).
         * This function is templatized on the scoring method.
         */
        template<
            std::floating_point FloatingType,
            typename Scorer,
            std::ranges::random_access_range RangeType1,
            class URBG,
            std::ranges::random_access_range RangeTypeForMatches = std::vector<std::pair<std::size_t, std::size_t>>,
            std::ranges::random_access_range RangeType2 = RangeType1
        >
        requires(std::invocable<const Scorer&, FloatingType, FloatingType> and
                 std::convertible_to<std::invoke_result_t<const Scorer&, FloatingType, FloatingType>, FloatingType> and
                 std::uniform_random_bit_generator<std::remove_reference_t<URBG>> and
                 std::ranges::sized_range<RangeTypeForMatches> and
                 homography_point_detail::is_2d_point_like_v<std::ranges::range_value_t<RangeType1>> and
                 homography_point_detail::is_2d_point_like_v<std::ranges::range_value_t<RangeType2>> and
                 requires(const std::ranges::range_value_t<RangeTypeForMatches>& m) {
                     { m.first } -> std::convertible_to<std::size_t>;
                     { m.second } -> std::convertible_to<std::size_t>;
                 })
        auto find_homography_robust_impl(
            const RangeType1& keypoints1,
            const RangeType2& keypoints2,
            const RangeTypeForMatches& matches,
            URBG& rng,
            const int iterations,
            const FloatingType inlier_threshold,
            const Scorer& scorer)
        {
            linalg::Matrix<FloatingType> best_H(3, 3);
            FloatingType min_cost = std::numeric_limits<FloatingType>::max();

            if (matches.size() < 4)
            {
                return linalg::Matrix<FloatingType>();
            }

            std::uniform_int_distribution<std::size_t> dist(0, matches.size() - 1);
            const FloatingType threshold_sq = inlier_threshold * inlier_threshold;

            for (int i = 0; i < iterations; ++i)
            {
                std::vector<std::pair<SubpixelPoint2D<FloatingType>, SubpixelPoint2D<FloatingType>>> sample_points;
                sample_points.reserve(4);
                
                std::vector<std::size_t> indices;
                indices.reserve(4);
                while (indices.size() < 4)
                {
                    std::size_t rand_idx = dist(rng);
                    if (std::find(std::ranges::begin(indices), std::ranges::end(indices), rand_idx) == std::ranges::end(indices))
                    {
                        indices.emplace_back(rand_idx);
                    }
                }

                for (const auto& idx : indices)
                {
                    sample_points.emplace_back(
                        homography_point_detail::extract_xy<FloatingType>(keypoints1[matches[idx].first]),
                        homography_point_detail::extract_xy<FloatingType>(keypoints2[matches[idx].second])
                    );
                }
                
                linalg::Matrix<FloatingType> H_candidate(3, 3);
                if (!compute_homography<decltype(sample_points), FloatingType>(sample_points, H_candidate))
                {
                    continue;
                }

                FloatingType current_cost = 0;
                for (const auto& match : matches)
                {
                    const auto& p1 = keypoints1[match.first];
                    const auto& p2 = keypoints2[match.second];
                    FloatingType dist_sq = threshold_sq;
                    (void)try_compute_reprojection_error_sq(H_candidate, p1, p2, dist_sq);
                    current_cost += std::invoke(scorer, dist_sq, threshold_sq);
                }

                if (current_cost < min_cost)
                {
                    min_cost = current_cost;
                    best_H = H_candidate;
                }
            }
            
            std::cout << "Robust estimator found best model with cost: " << min_cost << "\n";
            return best_H;
        }

    } // namespace internal

    /**
     * find_homography_robust template function implementation
     * @brief Finds the best initial homography using a selectable robust estimation method.
     */
    template<std::floating_point FloatingType = double, class URBG, std::ranges::input_range RangeType>
    requires(std::uniform_random_bit_generator<std::remove_reference_t<URBG>> and
             std::same_as<std::ranges::range_value_t<RangeType>, Point<2>>)
    auto find_homography_robust(
        const RangeType& keypoints1,
        const RangeType& keypoints2,
        const std::vector<std::pair<std::size_t, std::size_t>>& matches,
        URBG& rng,
        const RobustEstimatorMethod method = RobustEstimatorMethod::MSAC,
        const int iterations = 2000,
        const FloatingType inlier_threshold = 2.0)
    {
        switch(method)
        {
            case RobustEstimatorMethod::RANSAC:
                std::cout << "Using RANSAC estimator.\n";
                return internal::find_homography_robust_impl<FloatingType>(
                    keypoints1, keypoints2, matches, rng, iterations, inlier_threshold, internal::RansacScorer<FloatingType>{});
            case RobustEstimatorMethod::MSAC:
            default:
                std::cout << "Using MSAC estimator.\n";
                return internal::find_homography_robust_impl<FloatingType>(
                    keypoints1, keypoints2, matches, rng, iterations, inlier_threshold, internal::MsacScorer<FloatingType>{});
        }
    }


    /**
     * refine_homography template function implementation
     * @brief Refines a homography by re-computing it using all inlier matches.
     */
    template<
        std::floating_point FloatingType = double,
        std::ranges::input_range RangeType1 = std::vector<Point<2>>,
        std::ranges::input_range RangeType2 = std::vector<Point<2>>,
        std::ranges::input_range RangeTypeForMatches = std::vector<std::pair<std::size_t, std::size_t>>
    >
    requires(std::same_as<std::ranges::range_value_t<RangeType1>, Point<2>> &&
             std::same_as<std::ranges::range_value_t<RangeType2>, Point<2>>)
    [[nodiscard]] linalg::Matrix<FloatingType> refine_homography(
        const RangeType1& keypoints1,
        const RangeType2& keypoints2,
        const RangeTypeForMatches& matches,
        const linalg::Matrix<FloatingType>& initial_H,
        const FloatingType inlier_threshold)
    {
        if (initial_H.empty())
        {
            return initial_H;
        }

        std::vector<std::pair<Point<2>, Point<2>>> all_inliers;
        const FloatingType inlier_threshold_sq = inlier_threshold * inlier_threshold;

        for (const auto& match : matches)
        {
            const auto& p1 = keypoints1[match.first];
            const auto& p2 = keypoints2[match.second];
            
            const FloatingType p1x = static_cast<FloatingType>(p1.p[0]);
            const FloatingType p1y = static_cast<FloatingType>(p1.p[1]);
            const FloatingType p2x = static_cast<FloatingType>(p2.p[0]);
            const FloatingType p2y = static_cast<FloatingType>(p2.p[1]);
            
            FloatingType w = initial_H.at(2, 0) * p1x + initial_H.at(2, 1) * p1y + initial_H.at(2, 2);
            if (std::abs(w) < std::numeric_limits<FloatingType>::epsilon()) continue;

            FloatingType x_proj = (initial_H.at(0, 0) * p1x + initial_H.at(0, 1) * p1y + initial_H.at(0, 2)) / w;
            FloatingType y_proj = (initial_H.at(1, 0) * p1x + initial_H.at(1, 1) * p1y + initial_H.at(1, 2)) / w;
            FloatingType dx = x_proj - p2x;
            FloatingType dy = y_proj - p2y;

            if (dx * dx + dy * dy < inlier_threshold_sq)
            {
                all_inliers.emplace_back(p1, p2);
            }
        }
        
        if (all_inliers.size() < 4)
        {
            std::cout << "Not enough inliers (" << all_inliers.size() << ") to refine homography. Returning initial guess.\n";
            return initial_H;
        }

        linalg::Matrix<FloatingType> refined_H(3, 3);
        if (compute_homography<decltype(all_inliers), FloatingType>(all_inliers, refined_H))
        {
            std::cout << "Refined homography with " << all_inliers.size() << " inliers.\n";
            return refined_H;
        }
        
        std::cerr << "Warning: Homography refinement failed. Returning initial RANSAC result.\n";
        return initial_H;
    }

    /**
     * scale_homography template function implementation
     * @brief Adjusts a homography matrix to account for image scaling.
     */
    template<std::floating_point FloatingType = double>
    linalg::Matrix<FloatingType> scale_homography(
        const linalg::Matrix<FloatingType>& H,
        const std::size_t w1_full, const std::size_t h1_full, const std::size_t w1_small, const std::size_t h1_small,
        const std::size_t w2_full, const std::size_t h2_full, const std::size_t w2_small, const std::size_t h2_small)
    {
        const FloatingType scale_x1 = static_cast<FloatingType>(w1_full) / w1_small;
        const FloatingType scale_y1 = static_cast<FloatingType>(h1_full) / h1_small;
        const FloatingType scale_x2 = static_cast<FloatingType>(w2_small) / w2_full;
        const FloatingType scale_y2 = static_cast<FloatingType>(h2_small) / h2_full;
        
        linalg::Matrix<FloatingType> S1(3, 3);
        S1.at(0,0) = scale_x1;
        S1.at(1,1) = scale_y1;
        S1.at(2,2) = 1;

        linalg::Matrix<FloatingType> S2_inv(3, 3);
        S2_inv.at(0,0) = scale_x2;
        S2_inv.at(1,1) = scale_y2;
        S2_inv.at(2,2) = 1;

        auto temp = linalg::multiply(S2_inv, H);
        return linalg::multiply(temp, S1);
    }

    /**
     * warp_perspective template function implementation
     * @brief Applies a perspective transformation to an image using reverse mapping.
     */
    template<
        typename ElementT,
        class FloatingType = double,
        typename InterpolationFunc = default_bicubic_interpolator<ElementT, FloatingType>
    >
    requires ((std::invocable<InterpolationFunc, const Image<ElementT>&, FloatingType, FloatingType>) &&
             (std::convertible_to<
                 std::invoke_result_t<InterpolationFunc, const Image<ElementT>&, FloatingType, FloatingType>,
                 ElementT
             >))
    struct warp_perspective
    {
        auto operator()(
            const Image<ElementT>& src,
            const linalg::Matrix<FloatingType>& H,
            const std::size_t out_width,
            const std::size_t out_height,
            InterpolationFunc&& interpolator = {}
        ) const
        {
            Image<ElementT> warped_image(out_width, out_height);
            
            if (H.empty())
            {
                std::cerr << "Warning: Homography matrix is empty. Warping will fail.\n";
                return warped_image;
            }

            // Cache matrix elements for performance
            const FloatingType h11 = H.at(0,0), h12 = H.at(0,1), h13 = H.at(0,2);
            const FloatingType h21 = H.at(1,0), h22 = H.at(1,1), h23 = H.at(1,2);
            const FloatingType h31 = H.at(2,0), h32 = H.at(2,1), h33 = H.at(2,2);

            #pragma omp parallel for
            for(std::size_t y = 0; y < out_height; ++y)
            {
                for(std::size_t x = 0; x < out_width; ++x)
                {
                    // Apply homography to find corresponding point in source image
                    const FloatingType w = h31 * x + h32 * y + h33;
                    
                    // Avoid division by zero
                    if (std::abs(w) < std::numeric_limits<FloatingType>::epsilon()) continue;

                    const FloatingType src_x = (h11 * x + h12 * y + h13) / w;
                    const FloatingType src_y = (h21 * x + h22 * y + h23) / w;
                    
                    // Use bilinear interpolation to get the pixel value
                    warped_image.at(x, y) = std::invoke(
                        std::forward<InterpolationFunc>(interpolator),
                        src,
                        src_x,
                        src_y
                    );
                }
            }
            return warped_image;
        }

        template<class ExecutionPolicy>
        requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
        auto operator()(
            ExecutionPolicy&& policy,
            const Image<ElementT>& src,
            const linalg::Matrix<FloatingType>& H,
            const std::size_t out_width,
            const std::size_t out_height,
            InterpolationFunc&& interpolator = {}
        ) const
        {
            Image<ElementT> warped_image(out_width, out_height);
    
            if (H.empty())
            {
                std::cerr << "Warning: Homography matrix is empty. Warping will fail.\n";
                return warped_image;
            }
    
            auto H_inv = linalg::invert(H);
            if (H_inv.empty())
            {
                std::cerr << "Warning: Homography matrix is not invertible. Warping will fail.\n";
                return warped_image;
            }
    
            const FloatingType h11 = H_inv.at(0, 0), h12 = H_inv.at(0, 1), h13 = H_inv.at(0, 2);
            const FloatingType h21 = H_inv.at(1, 0), h22 = H_inv.at(1, 1), h23 = H_inv.at(1, 2);
            const FloatingType h31 = H_inv.at(2, 0), h32 = H_inv.at(2, 1), h33 = H_inv.at(2, 2);
    
            std::vector<std::size_t> indices(out_width * out_height);
            std::ranges::iota(indices, std::size_t{ 0 });
    
            std::for_each(std::forward<ExecutionPolicy>(policy), std::ranges::begin(indices), std::ranges::end(indices),
                [&](const std::size_t idx)
                {
                    const std::size_t y = idx / out_width;
                    const std::size_t x = idx % out_width;
    
                    const FloatingType w = h31 * x + h32 * y + h33;
    
                    if (std::abs(w) > std::numeric_limits<FloatingType>::epsilon())
                    {
                        const FloatingType src_x = (h11 * x + h12 * y + h13) / w;
                        const FloatingType src_y = (h21 * x + h22 * y + h23) / w;
    
                        warped_image.at(x, y) = std::invoke(
                            std::forward<InterpolationFunc>(interpolator),
                            src,
                            src_x,
                            src_y
                        );
                    }
                });
    
            return warped_image;
        }
    };

    /**
     * find_stitch_homography template function implementation with execution policy
     * @brief Phase 1 of stitching: Detects features and computes the homography.
     * This is always done on full-resolution images for maximum accuracy.
     */
    template<
        class ExecutionPolicy,
        std::floating_point FloatingType = double,
        class DescriptorT = SiftDescriptor,
        class URBG
        >
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>) and
            (std::uniform_random_bit_generator<std::remove_reference_t<URBG>>)
    linalg::Matrix<FloatingType> find_stitch_homography(
        ExecutionPolicy&& policy,
        const Image<RGB>& img1,
        const Image<RGB>& img2,
        URBG& rng,
        const RobustEstimatorMethod method = RobustEstimatorMethod::MSAC,
        const SiftParams<FloatingType>& sift_params = {},
        const FloatingType ratio_threshold = 0.7,
        const int ransac_iterations = 2000,
        const FloatingType ransac_inlier_threshold = 2.0)
    {
        std::cout << "Detecting SIFT features...\n";
        auto v_plane1 = TinyDIP::getVplane(TinyDIP::rgb2hsv(img1));
        auto v_plane2 = TinyDIP::getVplane(TinyDIP::rgb2hsv(img2));

        std::cout << "SIFT parameters:\n" << sift_params << "\n";

        /*  calling this function with std::async is a bad idea due to thread oversubscription.
        // Launch both keypoint detections in parallel
        auto future_kp1 = std::async(std::launch::async, SIFT_impl::get_potential_keypoint,
            v_plane1,
            sift_params.octaves_count,
            sift_params.number_of_scale_levels,
            sift_params.initial_sigma,
            sift_params.k,
            sift_params.contrast_check_threshold,
            sift_params.edge_response_threshold
        );

        auto future_kp2 = std::async(std::launch::async, SIFT_impl::get_potential_keypoint,
            v_plane2,
            sift_params.octaves_count,
            sift_params.number_of_scale_levels,
            sift_params.initial_sigma,
            sift_params.k,
            sift_params.contrast_check_threshold,
            sift_params.edge_response_threshold
        );

        // Wait for both results
        auto keypoints1 = future_kp1.get();
        auto keypoints2 = future_kp2.get();
        */

        auto keypoints1 = SIFT_impl::get_potential_keypoint(
            std::forward<ExecutionPolicy>(policy),
            v_plane1,
            sift_params.octaves_count,
            sift_params.number_of_scale_levels,
            sift_params.initial_sigma,
            sift_params.k,
            sift_params.contrast_check_threshold,
            sift_params.edge_response_threshold
        );

        auto keypoints2 = SIFT_impl::get_potential_keypoint(
            std::forward<ExecutionPolicy>(policy),
            v_plane2,
            sift_params.octaves_count,
            sift_params.number_of_scale_levels,
            sift_params.initial_sigma,
            sift_params.k,
            sift_params.contrast_check_threshold,
            sift_params.edge_response_threshold
        );

        std::cout << "Found " << keypoints1.size() << " keypoints in image 1 and " << keypoints2.size() << " in image 2.\n";

        if (keypoints1.empty() || keypoints2.empty())
        {
            std::cerr << "Error: Not enough keypoints detected in one or both images to proceed.\n";
            return linalg::Matrix<FloatingType>();
        }

        std::cout << "Generating descriptors...\n";

        std::vector<SiftDescriptor> descriptors1;
        descriptors1.reserve(keypoints1.size());
        for (const auto& kp : keypoints1) descriptors1.emplace_back(SIFT_impl::get_keypoint_descriptor<double, FloatingType>(v_plane1, kp));

        std::vector<SiftDescriptor> descriptors2;
        descriptors2.reserve(keypoints2.size());
        for (const auto& kp : keypoints2) descriptors2.emplace_back(SIFT_impl::get_keypoint_descriptor<double, FloatingType>(v_plane2, kp));

        std::cout << "Matching features...\n";
        auto matches = find_robust_matches<
            decltype(policy)&,
            DescriptorT,
            decltype(descriptors1),
            FloatingType
            >(std::forward<ExecutionPolicy>(policy), descriptors1, descriptors2, ratio_threshold);

        if (matches.size() < 4)
        {
            std::cerr << "Error: Not enough robust matches found to compute homography.\n";
            return linalg::Matrix<FloatingType>();
        }

        auto initial_H = find_homography_robust<FloatingType>(keypoints1, keypoints2, matches, rng, method, ransac_iterations, ransac_inlier_threshold);

        return refine_homography<FloatingType>(keypoints1, keypoints2, matches, initial_H, ransac_inlier_threshold);
    }

    /**
     * find_stitch_homography template function implementation without execution policy
     * @brief Phase 1 of stitching: Detects features and computes the homography.
     * This is always done on full-resolution images for maximum accuracy.
     */
    template<
        std::floating_point FloatingType = double,
        class DescriptorT = SiftDescriptor
        >
    linalg::Matrix<FloatingType> find_stitch_homography(
        const Image<RGB>& img1,
        const Image<RGB>& img2,
        const SiftParams<FloatingType>& sift_params = {},
        const FloatingType ratio_threshold = 0.7,
        const int ransac_iterations = 2000,
        const FloatingType ransac_inlier_threshold = 2.0)
    {
        std::mt19937 rng(std::chrono::steady_clock::now().time_since_epoch().count());
        return find_stitch_homography<
            decltype(std::execution::par)&,
            FloatingType,
            DescriptorT
            >(std::execution::par, img1, img2, rng, RobustEstimatorMethod::MSAC, sift_params, ratio_threshold, ransac_iterations, ransac_inlier_threshold);
    }

    /**
     * create_stitched_image template function implementation
     * @brief Phase 2 of stitching: Warps and blends images using a pre-computed homography.
     */
    template<
        std::floating_point FloatingType = double,
        typename InterpolationFunc = default_bicubic_interpolator<RGB, FloatingType>,
        typename WarpPerspectiveFunc = warp_perspective<RGB, FloatingType, InterpolationFunc>
    >
    Image<RGB> create_stitched_image(
        const Image<RGB>& img1,
        const Image<RGB>& img2,
        const linalg::Matrix<FloatingType>& H_in,
        WarpPerspectiveFunc&& warp_perspective_func = {},
        InterpolationFunc&& interpolation_func = {}
    )
    {
        if (H_in.empty()) {
            std::cerr << "Cannot create stitched image with an empty homography.\n";
            return Image<RGB>();
        }

        // 1. Determine output canvas size by transforming the corners of img2
        auto H = linalg::invert(H_in);
        if (H.empty()) {
            std::cerr << "Could not invert homography. Cannot stitch images.\n";
            return Image<RGB>();
        }

        const FloatingType w2 = static_cast<FloatingType>(img2.getWidth()), h2 = static_cast<FloatingType>(img2.getHeight());
        std::vector<Point<2>> corners = { {0,0}, {static_cast<std::size_t>(w2 - 1), 0}, {0, static_cast<std::size_t>(h2 - 1)}, {static_cast<std::size_t>(w2 - 1), static_cast<std::size_t>(h2 - 1)} };
        FloatingType min_x = 0, max_x = static_cast<FloatingType>(img1.getWidth()), min_y = 0, max_y = static_cast<FloatingType>(img1.getHeight());

        for(const auto& p : corners)
        {
            const FloatingType px = static_cast<FloatingType>(p.p[0]);
            const FloatingType py = static_cast<FloatingType>(p.p[1]);
            FloatingType w = H.at(2,0) * px + H.at(2,1) * py + H.at(2,2);
            FloatingType x = (H.at(0,0) * px + H.at(0,1) * py + H.at(0,2)) / w;
            FloatingType y = (H.at(1,0) * px + H.at(1,1) * py + H.at(1,2)) / w;
            if(x < min_x) min_x = x;
            if(x > max_x) max_x = x;
            if(y < min_y) min_y = y;
            if(y > max_y) max_y = y;
        }

        const FloatingType trans_x = -min_x;
        const FloatingType trans_y = -min_y;
        const std::size_t out_width = static_cast<std::size_t>(std::ceil(max_x - min_x));
        const std::size_t out_height = static_cast<std::size_t>(std::ceil(max_y - min_y));

        linalg::Matrix<FloatingType> H_trans(3,3);
        H_trans.at(0,0) = 1; H_trans.at(0,1) = 0; H_trans.at(0,2) = trans_x;
        H_trans.at(1,0) = 0; H_trans.at(1,1) = 1; H_trans.at(1,2) = trans_y;
        H_trans.at(2,0) = 0; H_trans.at(2,1) = 0; H_trans.at(2,2) = 1;

        // Combine translation with the original homography
        auto H_final = linalg::multiply(H_trans, H_in);

        // 2. Warp img2 to align with img1's coordinate frame
        std::cout << "Warping image 2...\n";
        auto warped_img2 = std::invoke(
            std::forward<WarpPerspectiveFunc>(warp_perspective_func),
            img2,
            H_final,
            out_width,
            out_height,
            std::forward<InterpolationFunc>(interpolation_func)
        );
        
        std::cout << "Blending images with linear feathering...\n";
        Image<RGB> stitched_image(out_width, out_height);
        
        const auto img1_start_x = static_cast<std::size_t>(trans_x);
        const auto img1_end_x = static_cast<std::size_t>(trans_x + img1.getWidth());
        
        #pragma omp parallel for
        for(std::size_t y = 0; y < out_height; ++y)
        {
            for(std::size_t x = 0; x < out_width; ++x)
            {
                const auto& pixel_warped = warped_img2.at(x, y);
                bool warped_has_content = (pixel_warped.channels[0] > 5 || pixel_warped.channels[1] > 5 || pixel_warped.channels[2] > 5);

                Point<2> p1_coords = { static_cast<std::size_t>(x - trans_x), static_cast<std::size_t>(y-trans_y)};
                bool p1_has_content = (x >= img1_start_x && x < img1_end_x && y >= static_cast<std::size_t>(trans_y) && y < static_cast<std::size_t>(trans_y + img1.getHeight()));

                if (p1_has_content && warped_has_content)
                {
                    const auto& pixel1 = img1.at(p1_coords.p[0], p1_coords.p[1]);
                    FloatingType alpha = static_cast<FloatingType>(p1_coords.p[0]) / img1.getWidth();

                    RGB blended_pixel;
                    blended_pixel.channels[0] = static_cast<std::uint8_t>(pixel1.channels[0] * (1.0 - alpha) + pixel_warped.channels[0] * alpha);
                    blended_pixel.channels[1] = static_cast<std::uint8_t>(pixel1.channels[1] * (1.0 - alpha) + pixel_warped.channels[1] * alpha);
                    blended_pixel.channels[2] = static_cast<std::uint8_t>(pixel1.channels[2] * (1.0 - alpha) + pixel_warped.channels[2] * alpha);
                    stitched_image.at(x, y) = blended_pixel;
                }
                else if (p1_has_content)
                {
                    stitched_image.at(x, y) = img1.at(p1_coords.p[0], p1_coords.p[1]);
                }
                else if (warped_has_content)
                {
                    stitched_image.at(x, y) = pixel_warped;
                }
            }
        }
        
        return stitched_image;
    }

    /**
	 * create_stitched_image template function implementation with execution policy
     * @brief Phase 2 of stitching: Warps and blends images using a pre-computed homography.
     */
    template<
        class ExecutionPolicy,
        std::floating_point FloatingType = double,
        typename CleanExecutionPolicy = std::remove_cvref_t<ExecutionPolicy>,
        typename InterpolationFunc = default_bicubic_interpolator<RGB, FloatingType>,
        typename WarpPerspectiveFunc = warp_perspective<RGB, FloatingType, InterpolationFunc>
    >
    requires(std::is_execution_policy_v<CleanExecutionPolicy> and
             std::invocable<WarpPerspectiveFunc, const Image<RGB>&, const linalg::Matrix<FloatingType>&, std::size_t, std::size_t, InterpolationFunc> and
             std::invocable<InterpolationFunc, const Image<RGB>&, FloatingType, FloatingType>)
    auto create_stitched_image(
        ExecutionPolicy&& policy,
        const Image<RGB>& img1,
        const Image<RGB>& img2,
        const linalg::Matrix<FloatingType>& H_in,
        WarpPerspectiveFunc&& warp_perspective_func = {},
        InterpolationFunc&& interpolation_func = {}
    )
    {
        if (H_in.empty()) {
            std::cerr << "Cannot create stitched image with an empty homography.\n";
            return Image<RGB>();
        }
        
        auto H = linalg::invert(H_in);
        if (H.empty()) {
             std::cerr << "Could not invert homography. Cannot stitch images.\n";
            return Image<RGB>();
        }

        const FloatingType w2 = static_cast<FloatingType>(img2.getWidth()), h2 = static_cast<FloatingType>(img2.getHeight());
        std::vector<Point<2>> corners = { {0,0}, {static_cast<std::size_t>(w2 - 1), 0}, {0, static_cast<std::size_t>(h2 - 1)}, {static_cast<std::size_t>(w2 - 1), static_cast<std::size_t>(h2 - 1)} };
        FloatingType min_x = 0, max_x = static_cast<FloatingType>(img1.getWidth()), min_y = 0, max_y = static_cast<FloatingType>(img1.getHeight());

        for(const auto& p : corners)
        {
            const FloatingType px = static_cast<FloatingType>(p.p[0]);
            const FloatingType py = static_cast<FloatingType>(p.p[1]);
            FloatingType w = H.at(2,0) * px + H.at(2,1) * py + H.at(2,2);
            FloatingType x = (H.at(0,0) * px + H.at(0,1) * py + H.at(0,2)) / w;
            FloatingType y = (H.at(1,0) * px + H.at(1,1) * py + H.at(1,2)) / w;
            if(x < min_x) min_x = x;
            if(x > max_x) max_x = x;
            if(y < min_y) min_y = y;
            if(y > max_y) max_y = y;
        }

        const FloatingType trans_x = -min_x;
        const FloatingType trans_y = -min_y;
        const std::size_t out_width = static_cast<std::size_t>(std::ceil(max_x - min_x));
        const std::size_t out_height = static_cast<std::size_t>(std::ceil(max_y - min_y));

        linalg::Matrix<FloatingType> H_trans(3,3);
        H_trans.at(0,0) = 1; H_trans.at(0,1) = 0; H_trans.at(0,2) = trans_x;
        H_trans.at(1,0) = 0; H_trans.at(1,1) = 1; H_trans.at(1,2) = trans_y;
        H_trans.at(2,0) = 0; H_trans.at(2,1) = 0; H_trans.at(2,2) = 1;

        auto H_final = linalg::multiply(H_trans, H);

        std::cout << "Warping image 2...\n";
        auto warped_img2 = std::invoke(
            std::forward<WarpPerspectiveFunc>(warp_perspective_func),
            std::forward<ExecutionPolicy>(policy),
            img2,
            H_final,
            out_width,
            out_height,
            std::forward<InterpolationFunc>(interpolation_func)
        );
        
        std::cout << "Blending images with linear feathering...\n";
        Image<RGB> stitched_image(out_width, out_height);
        
        const auto img1_start_x = static_cast<std::size_t>(trans_x);
        const auto img1_end_x = static_cast<std::size_t>(trans_x + img1.getWidth());
        
        std::vector<std::size_t> indices(out_width * out_height);
        std::ranges::iota(indices, std::size_t{0});

        std::for_each(std::forward<ExecutionPolicy>(policy), std::ranges::begin(indices), std::ranges::end(indices),
            [&](const std::size_t idx)
            {
                const std::size_t y = idx / out_width;
                const std::size_t x = idx % out_width;

                const auto& pixel_warped = warped_img2.at(x, y);
                bool warped_has_content = (pixel_warped.channels[0] > 5 || pixel_warped.channels[1] > 5 || pixel_warped.channels[2] > 5);

                Point<2> p1_coords = { static_cast<std::size_t>(x - trans_x), static_cast<std::size_t>(y-trans_y)};
                bool p1_has_content = (x >= img1_start_x && x < img1_end_x && y >= static_cast<std::size_t>(trans_y) && y < static_cast<std::size_t>(trans_y + img1.getHeight()));

                if (p1_has_content && warped_has_content)
                {
                    const auto& pixel1 = img1.at(p1_coords.p[0], p1_coords.p[1]);
                    FloatingType alpha = static_cast<FloatingType>(p1_coords.p[0]) / img1.getWidth();

                    RGB blended_pixel;
                    blended_pixel.channels[0] = static_cast<std::uint8_t>(pixel1.channels[0] * (1.0 - alpha) + pixel_warped.channels[0] * alpha);
                    blended_pixel.channels[1] = static_cast<std::uint8_t>(pixel1.channels[1] * (1.0 - alpha) + pixel_warped.channels[1] * alpha);
                    blended_pixel.channels[2] = static_cast<std::uint8_t>(pixel1.channels[2] * (1.0 - alpha) + pixel_warped.channels[2] * alpha);
                    stitched_image.at(x, y) = blended_pixel;
                }
                else if (p1_has_content)
                {
                    stitched_image.at(x, y) = img1.at(p1_coords.p[0], p1_coords.p[1]);
                }
                else if (warped_has_content)
                {
                    stitched_image.at(x, y) = pixel_warped;
                }
            });
        
        return stitched_image;
    }

    /**
    * draw_matches template function implementation
    * @brief Draws lines between matching keypoints on a side-by-side image canvas.
    */
    template<
        std::floating_point FloatingType = double,
        std::ranges::input_range KeypointsRange1,
        std::ranges::input_range KeypointsRange2,
        typename ResamplingFunc = default_lanczos_resample<RGB>
    >
    requires ((std::same_as<std::ranges::range_value_t<KeypointsRange1>, Point<2>>) &&
              (std::same_as<std::ranges::range_value_t<KeypointsRange2>, Point<2>>) &&
              (std::invocable<ResamplingFunc, const Image<RGB>&, std::size_t, std::size_t>))
    auto draw_matches(
        const Image<RGB>& img1, 
        const Image<RGB>& img2,
        const KeypointsRange1& keypoints1,
        const KeypointsRange2& keypoints2,
        const std::vector<std::pair<std::size_t, std::size_t>>& matches,
        ResamplingFunc&& resample_func = {}
    )
    {
        // For simplicity, make both images the same height
        const std::size_t max_height = std::max(img1.getHeight(), img2.getHeight());
        auto resized_img1 = std::invoke(resample_func, img1, img1.getWidth(), max_height);
        auto resized_img2 = std::invoke(resample_func, img2, img2.getWidth(), max_height);

        Image<RGB> canvas = concat_horizontal(resized_img1, resized_img2);

        for(const auto& match : matches)
        {
            const auto& p1 = keypoints1[match.first];
            Point<2> p2_offset = {keypoints2[match.second].p[0] + resized_img1.getWidth(), keypoints2[match.second].p[1]};

            RGB color = {static_cast<uint8_t>(rand().at(0, 0) * 128 + 127), static_cast<uint8_t>(rand().at(0, 0) * 128 + 127), static_cast<uint8_t>(rand().at(0, 0) * 128 + 127)};
            
            canvas = draw_line(canvas, p1, p2_offset, color);
            canvas = draw_point(canvas, p1, color, 5);
            canvas = draw_point(canvas, p2_offset, color, 5);
        }

        return canvas;
    }

    /**
     * imstitch function implementation
     * @brief Stitches two images together.
     */
    template<std::floating_point FloatingType = double>
    Image<RGB> imstitch(
        const Image<RGB>& img1,
        const Image<RGB>& img2,
        const SiftParams<FloatingType>& sift_params = {},
        const FloatingType ratio_threshold = 0.7,
        const int ransac_iterations = 2000,
        const FloatingType ransac_inlier_threshold = 2.0)
    {
        auto H = find_stitch_homography<FloatingType>(img1, img2, sift_params, ratio_threshold, ransac_iterations, ransac_inlier_threshold);
        return create_stitched_image<FloatingType>(img1, img2, H);
    }

    /**
     * stitch_sequential template function implementation
     * @brief Stitches a sequence of images together progressively from any input range.
     */
    template<std::ranges::input_range RangeT>
    requires (std::same_as<std::ranges::range_value_t<RangeT>, Image<RGB>>)
    Image<RGB> stitch_sequential(const RangeT& images, const double ratio_threshold = 0.7)
    {
        auto it = std::ranges::begin(images);
        auto const end = std::ranges::end(images);

        if (it == end) // Empty range
        {
            std::cerr << "Error: At least one image is required for stitching.\n";
            return Image<RGB>();
        }

        Image<RGB> panorama = *it; // The first image
        ++it;

        if (it == end) // Only one image in the range
        {
            std::cout << "Warning: Only one image provided. Returning the original image.\n";
            return panorama;
        }

        std::size_t i = 1;
        while(it != end)
        {
            const auto& next_image = *it;
            std::cout << "\n--- Stitching image " << i + 1 << " onto current panorama ---\n";
            
            // Find the transformation from the current panorama to the next image
            const TinyDIP::SiftParams sift_params = {};
            auto H = find_stitch_homography(panorama, next_image, sift_params, ratio_threshold);
            if(H.empty())
            {
                std::cerr << "Stitching failed during homography calculation for image " << i+1 << ". Returning intermediate result.\n";
                return panorama;
            }

            // Attempt to create the next stage of the panorama
            auto next_panorama = create_stitched_image(panorama, next_image, H);
            if(next_panorama.getWidth() == 0)
            {
                 std::cerr << "Stitching failed during warping/blending of image " << i+1 << ". Returning intermediate result.\n";
                 return panorama; // Return the last successful panorama
            }
            
            // Update the panorama only on success
            panorama = next_panorama; 
            
            ++it;
            ++i;
        }

        return panorama;
    }

    //  add_border_2d template function implementation
    template<class ExecutionPolicy, class ElementT>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr static auto add_border_2d(ExecutionPolicy&& execution_policy, const Image<ElementT>& input, const std::size_t width, const ElementT& default_element)
    {
        if (input.getDimensionality() != 2)
        {
            throw std::runtime_error("add_border_2d is implemented for 2D images only.");
        }
        Image<ElementT> output_image(input.getWidth() + 2 * width, input.getHeight() + 2 * width);
        output_image.setAllValue(std::forward<ExecutionPolicy>(execution_policy), default_element);
        return TinyDIP::paste2D(
            std::forward<ExecutionPolicy>(execution_policy),
            output_image,
            input,
            width,
            width,
            default_element
        );
    }
}

#endif