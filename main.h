#ifndef TINYDIP_MAIN_H
#define TINYDIP_MAIN_H

//  Standard Library Headers
#include <algorithm>
#include <any>
#include <array>
#include <charconv>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <execution>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <numbers>
#include <optional>
#include <print>
#include <random>
#include <ranges>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <typeinfo>
#include <type_traits>
#include <utility>
#include <vector>

//  Local Headers
#include "basic_functions.h"
#include "image_io.h"
#include "image_operations.h"
#include "timer.h"
#include "plugins/command_usage_registry.h"

template <typename T>
using is_std_complex = TinyDIP::is_complex<std::remove_cvref_t<T>>;
template <typename T>
inline constexpr bool is_std_complex_v = is_std_complex<T>::value;

template <typename RangeT>
concept string_token_range =
    std::ranges::input_range<RangeT> &&
    (std::convertible_to<std::ranges::range_value_t<RangeT>, std::string_view> ||
     std::convertible_to<std::ranges::range_value_t<RangeT>, std::string>);

//  match_any template function implementation
//  Helper function to flawlessly check if a target string matches any element in an input container
template <string_token_range RangeT>
constexpr bool match_any(const std::string_view target, const RangeT& container)
{
    return std::ranges::find(std::ranges::begin(container), std::ranges::end(container), target) != std::ranges::end(container);
}

inline constexpr std::array<std::string_view, 4> standard_execution_policies = { "seq", "par", "par_unseq", "unseq" };

constexpr bool is_execution_policy_token(const std::string_view sv)
{
    return match_any(sv, standard_execution_policies);
}

//  extract_policy_string template function implementation
//  Helper to gracefully extract an execution policy from CLI arguments natively
template <string_token_range RangeT>
constexpr std::string_view extract_policy_string(const RangeT& args)
{
    for (const auto& arg : args)
    {
        const std::string_view sv(arg);
        if (is_execution_policy_token(sv))
        {
            return sv;
        }
    }
    return "";
}

//  args_filter template function implementation
//  Helper to gracefully filter out execution policies from CLI arguments natively
template <typename ArgsContainer = std::vector<std::string_view>, string_token_range RangeT = std::span<const std::string_view>>
constexpr ArgsContainer args_filter(const RangeT& args)
{
    ArgsContainer filtered_args;

    if constexpr (std::ranges::sized_range<RangeT> && requires { filtered_args.reserve(1); })
    {
        filtered_args.reserve(std::ranges::size(args));
    }

    for (const auto& arg : args)
    {
        const std::string_view sv(arg);
        if (!is_execution_policy_token(sv))
        {
            if constexpr (requires { filtered_args.emplace_back(sv); })
            {
                filtered_args.emplace_back(sv);
            }
            else if constexpr (requires { filtered_args.push_back(sv); })
            {
                filtered_args.push_back(sv);
            }
            else
            {
                filtered_args.insert(std::ranges::end(filtered_args), typename ArgsContainer::value_type(sv));
            }
        }
    }

    return filtered_args;
}

//  Helpers to inspect, update, or insert at a logical (non-execution-policy) argument index
template <string_token_range RangeT>
constexpr std::string_view get_logical_non_policy_arg(const RangeT& args, const int logical_idx) noexcept
{
    if (logical_idx < 0)
    {
        return {};
    }
    int non_policy_seen = 0;
    for (const auto& tok : args)
    {
        const std::string_view sv(tok);
        if (!is_execution_policy_token(sv))
        {
            if (non_policy_seen == logical_idx)
            {
                return sv;
            }
            ++non_policy_seen;
        }
    }
    return {};
}

template <string_token_range RangeT>
requires std::assignable_from<std::ranges::range_reference_t<RangeT>, std::string_view>
constexpr bool set_logical_non_policy_arg(
    RangeT& target_args,
    const int logical_idx,
    const std::string_view new_val)
{
    if (logical_idx < 0)
    {
        return false;
    }
    int non_policy_seen = 0;
    for (auto&& tok : target_args)
    {
        if (!is_execution_policy_token(std::string_view(tok)))
        {
            if (non_policy_seen == logical_idx)
            {
                tok = new_val;
                return true;
            }
            ++non_policy_seen;
        }
    }
    return false;
}

//  sanitize_string_view function implementation
//  Helper for safely sanitizing cross-platform path strings and REPL tokens natively with zero allocations
constexpr std::string_view sanitize_string_view(std::string_view sv)
{
    auto is_junk = [](unsigned char c) { return std::isspace(c) || c == '\r' || c == '\n' || c == '\"' || c == '\''; };
    while (!sv.empty() && is_junk(static_cast<unsigned char>(sv.back())))
    {
        sv.remove_suffix(1);
    }
    while (!sv.empty() && is_junk(static_cast<unsigned char>(sv.front())))
    {
        sv.remove_prefix(1);
    }
    return sv;
}

//  get_lowercase_extension function implementation
inline std::string get_lowercase_extension(const std::filesystem::path& path)
{
    if (!path.has_extension())
    {
        return {};
    }
    std::string ext = path.extension().string();
    std::ranges::transform(
        ext,
        ext.begin(),
        [](const unsigned char c) { return static_cast<char>(std::tolower(c)); }
    );
    return ext;
}

//  iequals function implementation
//  Helper for zero-allocation, compile-time case-insensitive string comparison
constexpr bool iequals(const std::string_view a, const std::string_view b)
{
    return std::ranges::equal(a, b, [](const unsigned char c1, const unsigned char c2)
        {
            auto to_lower = [](const unsigned char c) { return (c >= 'A' && c <= 'Z') ? (c + ('a' - 'A')) : c; };
            return to_lower(c1) == to_lower(c2);
        });
}

//  Helper to reassemble brace-enclosed multi-channel tokens (e.g., "{0,", "0,", "0}" -> "{0, 0, 0}")
template <string_token_range RangeT>
constexpr std::vector<std::string> merge_braced_args(const RangeT& args)
{
    const auto raw_filtered = args_filter(args);
    std::vector<std::string> merged_args;
    merged_args.reserve(std::ranges::size(raw_filtered));

    bool in_braces = false;
    std::string current_braced;

    for (const auto& sv : raw_filtered)
    {
        const std::string_view clean_tok = sanitize_string_view(sv);
        if (!in_braces)
        {
            if (clean_tok.starts_with('{') && !clean_tok.ends_with('}'))
            {
                in_braces = true;
                current_braced = std::string(clean_tok);
            }
            else
            {
                merged_args.emplace_back(clean_tok);
            }
        }
        else
        {
            current_braced += " ";
            current_braced += std::string(clean_tok);
            if (clean_tok.ends_with('}'))
            {
                in_braces = false;
                merged_args.emplace_back(std::move(current_braced));
                current_braced.clear();
            }
        }
    }

    if (in_braces && !current_braced.empty())
    {
        merged_args.emplace_back(std::move(current_braced));
    }

    return merged_args;
}

//  parse_arg template function implementation
//  Helper for converting string_view to numeric or multi-channel types safely using std::from_chars (C++17/C++20 High Performance)
template <typename T>
T parse_arg(const std::string_view sv)
{
    const std::string_view clean_sv = sanitize_string_view(sv);
    T result{};
    if constexpr (std::same_as<T, bool>)
    {
        if (clean_sv == "1" || iequals(clean_sv, "true"))
        {
            return true;
        }
        else if (clean_sv == "0" || iequals(clean_sv, "false"))
        {
            return false;
        }
        else
        {
            throw std::invalid_argument(std::string("Error parsing boolean argument (expected true/false/1/0): ") + std::string(clean_sv));
        }
    }
    else if constexpr (std::is_arithmetic_v<T>)
    {
        auto [ptr, ec] = std::from_chars(clean_sv.data(), clean_sv.data() + std::ranges::size(clean_sv), result);
        if (ec != std::errc())
        {
            throw std::invalid_argument(std::string("Error parsing argument: ") + std::string(clean_sv));
        }
    }
    else if constexpr (requires { result.channels[0]; std::ranges::size(result.channels); })
    {
        using ChannelT = std::remove_cvref_t<decltype(result.channels[0])>;
        if constexpr (std::is_arithmetic_v<ChannelT>)
        {
            constexpr std::size_t num_channels = std::ranges::size(result.channels);

            std::string_view inner_sv = clean_sv;
            if (inner_sv.starts_with('{') && inner_sv.ends_with('}'))
            {
                inner_sv = sanitize_string_view(inner_sv.substr(1, inner_sv.size() - 2));
            }

            std::size_t channel_idx = 0;
            for (const auto part : std::views::split(inner_sv, ','))
            {
                if (channel_idx >= num_channels)
                {
                    throw std::invalid_argument(std::string("Too many channel values in argument: ") + std::string(clean_sv));
                }
                const std::string_view token(std::ranges::begin(part), std::ranges::end(part));
                result.channels[channel_idx] = parse_arg<ChannelT>(token);
                ++channel_idx;
            }

            if (channel_idx != num_channels)
            {
                throw std::invalid_argument(std::string("Incomplete channel values in argument (expected ") + std::to_string(num_channels) + "): " + std::string(clean_sv));
            }
        }
        else
        {
            throw std::invalid_argument("Parsing raw string literals into this non-arithmetic multi-channel data type is unsupported. Please use a memory variable ($var) instead.");
        }
    }
    else if constexpr (is_std_complex_v<T>)
    {
        using ValueT = typename T::value_type;
        if constexpr (std::is_arithmetic_v<ValueT>)
        {
            std::string_view inner_sv = clean_sv;
            if (inner_sv.starts_with('{') && inner_sv.ends_with('}'))
            {
                inner_sv = sanitize_string_view(inner_sv.substr(1, inner_sv.size() - 2));
            }

            std::array<ValueT, 2> parts{};
            std::size_t idx = 0;
            for (const auto part : std::views::split(inner_sv, ','))
            {
                if (idx >= 2)
                {
                    throw std::invalid_argument(std::string("Too many complex components in argument: ") + std::string(clean_sv));
                }
                const std::string_view token(std::ranges::begin(part), std::ranges::end(part));
                parts[idx] = parse_arg<ValueT>(token);
                ++idx;
            }

            if (idx == 1)
            {
                result = T(parts[0], ValueT{});
            }
            else if (idx == 2)
            {
                result = T(parts[0], parts[1]);
            }
            else
            {
                throw std::invalid_argument(std::string("Error parsing complex argument: ") + std::string(clean_sv));
            }
        }
        else
        {
            throw std::invalid_argument("Parsing raw string literals into this complex data type is unsupported. Please use a memory variable ($var) instead.");
        }
    }
    else if constexpr (requires(std::stringstream& stream) { stream >> result; })
    {
        std::string temp(clean_sv);
        std::stringstream ss(temp);
        if (!(ss >> result))
        {
            throw std::invalid_argument(std::string("Error parsing argument: ") + temp);
        }
    }
    else
    {
        throw std::invalid_argument("Parsing raw string literals into this complex data type is unsupported. Please use a memory variable ($var) instead.");
    }
    return result;
}

template <typename T>
requires (std::is_arithmetic_v<T> && !std::same_as<T, bool>)
[[nodiscard]] constexpr bool try_parse_exact_arithmetic(const std::string_view sv, T& out) noexcept
{
    const std::string_view clean_sv = sanitize_string_view(sv);
    if (clean_sv.empty())
    {
        return false;
    }
    const char* const first = clean_sv.data();
    const char* const last = first + clean_sv.size();
    const auto [ptr, ec] = std::from_chars(first, last, out);
    return ec == std::errc() && ptr == last;
}

// ------------------------------------------------------------------------------------
//  Iterable Container Detection Traits
// ------------------------------------------------------------------------------------

//  is_vector template struct implementation
template <typename T> struct is_vector : std::false_type {};
template <typename T, typename A> struct is_vector<std::vector<T, A>> : std::true_type {};
template <typename T> inline constexpr bool is_vector_v = is_vector<T>::value;

template <typename T> struct is_deque : std::false_type {};
template <typename T, typename A> struct is_deque<std::deque<T, A>> : std::true_type {};
template <typename T> inline constexpr bool is_deque_v = is_deque<T>::value;

template <typename T> struct is_list : std::false_type {};
template <typename T, typename A> struct is_list<std::list<T, A>> : std::true_type {};
template <typename T> inline constexpr bool is_list_v = is_list<T>::value;

template <typename T> struct is_std_array : std::false_type {};
template <typename T, std::size_t N> struct is_std_array<std::array<T, N>> : std::true_type {};
template <typename T> inline constexpr bool is_std_array_v = is_std_array<T>::value;

//  match_any_type template function implementation
template <typename TupleT, class FunT>
constexpr bool match_any_type(FunT&& func)
{
    return [&]<template <typename...> class TupleLike, typename... Ts>(std::type_identity<TupleLike<Ts...>>)
    {
        return (... || std::forward<FunT>(func).template operator()<Ts>());
    }(std::type_identity<TupleT>{});
}

// ------------------------------------------------------------------------------------
//  Advanced Metaprogramming Type Generation Registries
// ------------------------------------------------------------------------------------

#ifndef TINYDIP_FULL_BUILD

using core_numeric_types = std::tuple<
    bool, unsigned char, int, float, double, std::size_t
>;

#else

// Core Fundamental Types
using core_numeric_types = std::tuple<
    bool, char, signed char, unsigned char,
    short, unsigned short, int, unsigned int,
    long, unsigned long, long long, unsigned long long,
    std::int8_t, std::int16_t, std::int32_t, std::int64_t,
    std::uint8_t, std::uint16_t, std::uint32_t, std::uint64_t,
    float, double, long double, std::size_t, std::ptrdiff_t
>;

#endif

using core_floating_point_types = std::tuple<float, double, long double>;

// Metaprogramming Mapping Tools
template <template <typename...> class Wrapper, typename Tuple>
struct tuple_map;

template <template <typename...> class Wrapper, typename... Ts>
struct tuple_map<Wrapper, std::tuple<Ts...>>
{
    using type = std::tuple<Wrapper<Ts>...>;
};

template <template <typename...> class Wrapper, typename Tuple>
using tuple_map_t = typename tuple_map<Wrapper, Tuple>::type;

template <typename... Tuples>
using tuple_cat_t = decltype(std::tuple_cat(std::declval<Tuples>()...));

// Deduplicate types in a std::tuple to prevent redundant template instantiations across platform typedef aliases
template <typename AccTuple, typename RemainingTuple>
struct tuple_unique_impl;

template <typename AccTuple>
struct tuple_unique_impl<AccTuple, std::tuple<>>
{
    using type = AccTuple;
};

template <typename... AccTs, typename HeadT, typename... TailTs>
struct tuple_unique_impl<std::tuple<AccTs...>, std::tuple<HeadT, TailTs...>>
{
    using next_acc = std::conditional_t<
        (std::is_same_v<HeadT, AccTs> || ...),
        std::tuple<AccTs...>,
        std::tuple<AccTs..., HeadT>
    >;
    using type = typename tuple_unique_impl<next_acc, std::tuple<TailTs...>>::type;
};

template <typename Tuple>
using tuple_unique_t = typename tuple_unique_impl<std::tuple<>, Tuple>::type;

// -----------------------------------------------------------------------------
// Advanced NTTP Metaprogramming: Dynamic Array Size Generation
// -----------------------------------------------------------------------------

// Generate an index sequence representing [Min, Max]
template <std::size_t Min, std::size_t Max, std::size_t... Is>
constexpr auto make_range_sequence_impl(std::index_sequence<Is...>)
{
    return std::index_sequence<(Min + Is)...>{};
}

template <std::size_t Min, std::size_t Max>
requires (Min <= Max)
using make_range_sequence = decltype(make_range_sequence_impl<Min, Max>(std::make_index_sequence<Max - Min + 1>{}));

// Map an entire Tuple of types to std::array<T, N> for a fixed size N
template <typename Tuple, std::size_t N>
struct make_array_tuple;

template <typename... Ts, std::size_t N>
struct make_array_tuple<std::tuple<Ts...>, N>
{
    using type = std::tuple<std::array<Ts, N>...>;
};

// Perform a cartesian product: Concatenate make_array_tuple for all Ns in the sequence
template <typename Tuple, typename IndexSeq>
struct generate_arrays_impl;

template <typename Tuple, std::size_t... Ns>
struct generate_arrays_impl<Tuple, std::index_sequence<Ns...>>
{
    // Expands to tuple_cat_t< std::tuple<std::array<Ts, 3>...>, std::tuple<std::array<Ts, 4>...>, ... >
    using type = tuple_cat_t<typename make_array_tuple<Tuple, Ns>::type...>;
};

// User-friendly alias
template <typename Tuple, std::size_t Min, std::size_t Max>
using generate_arrays_t = typename generate_arrays_impl<Tuple, make_range_sequence<Min, Max>>::type;

// Helper aliases to bridge TinyDIP's Non-Type Template Parameters (NTTP) for tuple mapping
template <typename T>
using multichannel_t = TinyDIP::MultiChannel<T>;

template <typename T>
using image_t = TinyDIP::Image<T>;

// gaussian_params_t helper alias
// gaussian_params_t is a helper alias to bridge GaussianParameters2D's NTTP for tuple mapping.
// Helper alias to bridge GaussianParameters2D's NTTP for tuple mapping
template <typename T>
using gaussian_params_t = TinyDIP::GaussianParameters2D<T>;

// Helper aliases to bridge TinyDIP::Histogram for tuple mapping
template <typename T>
using histogram_t = TinyDIP::Histogram<T, std::size_t>;

template <typename T>
using histogram_int_t = TinyDIP::Histogram<T, int>;

template <typename T>
using histogram_prob_t = TinyDIP::Histogram<T, double>;

template <typename ElementTuple, typename CountT>
struct make_histogram_tuple;

template <typename... ElementTs, typename CountT>
struct make_histogram_tuple<std::tuple<ElementTs...>, CountT>
{
    using type = std::tuple<TinyDIP::Histogram<ElementTs, CountT>...>;
};

template <typename ElementTuple, typename CountTuple>
struct generate_histograms_impl;

template <typename ElementTuple, typename... CountTs>
struct generate_histograms_impl<ElementTuple, std::tuple<CountTs...>>
{
    using type = tuple_cat_t<typename make_histogram_tuple<ElementTuple, CountTs>::type...>;
};

template <typename ElementTuple, typename CountTuple>
using generate_histograms_t = typename generate_histograms_impl<ElementTuple, CountTuple>::type;

#ifndef TINYDIP_FULL_BUILD

using histogram_count_types = tuple_unique_t<std::tuple<
    std::size_t, int, std::ptrdiff_t, float, double
>>;

#else

using histogram_count_types = tuple_unique_t<std::tuple<
    signed char, unsigned char,
    short, unsigned short,
    int, unsigned int,
    long, unsigned long,
    long long, unsigned long long,
    std::int8_t, std::int16_t, std::int32_t, std::int64_t,
    std::uint8_t, std::uint16_t, std::uint32_t, std::uint64_t,
    float, double, long double,
    std::size_t, std::ptrdiff_t
>>;

#endif

// Exhaustive Derived Type Auto-Generation
using all_multichannel_types = tuple_map_t<multichannel_t, core_numeric_types>;
using all_complex_types = tuple_map_t<std::complex, core_floating_point_types>;
using all_complex_multichannel_types = tuple_map_t<multichannel_t, all_complex_types>;
using all_vector_types = tuple_map_t<std::vector, core_numeric_types>;
using all_deque_types = tuple_map_t<std::deque, core_numeric_types>;
using all_list_types = tuple_map_t<std::list, core_numeric_types>;
using all_array_types = generate_arrays_t<core_numeric_types, 3, 4>;
using all_custom_scalar_types = std::tuple<TinyDIP::RGB, TinyDIP::RGB_DOUBLE, TinyDIP::HSV>;
using all_gaussian_params_types = tuple_map_t<gaussian_params_t, core_floating_point_types>;
using histogram_capable_types = tuple_cat_t<
    core_numeric_types,
    all_custom_scalar_types,
    all_multichannel_types
>;
using all_histogram_types = tuple_map_t<histogram_t, histogram_capable_types>;
using all_histogram_int_types = tuple_map_t<histogram_int_t, histogram_capable_types>;
using all_histogram_prob_types = tuple_map_t<histogram_prob_t, histogram_capable_types>;

using master_histogram_types = generate_histograms_t<
    tuple_unique_t<histogram_capable_types>,
    histogram_count_types
>;

using sequence_container_types = tuple_cat_t<
    all_vector_types,
    all_deque_types,
    all_list_types,
    all_array_types
>;

// Non-numeric Leaf Scalar Tuple (Custom RGB/HSV, MultiChannel, and std::complex pixel types)
using non_numeric_leaf_scalar_types = tuple_cat_t<
    all_custom_scalar_types,
    all_multichannel_types,
    all_complex_types,
    all_complex_multichannel_types
>;

// 1D Vectors of Non-Numeric Pixel/Complex Element Types (e.g., std::vector<TinyDIP::RGB> from Histogram argmax/argmin)
using all_pixel_vector_types = tuple_map_t<std::vector, non_numeric_leaf_scalar_types>;

// Leaf Scalar Tuple (All non-container scalar & pixel element types)
using leaf_scalar_types = tuple_cat_t<
    core_numeric_types,
    non_numeric_leaf_scalar_types
>;

// Master Scalar Tuple (Exhaustively includes ALL valid scalar and container output types)
using master_scalar_types = tuple_cat_t<
    leaf_scalar_types,
    sequence_container_types,
    all_pixel_vector_types,
    all_gaussian_params_types
>;

// Master Image Tuple (Exhaustively includes ALL valid image structures)
using master_image_types = tuple_map_t<image_t, leaf_scalar_types>;

// Master Data Tuple (Exhaustively includes ALL valid image structures AND containers)
using master_data_types = tuple_cat_t<
    master_image_types,
    sequence_container_types
>;

// Distinct tuple exclusively tailored for segregating complex formatting logic natively
using complex_scalar_types_for_printing = tuple_cat_t<
    non_numeric_leaf_scalar_types,
    sequence_container_types,
    all_pixel_vector_types,
    all_gaussian_params_types
>;

using all_vector_image_types = tuple_map_t<std::vector, master_image_types>;
using all_deque_image_types = tuple_map_t<std::deque, master_image_types>;
using all_list_image_types = tuple_map_t<std::list, master_image_types>;

//  master_image_container_types type is used to identify all container types 
// that hold images, which allows the workspace listing function to apply special
// formatting logic for these types (e.g. printing count and first image size) without having to check each container type separately.
using master_image_container_types = tuple_cat_t<
    all_vector_image_types,
    all_deque_image_types,
    all_list_image_types
>;

//  2-level nested image container types (e.g., std::vector<std::vector<TinyDIP::Image<T>>>)
using master_nested_image_container_types = tuple_cat_t<
    tuple_map_t<std::vector, master_image_container_types>,
    tuple_map_t<std::deque, all_vector_image_types>,
    tuple_map_t<std::list, all_vector_image_types>
>;

//  2-level nested scalar & pixel container types (e.g., std::vector<std::vector<T>>, std::vector<std::vector<TinyDIP::RGB>>)
using master_nested_scalar_container_types = tuple_map_t<
    std::vector,
    tuple_cat_t<sequence_container_types, all_pixel_vector_types>
>;

//  Master 2-level nested container registry
using master_nested_container_types = tuple_cat_t<
    master_nested_image_container_types,
    master_nested_scalar_container_types
>;

//  Sliced Image & Container Tuples shared across multi-part and single-file plugins
using image_types = tuple_map_t<image_t, core_numeric_types>;

using custom_and_multichannel_image_types = tuple_cat_t<
    tuple_map_t<image_t, all_custom_scalar_types>,
    tuple_map_t<image_t, all_multichannel_types>
>;

template <typename T>
inline constexpr bool is_sequence_container_v =
    is_vector_v<T> || is_deque_v<T> || is_list_v<T> || is_std_array_v<T>;


//  canonicalize_target_type_key function implementation
//  Canonicalizes user-supplied or RTTI/signature type strings (e.g. "TinyDIP::Image<float>",
//  "MultiChannel<Float, 3>", "std::size_t") into a normalized lowercase key.
inline std::string canonicalize_target_type_key(const std::string_view raw_token)
{
    auto starts_with_icase = [](const std::string_view sv, const std::string_view prefix) constexpr noexcept
    {
        return sv.size() >= prefix.size() && iequals(sv.substr(0, prefix.size()), prefix);
    };

    std::string_view s = sanitize_string_view(raw_token);

    if (starts_with_icase(s, "class "))
    {
        s = sanitize_string_view(s.substr(6));
    }
    else if (starts_with_icase(s, "struct "))
    {
        s = sanitize_string_view(s.substr(7));
    }

    if (starts_with_icase(s, "TinyDIP::Image<") && s.ends_with('>'))
    {
        s = sanitize_string_view(s.substr(15, s.size() - 16));
    }
    else if (starts_with_icase(s, "Image<") && s.ends_with('>'))
    {
        s = sanitize_string_view(s.substr(6, s.size() - 7));
    }

    std::string lowered;
    lowered.reserve(s.size());
    bool prev_space = false;
    for (const char ch : s)
    {
        const auto uch = static_cast<unsigned char>(ch);
        if (uch == ' ' || uch == '\t' || uch == '\r' || uch == '\n')
        {
            if (!prev_space && !lowered.empty())
            {
                lowered.push_back(' ');
                prev_space = true;
            }
        }
        else
        {
            const char lch = (uch >= 'A' && uch <= 'Z')
                ? static_cast<char>(uch + ('a' - 'A'))
                : ch;
            lowered.push_back(lch);
            prev_space = false;
        }
    }
    if (!lowered.empty() && lowered.back() == ' ')
    {
        lowered.pop_back();
    }

    std::string compact;
    compact.reserve(lowered.size());
    for (std::size_t i = 0; i < lowered.size(); ++i)
    {
        const char c = lowered[i];
        if (c == ' ')
        {
            const bool prev_punct = !compact.empty() &&
                (compact.back() == '<' || compact.back() == '>' || compact.back() == ',');
            const bool next_punct = (i + 1 < lowered.size()) &&
                (lowered[i + 1] == '<' || lowered[i + 1] == '>' || lowered[i + 1] == ',');
            if (prev_punct || next_punct)
            {
                continue;
            }
        }
        compact.push_back(c);
    }

    constexpr std::array<std::string_view, 4> qualifiers = {
        "class ", "struct ", "tinydip::", "std::"
    };
    std::string result;
    result.reserve(compact.size());
    std::size_t pos = 0;
    while (pos < compact.size())
    {
        const bool at_boundary = (pos == 0) ||
            compact[pos - 1] == '<' ||
            compact[pos - 1] == ',' ||
            compact[pos - 1] == ' ';

        bool stripped = false;
        if (at_boundary)
        {
            for (const std::string_view q : qualifiers)
            {
                if (std::string_view(compact).substr(pos).starts_with(q))
                {
                    pos += q.size();
                    stripped = true;
                    break;
                }
            }
        }

        if (!stripped)
        {
            result.push_back(compact[pos]);
            ++pos;
        }
    }

    return result;
}

template <typename TupleT>
struct make_type_identity_variant;

template <typename... Ts>
struct make_type_identity_variant<std::tuple<Ts...>>
{
    using type = std::variant<std::type_identity<Ts>...>;
};

template <typename TupleT>
using make_type_identity_variant_t = typename make_type_identity_variant<TupleT>::type;

template <typename T>
requires (std::is_object_v<T> && (TinyDIP::is_streamable<T> || TinyDIP::detail::is_formattable_compat<T>))
[[nodiscard]] constexpr decltype(auto) promote_byte_for_print(const T& val) noexcept
{
    if constexpr (sizeof(T) == 1 && std::is_integral_v<T>)
    {
        return +val;
    }
    else
    {
        return val;
    }
}

template <typename OStreamT, std::ranges::input_range SeqT>
requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
void print_sequence_braced(OStreamT& os, const SeqT& seq)
{
    os << "{";
    bool first = true;
    for (const auto& elem : seq)
    {
        if (!first)
        {
            os << ", ";
        }
        using ElemT = std::remove_cvref_t<decltype(elem)>;
        if constexpr (requires { elem.channels[0]; std::ranges::size(elem.channels); })
        {
            print_sequence_braced(os, elem.channels);
        }
        else if constexpr (TinyDIP::is_complex_data_v<ElemT> && requires { elem.real(); elem.imag(); })
        {
            os << "(" << elem.real() << " + " << elem.imag() << "i)";
        }
        else
        {
            os << promote_byte_for_print(elem);
        }
        first = false;
    }
    os << "}";
}

//  Shared formatting helpers for nested scalar containers and histograms
template <typename OStreamT, typename OuterContainerT>
requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
void print_nested_scalar_braced(OStreamT& os, const OuterContainerT& outer)
{
    os << "{";
    bool first_outer = true;
    for (const auto& inner : outer)
    {
        if (!first_outer)
        {
            os << ", ";
        }
        print_sequence_braced(os, inner);
        first_outer = false;
    }
    os << "}";
}

template <typename OStreamT, typename HistT>
requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
void print_histogram_bins_and_summary(OStreamT& os, const HistT& hist)
{
    using ElementT = typename HistT::element_type;
    using CountT = typename HistT::count_type;

    std::size_t non_zero_bins = 0;
    const auto print_count = [&](const CountT& c)
    {
        std::print(os, "{}\n", promote_byte_for_print(c));
    };

    if constexpr (HistT::is_dense_v)
    {
        for (std::size_t i = 0; i < hist.size(); ++i)
        {
            const auto c = hist.getCount(static_cast<ElementT>(i));
            if (c != CountT{0})
            {
                std::print(os, "  [{}] : ", i);
                print_count(c);
                ++non_zero_bins;
            }
        }
    }
    else
    {
        for (const auto& [key, c] : hist)
        {
            if (c != CountT{0})
            {
                if constexpr (requires { key.channels[0]; std::ranges::size(key.channels); })
                {
                    os << "  [";
                    print_sequence_braced(os, key.channels);
                    os << "] : ";
                }
                else
                {
                    std::print(os, "  [{}] : ", promote_byte_for_print(key));
                }
                print_count(c);
                ++non_zero_bins;
            }
        }
    }

    const auto total_count = hist.getCountSum();
    std::print(os, "Histogram summary: {} active bin(s), total count = {}\n", non_zero_bins, promote_byte_for_print(total_count));
}

//  get_type_name template function implementation
//  Generic compile-time helper to automatically extract exact human-readable string views for any type.
//  This utilizes compile-time SFINAE reflection over compiler signature macros.
template <typename T>
constexpr std::string_view get_type_name()
{
#if defined(__clang__)
    constexpr std::string_view name = __PRETTY_FUNCTION__;
    constexpr std::size_t start = name.find("T = ") + 4;
    constexpr std::size_t end = name.find_last_of(']');
    return name.substr(start, end - start);
#elif defined(__GNUC__)
    constexpr std::string_view name = __PRETTY_FUNCTION__;
    constexpr std::size_t start = name.find("with T = ") + 9;
    constexpr std::size_t semi_colon_pos = name.find(';', start);
    constexpr std::size_t end = (semi_colon_pos != std::string_view::npos) ? semi_colon_pos : name.find_last_of(']');
    return name.substr(start, end - start);
#elif defined(_MSC_VER)
    constexpr std::string_view name = __FUNCSIG__;
    constexpr std::size_t start = name.find("get_type_name<") + 14;
    constexpr std::size_t end = name.rfind(">(void)");
    return name.substr(start, end - start);
#else
    return "Unknown Type";
#endif
}

template <typename TupleT, typename ExtraRegistrar = void(*)(int)>
inline auto build_canonical_type_alias_map(ExtraRegistrar&& extra_registrar = nullptr)
{
    using VariantT = make_type_identity_variant_t<TupleT>;
    std::map<std::string, VariantT, std::less<>> m;

    auto add = [&]<typename T>(const std::initializer_list<std::string_view> names)
    {
        if constexpr (std::constructible_from<VariantT, std::type_identity<T>>)
        {
            for (const std::string_view raw_name : names)
            {
                std::string key = canonicalize_target_type_key(raw_name);
                if (key.empty())
                {
                    continue;
                }
                m.emplace(key, std::type_identity<T>{});
                if (key.find(' ') != std::string::npos)
                {
                    std::string underscored = key;
                    std::ranges::replace(underscored, ' ', '_');
                    m.emplace(std::move(underscored), std::type_identity<T>{});
                }
            }
        }
    };

    for_each_type<TupleT>(
        [&]<typename EachT>()
        {
            add.template operator()<EachT>({
                typeid(EachT).name(),
                get_type_name<EachT>()
            });
        }
    );

    add.template operator()<std::int8_t>({"int8", "int8_t", "schar"});
    add.template operator()<unsigned char>({"uint8", "uint8_t", "uchar", "grayscale"});
    add.template operator()<short>({"short", "int16", "int16_t", "signed short"});
    add.template operator()<unsigned short>({"ushort", "uint16", "uint16_t"});
    add.template operator()<int>({"int", "int32", "int32_t", "signed int"});
    add.template operator()<unsigned int>({"uint", "uint32", "uint32_t"});
    add.template operator()<long>({"long", "signed long"});
    add.template operator()<unsigned long>({"ulong"});
    add.template operator()<long long>({"llong", "long long"});
    add.template operator()<unsigned long long>({"ullong", "unsigned long long"});
    add.template operator()<std::size_t>({"size_t", "uint64", "uint64_t"});
    add.template operator()<std::ptrdiff_t>({"ptrdiff_t", "int64", "int64_t", "llong"});
    add.template operator()<float>({"float", "float32", "fp32"});
    add.template operator()<double>({"double", "float64", "fp64"});
    add.template operator()<long double>({"ldouble", "float128"});

    if constexpr (std::invocable<ExtraRegistrar, decltype(add)&>)
    {
        extra_registrar(add);
    }

    return m;
}

//  execute_type_action template function implementation
template <typename TargetT, typename TupleT, typename FallbackFun, std::size_t I = 0>
constexpr decltype(auto) execute_type_action(TupleT&& action_map, FallbackFun&& fallback)
{
    if constexpr (I < std::tuple_size_v<std::remove_cvref_t<TupleT>>)
    {
        using CurrentPair = std::tuple_element_t<I, std::remove_cvref_t<TupleT>>;
        if constexpr (std::is_same_v<TargetT, typename CurrentPair::type>)
        {
            return std::get<I>(std::forward<TupleT>(action_map)).action();
        }
        else
        {
            return execute_type_action<TargetT, TupleT, FallbackFun, I + 1>(
                std::forward<TupleT>(action_map), std::forward<FallbackFun>(fallback));
        }
    }
    else
    {
        return std::forward<FallbackFun>(fallback)();
    }
}

//  Workspace struct implementation
//  In-Memory Workspace for REPL session state
struct Workspace
{
    std::map<std::string, std::any> memory_store;
    mutable std::mutex mtx;

    template <typename T>
    void store(const std::string_view name, T&& item)
    {
        std::lock_guard<std::mutex> lock(mtx);
        memory_store[std::string(sanitize_string_view(name))] = std::forward<T>(item);
    }

    template <typename T>
    const T* retrieve(const std::string_view name) const
    {
        std::lock_guard<std::mutex> lock(mtx);
        if (auto it = memory_store.find(std::string(sanitize_string_view(name))); it != std::ranges::end(memory_store))
        {
            if (it->second.type() == typeid(T))
            {
                return std::any_cast<T>(&(it->second));
            }
        }
        return nullptr;
    }

    //  retrieve_any function implementation
    std::optional<std::any> retrieve_any(const std::string_view name) const
    {
        std::lock_guard<std::mutex> lock(mtx);
        if (auto it = memory_store.find(std::string(sanitize_string_view(name))); it != std::ranges::end(memory_store))
        {
            return it->second;
        }
        return std::nullopt;
    }

    //  remove function implementation
    bool remove(const std::string_view name)
    {
        std::lock_guard<std::mutex> lock(mtx);
        const std::string key = std::string(sanitize_string_view(name));
        if (auto it = memory_store.find(key); it != std::ranges::end(memory_store))
        {
            memory_store.erase(it);
            return true;
        }
        return false;
    }

    //  rename function implementation
    bool rename(const std::string_view old_name, const std::string_view new_name)
    {
        std::lock_guard<std::mutex> lock(mtx);
        const std::string old_key(sanitize_string_view(old_name));
        if (auto it = memory_store.find(old_key); it != std::ranges::end(memory_store))
        {
            //  Use std::move to natively transfer ownership of the type-erased object with zero-copy
            memory_store[std::string(sanitize_string_view(new_name))] = std::move(it->second);
            memory_store.erase(it);
            return true;
        }
        return false;
    }

    //  Clear all elements in the workspace memory store
    void clear()
    {
        std::lock_guard<std::mutex> lock(mtx);
        memory_store.clear();
    }

    //  list_variables template function implementation
    template <typename OStreamT = std::ostream>
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    void list_variables(OStreamT& os) const
    {
        std::lock_guard<std::mutex> lock(mtx);
        
        if (std::ranges::empty(memory_store))
        {
            os << "  (Workspace is empty)\n";
            return;
        }

        //  print_size lambda implementation
        // Generic lambda to cleanly format and print image dimensions
        auto print_size = [&os](const std::ranges::random_access_range auto& size_range)
        {
            auto it = std::ranges::begin(size_range);
            const auto end = std::ranges::end(size_range);
            if (it != end)
            {
                os << +(*it);
                ++it;
                for (; it != end; ++it)
                {
                    os << " x " << +(*it);
                }
            }
        };

        for (const auto& [name, value] : memory_store)
        {
            auto print_prefix = [&]<typename T>()
            {
                os << "  $" << std::left << std::setw(15) << name << " : [" << get_type_name<T>() << "]";
            };

            // Polymorphic lambda returning true if the image type matched
            auto try_print_image = [&]<typename T>() -> bool
            {
                if (value.type() == typeid(T))
                {
                    print_prefix.template operator()<T>();
                    os << ", size = ";
                    const auto* image_ptr = std::any_cast<T>(&value);
                    print_size(image_ptr->getSize());
                    return true;
                }
                return false;
            };

            // Polymorphic lambda returning true if the image container type matched
            auto try_print_image_container = [&]<typename T>() -> bool
            {
                if (value.type() == typeid(T))
                {
                    print_prefix.template operator()<T>();
                    const auto* container_ptr = std::any_cast<T>(&value);
                    os << ", count = " << std::ranges::size(*container_ptr);
                    
                    if (!std::ranges::empty(*container_ptr))
                    {
                        os << " (first image size: ";
                        print_size(std::ranges::begin(*container_ptr)->getSize());
                        os << ")";
                    }
                    return true;
                }
                return false;
            };

            // Polymorphic lambda returning true if the complex custom scalar type matched
            auto try_print_complex_scalar = [&]<typename T>() -> bool
            {
                if (value.type() == typeid(T))
                {
                    print_prefix.template operator()<T>();
                    if constexpr (is_vector_v<T> || is_deque_v<T> || is_list_v<T> || is_std_array_v<T>)
                    {
                        const auto* container_ptr = std::any_cast<T>(&value);
                        os << ", container value = ";
                        print_sequence_braced(os, *container_ptr);
                    }
                    else
                    {
                        if constexpr (std::is_arithmetic_v<T>)
                        {
                            std::print(os, ", scalar value = {}", +std::any_cast<T>(value));
                        }
                        else if constexpr (TinyDIP::is_complex_data_v<T> && requires { std::any_cast<T>(value).real(); std::any_cast<T>(value).imag(); })
                        {
                            const auto& val = std::any_cast<T>(value);
                            std::print(os, ", scalar value = ({} + {}i)", val.real(), val.imag());
                        }
                        else
                        {
                            std::print(os, ", scalar value = ");
                            os << std::any_cast<T>(value);
                        }
                    }
                    return true;
                }
                return false;
            };

            if (match_any_type<master_image_types>(try_print_image))
            {
                // Handled successfully by try_print_image short-circuit logic
            }
            else if (match_any_type<master_image_container_types>(try_print_image_container))
            {
                // Handled successfully by try_print_image_container short-circuit logic
            }
            else if (match_any_type<master_nested_image_container_types>([&]<typename T>() -> bool
            {
                if (value.type() == typeid(T))
                {
                    print_prefix.template operator()<T>();
                    const auto* outer_ptr = std::any_cast<T>(&value);
                    os << ", outer count = " << std::ranges::size(*outer_ptr);
                    if (!std::ranges::empty(*outer_ptr))
                    {
                        const auto& first_inner = *std::ranges::begin(*outer_ptr);
                        os << " (inner[0] count = " << std::ranges::size(first_inner);
                        if (!std::ranges::empty(first_inner))
                        {
                            os << ", first image size: ";
                            print_size(std::ranges::begin(first_inner)->getSize());
                        }
                        os << ")";
                    }
                    return true;
                }
                return false;
            }))
            {
                // Handled successfully by master_nested_image_container_types short-circuit logic
            }
            else if (match_any_type<master_nested_scalar_container_types>([&]<typename T>() -> bool
            {
                if (value.type() == typeid(T))
                {
                    print_prefix.template operator()<T>();
                    const auto* outer_ptr = std::any_cast<T>(&value);
                    std::print(os, ", outer count = {}, nested value = ", std::ranges::size(*outer_ptr));
                    print_nested_scalar_braced(os, *outer_ptr);
                    return true;
                }
                return false;
            }))
            {
                // Handled successfully by master_nested_scalar_container_types short-circuit logic
            }
            else if (match_any_type<master_histogram_types>([&]<typename T>() -> bool
            {
                if (value.type() == typeid(T))
                {
                    print_prefix.template operator()<T>();
                    const auto* hist_ptr = std::any_cast<T>(&value);
                    const auto total_count = hist_ptr->getCountSum();
                    if constexpr (sizeof(total_count) == 1 && std::is_integral_v<decltype(total_count)>)
                    {
                        std::print(os, ", bins = {}, total count = {}", hist_ptr->size(), +total_count);
                    }
                    else
                    {
                        std::print(os, ", bins = {}, total count = {}", hist_ptr->size(), total_count);
                    }
                    return true;
                }
                return false;
            }))
            {
                // Handled successfully by master_histogram_types short-circuit logic
            }
            else if (match_any_type<complex_scalar_types_for_printing>(try_print_complex_scalar))
            {
                // Handled successfully by try_print_complex_scalar short-circuit logic
            }
            else
            {
                // Polymorphic lambda returning true if the numeric type matched
                auto try_print_numeric = [&]<typename T>() -> bool
                {
                    if (value.type() == typeid(T))
                    {
                        print_prefix.template operator()<T>();
                        os << ", scalar value = " << promote_byte_for_print(std::any_cast<T>(value));
                        return true;
                    }
                    return false;
                };

                if (!match_any_type<core_numeric_types>(try_print_numeric))
                {
                    os << "  $" << std::left << std::setw(15) << name 
                       << " : [Type Hash: " << value.type().hash_code() << "] (Unsupported serialization type), type is " << value.type().name();
                }
            }
            os << '\n';
        }
    }
};

//  MetaImageIO struct implementation
//  Generic struct to deal with Workspace memory mapping and direct File I/O operations dynamically
struct MetaImageIO
{
public:
    struct Loader
    {
        template <typename ImageType = TinyDIP::Image<TinyDIP::RGB>>
        constexpr ImageType operator()(const std::string_view arg, Workspace& ws) const
        {
            if (arg.starts_with('$'))
            {
                const std::string_view var_name = arg.substr(1);
                if (const ImageType* img_ptr = ws.retrieve<ImageType>(var_name))
                {
                    return *img_ptr;
                }
                throw std::invalid_argument(std::string("Memory variable not found or type mismatch: ") + std::string(var_name));
            }

            const std::string_view clean_arg = sanitize_string_view(arg);
            const std::filesystem::path input_path = std::string(clean_arg);
            const bool has_ext = input_path.has_extension();
            std::string ext{};
            if (has_ext)
            {
                ext = input_path.extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
            }

            if constexpr (std::is_same_v<ImageType, TinyDIP::Image<TinyDIP::RGB>>)
            {
                if (ext == ".ppm")
                {
                    return TinyDIP::pnm::read(input_path);
                }
                
                return TinyDIP::bmp_read(input_path.string().c_str(), has_ext);
            }
            else if constexpr (std::is_same_v<ImageType, TinyDIP::Image<double>>)
            {
                if (ext == ".csv")
                {
                    return TinyDIP::double_image::read_from_csv(input_path.string().c_str());
                }
                
                return TinyDIP::double_image::read(input_path.string().c_str(), has_ext);
            }
            else if constexpr (std::is_same_v<ImageType, TinyDIP::Image<TinyDIP::HSV>>)
            {
                return TinyDIP::hsv_read(input_path.string().c_str(), has_ext);
            }
            else
            {
                throw std::invalid_argument("Direct file reading is not explicitly implemented for this abstract/complex data type.");
            }
        }
    };

    struct Saver
    {
        template <typename ImageType>
        constexpr void operator()(const std::string_view arg, Workspace& ws, ImageType&& img) const
        {
            if (arg.starts_with('$'))
            {
                const std::string_view var_name = arg.substr(1);
                ws.store(var_name, std::forward<ImageType>(img));
            }
            else
            {
                const std::string_view clean_arg = sanitize_string_view(arg);
                const std::filesystem::path output_filepath = std::string(clean_arg);
                const bool has_ext = output_filepath.has_extension();
                std::string ext{};
                if (has_ext)
                {
                    ext = output_filepath.extension().string();
                    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
                }
                const std::filesystem::path base_path = has_ext ? (output_filepath.parent_path() / output_filepath.stem()) : output_filepath;
                
                if constexpr (std::is_same_v<std::decay_t<ImageType>, TinyDIP::Image<double>>)
                {
                    if (ext == ".csv")
                    {
                        TinyDIP::double_image::write_to_csv(output_filepath.string().c_str(), std::forward<ImageType>(img));
                    }
                    else
                    {
                        TinyDIP::double_image::write(base_path.string().c_str(), std::forward<ImageType>(img));
                    }
                }
                else if constexpr (std::is_same_v<std::decay_t<ImageType>, TinyDIP::Image<TinyDIP::RGB>>)
                {
                    if (ext == ".ppm")
                    {
                        TinyDIP::pnm::write(std::forward<ImageType>(img), output_filepath);
                    }
                    else
                    {
                        TinyDIP::bmp_write(base_path.string().c_str(), std::forward<ImageType>(img));
                    }
                }
                else if constexpr (std::is_same_v<std::decay_t<ImageType>, TinyDIP::Image<TinyDIP::HSV>>)
                {
                    TinyDIP::hsv_write(base_path.string().c_str(), std::forward<ImageType>(img));
                }
                else
                {
                    throw std::invalid_argument("Direct file writing is not explicitly implemented for this abstract/complex data type.");
                }
            }
        }
    };
};

//  dispatch_data_operation template function implementation
//  Generic helper to dynamically load and dispatch data (from memory or disk) to a processor lambda
template <
    typename CheckingTypes = master_image_types,
    typename WorkspaceT,
    typename ProcessorFun,
    typename ImageLoaderFun
>
requires (TinyDIP::is_tuple<CheckingTypes>::value &&
          std::same_as<std::remove_cvref_t<WorkspaceT>, Workspace> &&
          is_loader_and_processor_for_std_tuple<CheckingTypes, ImageLoaderFun, WorkspaceT, ProcessorFun>::value)
constexpr bool dispatch_data_operation(
    const std::string_view input_arg,
    WorkspaceT& workspace,
    ImageLoaderFun&& image_loader,
    ProcessorFun&& processor)
{
    if (input_arg.starts_with('$'))
    {
        const std::string_view var_name = input_arg.substr(1);

        auto try_process = [&]<typename T>() -> bool
        {
            if (workspace.template retrieve<T>(var_name))
            {
                processor(image_loader.template operator()<T>(input_arg, workspace));
                return true;
            }
            return false;
        };

        return match_any_type<CheckingTypes>(try_process);
    }
    else
    {
        const std::string_view clean_arg = sanitize_string_view(input_arg);
        const std::filesystem::path input_path = std::string(clean_arg);
        const std::string ext = get_lowercase_extension(input_path);

        if (ext == ".dbmp" || ext == ".csv")
        {
            if constexpr (TinyDIP::check_tuple_element_type<TinyDIP::Image<double>, CheckingTypes>::value)
            {
                processor(image_loader.template operator()<TinyDIP::Image<double>>(clean_arg, workspace));
                return true;
            }
            return false;
        }
        else if (ext == ".hsv")
        {
            if constexpr (TinyDIP::check_tuple_element_type<TinyDIP::Image<TinyDIP::HSV>, CheckingTypes>::value)
            {
                processor(image_loader.template operator()<TinyDIP::Image<TinyDIP::HSV>>(clean_arg, workspace));
                return true;
            }
            return false;
        }
        else
        {
            if constexpr (TinyDIP::check_tuple_element_type<TinyDIP::Image<TinyDIP::RGB>, CheckingTypes>::value)
            {
                processor(image_loader.template operator()<TinyDIP::Image<TinyDIP::RGB>>(clean_arg, workspace));
                return true;
            }
            return false;
        }
    }
}

template <typename OStreamT = std::ostream>
requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
[[nodiscard]] constexpr std::optional<std::string_view> require_workspace_var_name(
    OStreamT& os,
    const std::string_view raw_arg,
    const std::string_view error_msg = "Error: Output must be a memory variable starting with '$'.\n")
{
    const std::string_view clean_arg = sanitize_string_view(raw_arg);
    if (!clean_arg.starts_with('$') || clean_arg.size() <= 1)
    {
        os << error_msg;
        return std::nullopt;
    }
    return clean_arg.substr(1);
}

template <std::semiregular TargetT, typename ConvertibleTypes = core_numeric_types>
requires TinyDIP::is_tuple<ConvertibleTypes>::value
[[nodiscard]] TargetT resolve_workspace_or_parsed_arg(
    const std::string_view raw_arg,
    const Workspace& workspace)
{
    const std::string_view clean_arg = sanitize_string_view(raw_arg);
    if (clean_arg.starts_with('$'))
    {
        const std::string_view var_name = clean_arg.substr(1);
        if (const auto* exact_ptr = workspace.retrieve<TargetT>(var_name))
        {
            return *exact_ptr;
        }

        TargetT converted_val{};
        const bool matched = match_any_type<ConvertibleTypes>(
            [&]<typename SourceT>() -> bool
            {
                if constexpr (std::convertible_to<SourceT, TargetT>)
                {
                    if (const auto* ptr = workspace.retrieve<SourceT>(var_name))
                    {
                        converted_val = static_cast<TargetT>(*ptr);
                        return true;
                    }
                }
                return false;
            }
        );

        if (matched)
        {
            return converted_val;
        }

        throw std::invalid_argument(
            std::string("Memory variable '") + std::string(clean_arg) +
            "' not found or incompatible with target type [" +
            std::string(get_type_name<TargetT>()) + "]."
        );
    }

    return parse_arg<TargetT>(clean_arg);
}

template <typename OStreamT = std::ostream>
requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
constexpr void print_policy_banner(
    OStreamT& os,
    const std::string_view message_without_newline,
    const std::string_view policy_str)
{
    os << message_without_newline;
    if (!std::ranges::empty(policy_str))
    {
        os << " (Policy: " << policy_str << ")";
    }
    os << "...\n";
}

//  CommandHandler type alias definition
//  Modern C++ Standard Function signature for highly robust, state-injected execution
using CommandHandler = std::function<void(Workspace&, std::span<const std::string_view>, std::ostream&)>;

//  IOSchema struct implementation
//  Schema defining implicit argument positions for the pipeline engine to auto-inject memory variables
struct IOSchema
{
    int in_idx = -1;
    int out_idx = -1;
};

//  Define human-readable pipeline schema routing constants globally
constexpr auto DirectGeneratorSchema = IOSchema{ -1, 0 };
constexpr auto GeneratorSchema = IOSchema{ -1, 1 };
constexpr auto TerminatorSchema = IOSchema{ 0, -1 };
constexpr auto TransformerSchema = IOSchema{ 0, 1 };
constexpr auto CombinerSchema = IOSchema{ 0, 2 };
constexpr auto IndependentSchema = IOSchema{ -1, -1 };

//  CommandRegistry class implementation
class CommandRegistry
{
public:
    struct CommandInfo
    {
        std::string description;
        IOSchema schema;
        CommandHandler handler;
    };

private:
    std::multimap<std::string, CommandInfo> commands;

    [[nodiscard]] const CommandInfo* find_first_command_info(const std::string_view command_name) const
    {
        const auto range = commands.equal_range(std::string(command_name));
        return (range.first != range.second) ? &(range.first->second) : nullptr;
    }

public:
    void register_command(const std::string_view name, const std::string_view description, const IOSchema schema, CommandHandler handler)
    {
        commands.emplace(std::string(name), CommandInfo{std::string(description), schema, std::move(handler)});
    }

    //  Fallback for commands without pipeline routing specifications
    void register_command(const std::string_view name, const std::string_view description, CommandHandler handler)
    {
        commands.emplace(std::string(name), CommandInfo{std::string(description), IOSchema{-1, -1}, std::move(handler)});
    }

    std::optional<IOSchema> get_schema(const std::string_view command_name) const
    {
        auto range = commands.equal_range(std::string(command_name));

        if (range.first != range.second)
        {
            return range.first->second.schema;
        }
        return std::nullopt;
    }

    template <typename OStreamT = std::ostream>
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    void list_commands(OStreamT& os = std::cout) const
    {
        os << "Available Commands:\n";
        for (const auto &[name, info] : TinyDIP::to_map(commands))
        {
            os << "  " << std::left << std::setw(15) << name << " : " << info.description << "\n";
        }
        os << "\nUsage: ./tinydip <command> [args...]\n";
        os << "Tip: Use '$name' to read/write from in-memory variables.\n";
        os << "Tip: Chain commands with '|' pipelines. (e.g. read file.bmp | bicubic_resize 512 512 | $out)\n";
    }

    void execute(Workspace& workspace, const std::string& command_name, std::span<const std::string_view> args, std::ostream& os = std::cout) const
    {
        auto range = commands.equal_range(command_name);
        
        if (range.first == range.second)
        {
            os << "Unknown command: " << command_name << "\n";
            list_commands(os); 
            return;
        }

        bool handled = false;
        for (auto it = range.first; it != range.second; ++it)
        {
            try
            {
                it->second.handler(workspace, args, os);
                handled = true;
                break;
            }
            catch (const std::invalid_argument& e)
            {
                os << "  [Chain] Handler skipped: " << e.what() << " - Trying next...\n";
            }
            catch (const std::exception& e)
            {
                os << "Error executing command '" << command_name << "': " << e.what() << "\n";
                break; 
            }
        }

        if (!handled)
        {
            os << "Error: All handlers in the chain failed or rejected command '" << command_name << "'.\n";
        }
    }
};

// ------------------------------------------------------------------------------------
//  Peephole Optimization Engine (Lazy Evaluation AST)
// ------------------------------------------------------------------------------------

//  QueuedCommand struct implementation
struct QueuedCommand
{
    std::string name;
    std::vector<std::string> args;
};

//  PeepholeOptimizer template class implementation
template <std::ranges::input_range RangeT>
requires std::same_as<std::remove_cvref_t<std::ranges::range_value_t<RangeT>>, QueuedCommand>
class PeepholeOptimizer
{
public:
    using CommandT = std::remove_cvref_t<std::ranges::range_value_t<RangeT>>;

    template <typename OStreamT = std::ostream>
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    static void optimize(RangeT& pipeline, const CommandRegistry& registry, OStreamT& os)
    {
        if (std::ranges::empty(pipeline))
        {
            return;
        }

        bool changed = true;
        while (changed)
        {
            changed = false;
            RangeT optimized_pipeline;
            
            if constexpr (std::ranges::sized_range<RangeT> && requires { optimized_pipeline.reserve(1); })
            {
                optimized_pipeline.reserve(std::ranges::size(pipeline));
            }

            auto it = std::ranges::begin(pipeline);
            const auto end = std::ranges::end(pipeline);

            std::optional<CommandT> pending_cmd;

            auto push_to_optimized = [&](CommandT&& cmd)
            {
                if constexpr (requires { optimized_pipeline.emplace_back(std::move(cmd)); })
                {
                    optimized_pipeline.emplace_back(std::move(cmd));
                }
                else if constexpr (requires { optimized_pipeline.push_back(std::move(cmd)); })
                {
                    optimized_pipeline.push_back(std::move(cmd));
                }
                else
                {
                    optimized_pipeline.insert(std::ranges::end(optimized_pipeline), std::move(cmd));
                }
            };
            
            // Dynamically evaluate schemas at runtime to find inputs and outputs for ANY registered command
            auto get_io = [&](const CommandT& c) -> std::pair<std::string, std::string>
            {
                if (c.name == "copy" && std::ranges::size(c.args) >= 2)
                {
                    auto arg_it = std::ranges::begin(c.args);
                    const std::string first_arg(*arg_it);
                    ++arg_it;
                    const std::string second_arg(*arg_it);
                    return {first_arg, second_arg};
                }

                const auto schema_opt = registry.get_schema(c.name);
                if (schema_opt && (schema_opt->in_idx != -1 || schema_opt->out_idx != -1))
                {
                    const std::string_view in_sv = get_logical_non_policy_arg(c.args, schema_opt->in_idx);
                    const std::string_view out_sv = get_logical_non_policy_arg(c.args, schema_opt->out_idx);
                    if ((schema_opt->in_idx == -1 || !in_sv.empty()) &&
                        (schema_opt->out_idx == -1 || !out_sv.empty()))
                    {
                        return {std::string(in_sv), std::string(out_sv)};
                    }
                }
                return {"", ""};
            };

            auto update_in = [&](CommandT& c, const std::string_view new_in) -> bool
            {
                if (c.name == "copy" && std::ranges::size(c.args) >= 2)
                {
                    *std::ranges::begin(c.args) = new_in;
                    return true;
                }
                const auto schema_opt = registry.get_schema(c.name);
                return schema_opt && set_logical_non_policy_arg(c.args, schema_opt->in_idx, new_in);
            };

            auto update_out = [&](CommandT& c, const std::string_view new_out) -> bool
            {
                if (c.name == "copy" && std::ranges::size(c.args) >= 2)
                {
                    auto arg_it = std::ranges::begin(c.args);
                    ++arg_it;
                    *arg_it = new_out;
                    return true;
                }
                const auto schema_opt = registry.get_schema(c.name);
                return schema_opt && set_logical_non_policy_arg(c.args, schema_opt->out_idx, new_out);
            };

            while (it != end || pending_cmd.has_value())
            {
                CommandT cmd1;
                if (pending_cmd.has_value())
                {
                    cmd1 = std::move(pending_cmd.value());
                    pending_cmd.reset();
                }
                else
                {
                    cmd1 = std::move(*it);
                    ++it;
                }

                // 1. Identify Redundant Scalar Math (Multiply by 1.0)
                if (cmd1.name == "multiply" && std::ranges::size(cmd1.args) >= 3)
                {
                    const std::string_view factor = get_logical_non_policy_arg(cmd1.args, 2);
                    double factor_val = 0.0;
                    if (try_parse_exact_arithmetic(factor, factor_val) && factor_val == 1.0)
                    {
                        auto [cmd1_in, cmd1_out] = get_io(cmd1);
                        if (!cmd1_in.empty() && !cmd1_out.empty())
                        {
                            os << "  [Peephole Optimizer] Detected Identity operation: 'multiply' by 1.0.\n";
                            os << "  [Peephole Optimizer] Downgrading to zero-overhead 'copy'.\n";
                            
                            CommandT copy_cmd;
                            copy_cmd.name = "copy";
                            copy_cmd.args = {cmd1_in, cmd1_out};
                            cmd1 = std::move(copy_cmd);
                            changed = true;
                        }
                    }
                }

                // Try to fetch cmd2 to check pairs
                if (!pending_cmd.has_value() && it != end)
                {
                    CommandT cmd2 = std::move(*it);
                    ++it;

                    auto [cmd1_in, cmd1_out] = get_io(cmd1);
                    auto [cmd2_in, cmd2_out] = get_io(cmd2);

                    if (!cmd1_out.empty() && cmd1_out == cmd2_in)
                    {
                        // A. Inverses
                        if ((cmd1.name == "dct2" && cmd2.name == "idct2") ||
                            (cmd1.name == "idct2" && cmd2.name == "dct2") ||
                            (cmd1.name == "dct3" && cmd2.name == "idct3") ||
                            (cmd1.name == "idct3" && cmd2.name == "dct3"))
                        {
                            os << "  [Peephole Optimizer] Detected redundant inverse chain: '" << cmd1.name << "' -> '" << cmd2.name << "'.\n";
                            os << "  [Peephole Optimizer] Collapsing chain into zero-overhead 'copy' (" << cmd1_in << " -> " << cmd2_out << ").\n";
                            
                            CommandT copy_cmd;
                            copy_cmd.name = "copy";
                            copy_cmd.args = {cmd1_in, cmd2_out};
                            push_to_optimized(std::move(copy_cmd));
                            changed = true;
                            continue;
                        }

                        // B. Forward Copy Propagation
                        if (cmd1.name == "copy" && cmd1_out.find("$__pipe_") == 0)
                        {
                            if (update_in(cmd2, cmd1_in))
                            {
                                os << "  [Peephole Optimizer] Forwarding 'copy' input natively.\n";
                                pending_cmd = std::move(cmd2);
                                changed = true;
                                continue;
                            }
                        }

                        // C. Backward Copy Propagation
                        if (cmd2.name == "copy" && cmd2_in.find("$__pipe_") == 0)
                        {
                            if (update_out(cmd1, cmd2_out))
                            {
                                os << "  [Peephole Optimizer] Collapsing trailing 'copy' natively.\n";
                                pending_cmd = std::move(cmd1);
                                changed = true;
                                continue;
                            }
                        }
                    }

                    // No match -> keep cmd2 for next pass
                    pending_cmd = std::move(cmd2);
                }

                // Push cmd1 if it didn't merge
                push_to_optimized(std::move(cmd1));
            }

            pipeline = std::move(optimized_pipeline);
        }
    }
};

//  supports_standard_execution_policies concept definition
//  Concept to rigorously enforce that a polymorphic lambda supports all C++ standard execution policies
template <typename FunT>
concept supports_standard_execution_policies = 
    std::invocable<FunT, decltype(std::execution::seq)> &&
    std::invocable<FunT, decltype(std::execution::par)> &&
    std::invocable<FunT, decltype(std::execution::par_unseq)> &&
    std::invocable<FunT, decltype(std::execution::unseq)>;

//  dispatch_policy_string template function implementation
//  Helper to dispatch execution policy string to std::execution policies
template <
    supports_standard_execution_policies PolicyFun,
    std::invocable DefaultFun,
    typename OStreamT = std::ostream
>
requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
constexpr std::any dispatch_policy_string(
    const std::string_view policy_str,
    PolicyFun&& policy_fun,
    DefaultFun&& default_fun,
    OStreamT& os)
{
    if (policy_str == "par")
    {
        return std::forward<PolicyFun>(policy_fun)(std::execution::par);
    }
    else if (policy_str == "par_unseq")
    {
        return std::forward<PolicyFun>(policy_fun)(std::execution::par_unseq);
    }
    else if (policy_str == "unseq")
    {
        return std::forward<PolicyFun>(policy_fun)(std::execution::unseq);
    }
    else if (policy_str == "seq")
    {
        return std::forward<PolicyFun>(policy_fun)(std::execution::seq);
    }
    else
    {
        if (!std::ranges::empty(policy_str))
        {
            os << "Warning: Unknown execution policy '" << policy_str << "'. Falling back to default.\n";
        }
        return std::forward<DefaultFun>(default_fun)();
    }
}

//  dispatch_callable_with_policy template function implementation
//  Invokes `callable(exec_policy, args...)` when supported, falling back cleanly to `callable(args...)`
template <typename OStreamT = std::ostream, typename Callable, typename... CallArgs>
requires (std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream> &&
          (!std::invocable<Callable&, CallArgs&...> ||
           std::constructible_from<std::any, std::invoke_result_t<Callable&, CallArgs&...>>))
constexpr std::any dispatch_callable_with_policy(
    const std::string_view policy_str,
    OStreamT& os,
    const std::string_view unsupported_error_msg,
    Callable&& callable,
    CallArgs&&... call_args)
{
    auto exec_default = [&]() -> std::any
    {
        if constexpr (std::invocable<Callable&, CallArgs&...>)
        {
            return std::invoke(callable, call_args...);
        }
        else
        {
            throw std::invalid_argument(std::string(unsupported_error_msg));
            return std::any{};
        }
    };

    auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
        requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
    {
        if constexpr (std::invocable<Callable&, ExecPolicy, CallArgs&...>)
        {
            return std::invoke(callable, std::forward<ExecPolicy>(exec_policy), call_args...);
        }
        else
        {
            if (!std::ranges::empty(policy_str))
            {
                os << "Warning: Execution policy requested but not supported for this image type/operation. Falling back to default.\n";
            }
            return exec_default();
        }
    };

    return dispatch_policy_string(policy_str, exec_policy, exec_default, os);
}

//  execute_unary_data_op_with / execute_unary_data_op template function implementations
//  Shared unary dispatcher across Image, Histogram, nested input_range (via recursive_transform), and scalar types.
//  Supports both stateless `Op` structs (`execute_unary_data_op<Op>`) and stateful `op` instances (`execute_unary_data_op_with(op, ...)`).
template <
    bool AllowScalarFallback = true,
    typename OpInstance,
    typename DataT,
    typename OStreamT = std::ostream
>
requires (std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream> &&
          std::is_object_v<OpInstance> &&
          (!std::is_void_v<std::remove_cvref_t<DataT>>))
constexpr std::any execute_unary_data_op_with(
    const OpInstance& op,
    DataT&& data,
    const std::string_view policy_str,
    OStreamT& os,
    const std::string_view op_label)
{
    using DecayedDataT = std::remove_cvref_t<DataT>;

    auto invoke_leaf = [&op, op_label]<typename ElemT>(ElemT&& element)
    {
        using DepOpT = std::conditional_t<false, ElemT, OpInstance>;
        if constexpr (requires(const DepOpT& dep_op, ElemT&& elem) { dep_op.apply_leaf(std::forward<ElemT>(elem)); })
        {
            return static_cast<const DepOpT&>(op).apply_leaf(std::forward<ElemT>(element));
        }
        else if constexpr (requires(const DepOpT& dep_op, ElemT&& elem) { dep_op.apply(std::forward<ElemT>(elem)); })
        {
            return static_cast<const DepOpT&>(op).apply(std::forward<ElemT>(element));
        }
        else
        {
            throw std::invalid_argument(
                std::string("Input container element type does not support ") + std::string(op_label) + "."
            );
            using RetT = std::remove_cvref_t<ElemT>;
            return RetT{};
        }
    };

    auto exec_default = [&]() -> std::any
    {
        if constexpr (TinyDIP::is_Image<DecayedDataT>::value || TinyDIP::is_Histogram<DecayedDataT>::value)
        {
            if constexpr (requires(const OpInstance& o, DataT&& d) { o.apply(std::forward<DataT>(d)); })
            {
                return op.apply(std::forward<DataT>(data));
            }
            else
            {
                constexpr std::string_view kind = TinyDIP::is_Image<DecayedDataT>::value ? "image" : "histogram";
                throw std::invalid_argument(
                    std::string("Input ") + std::string(kind) + " type does not support " + std::string(op_label) + "."
                );
            }
        }
        else if constexpr (std::ranges::input_range<DecayedDataT>)
        {
            if constexpr (AllowScalarFallback ||
                          requires(const OpInstance& o, DataT& d) { o.apply_leaf(*std::ranges::begin(d)); } ||
                          requires(const OpInstance& o, DataT& d) { o.apply(*std::ranges::begin(d)); })
            {
                return TinyDIP::recursive_transform<TinyDIP::recursive_depth<DecayedDataT>()>(
                    invoke_leaf,
                    std::forward<DataT>(data)
                );
            }
            else
            {
                throw std::invalid_argument(
                    std::string("Input container type does not support ") + std::string(op_label) + "."
                );
            }
        }
        else if constexpr (AllowScalarFallback)
        {
            if constexpr (requires(const OpInstance& o, DataT&& d) { o.apply(std::forward<DataT>(d)); })
            {
                return op.apply(std::forward<DataT>(data));
            }
            else if constexpr (requires(const OpInstance& o, DataT&& d) { o.apply_leaf(std::forward<DataT>(d)); })
            {
                return op.apply_leaf(std::forward<DataT>(data));
            }
            else
            {
                throw std::invalid_argument(
                    std::string("Input data type does not support ") + std::string(op_label) + "."
                );
            }
        }
        else
        {
            throw std::invalid_argument(
                std::string("Input data type does not support ") + std::string(op_label) + "."
            );
        }
        return std::any{};
    };

    auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
        requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
    {
        auto fallback_with_warning = [&](const std::string_view kind_label) -> std::any
        {
            if (!std::ranges::empty(policy_str))
            {
                os << "Warning: Execution policy requested but not supported for this " << kind_label << "/operation. Falling back to default.\n";
            }
            return exec_default();
        };

        if constexpr (TinyDIP::is_Image<DecayedDataT>::value || TinyDIP::is_Histogram<DecayedDataT>::value)
        {
            if constexpr (requires(const OpInstance& o, ExecPolicy&& p, DataT&& d) { o.apply(std::forward<ExecPolicy>(p), std::forward<DataT>(d)); })
            {
                return op.apply(std::forward<ExecPolicy>(exec_policy), std::forward<DataT>(data));
            }
            else
            {
                constexpr std::string_view kind = TinyDIP::is_Image<DecayedDataT>::value ? "image type" : "histogram type";
                return fallback_with_warning(kind);
            }
        }
        else if constexpr (std::ranges::input_range<DecayedDataT>)
        {
            if constexpr (AllowScalarFallback ||
                          requires(const OpInstance& o, DataT& d) { o.apply_leaf(*std::ranges::begin(d)); } ||
                          requires(const OpInstance& o, DataT& d) { o.apply(*std::ranges::begin(d)); })
            {
                return TinyDIP::recursive_transform<TinyDIP::recursive_depth<DecayedDataT>()>(
                    std::forward<ExecPolicy>(exec_policy),
                    invoke_leaf,
                    std::forward<DataT>(data)
                );
            }
            else
            {
                return fallback_with_warning("data type");
            }
        }
        else if constexpr (AllowScalarFallback && requires(const OpInstance& o, ExecPolicy&& p, DataT&& d) { o.apply(std::forward<ExecPolicy>(p), std::forward<DataT>(d)); })
        {
            return op.apply(std::forward<ExecPolicy>(exec_policy), std::forward<DataT>(data));
        }
        else
        {
            return fallback_with_warning("data type");
        }
    };

    return dispatch_policy_string(policy_str, exec_policy, exec_default, os);
}

template <
    typename Op,
    bool AllowScalarFallback = true,
    typename DataT,
    typename OStreamT = std::ostream
>
requires (std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream> &&
          std::default_initializable<Op> &&
          (!std::is_void_v<std::remove_cvref_t<DataT>>))
constexpr std::any execute_unary_data_op(
    DataT&& data,
    const std::string_view policy_str,
    OStreamT& os,
    const std::string_view op_label)
{
    return execute_unary_data_op_with<AllowScalarFallback>(
        Op{},
        std::forward<DataT>(data),
        policy_str,
        os,
        op_label
    );
}

//  store_or_print_scalar_any template function implementation
//  Shared scalar result handler for MetaScalarHandler and distance commands
template <typename OStreamT = std::ostream>
requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
void store_or_print_scalar_any(
    std::any& scalar_result_any,
    const std::string_view output_arg,
    const std::string_view op_name,
    const std::string_view capitalized_op_name,
    Workspace& workspace,
    OStreamT& os)
{
    if (!scalar_result_any.has_value())
    {
        return;
    }

    auto handle_result = [&]<typename ScalarT>() -> bool
    {
        if (scalar_result_any.type() == typeid(ScalarT))
        {
            auto& scalar_result = std::any_cast<ScalarT&>(scalar_result_any);
            if (!std::ranges::empty(output_arg))
            {
                if (output_arg.starts_with('$'))
                {
                    workspace.store(output_arg.substr(1), scalar_result);
                    os << "Saved " << op_name << " result to " << output_arg << "\n";
                }
                else
                {
                    os << "Error: Output must be a memory variable starting with '$'.\n";
                }
            }
            else
            {
                if constexpr (is_sequence_container_v<ScalarT>)
                {
                    os << capitalized_op_name << " result: ";
                    print_sequence_braced(os, scalar_result);
                    os << "\n";
                }
                else if constexpr (requires { os << scalar_result; })
                {
                    os << capitalized_op_name << " result: " << promote_byte_for_print(scalar_result) << "\n";
                }
                else
                {
                    os << capitalized_op_name << " result evaluated successfully (Non-printable complex type).\n";
                }
            }
            return true;
        }
        return false;
    };

    auto handle_nested_result = [&]<typename NestedT>() -> bool
    {
        if (scalar_result_any.type() == typeid(NestedT))
        {
            auto& nested_result = std::any_cast<NestedT&>(scalar_result_any);
            if (!std::ranges::empty(output_arg))
            {
                if (output_arg.starts_with('$'))
                {
                    workspace.store(output_arg.substr(1), nested_result);
                    os << "Saved " << op_name << " result to " << output_arg << "\n";
                }
                else
                {
                    os << "Error: Output must be a memory variable starting with '$'.\n";
                }
            }
            else
            {
                os << capitalized_op_name << " result: ";
                print_nested_scalar_braced(os, nested_result);
                os << "\n";
            }
            return true;
        }
        return false;
    };

    if (!match_any_type<master_scalar_types>(handle_result) &&
        !match_any_type<master_nested_scalar_container_types>(handle_nested_result))
    {
        os << "Error: Output type from processor is unknown or unsupported. Type Name: ["
           << scalar_result_any.type().name() << "]\n";
    }
}

//  --------------------------------------------------------------------------
//  Workspace Memory Operation Handlers
//  --------------------------------------------------------------------------

//  MetaScalarHandler template struct implementation
//  Generic Meta Handler strictly refactoring scalar reduction commands like max, min, and sum
template <
    std::size_t MinArgs,
    typename SetupFun,
    typename ArgsContainer = std::vector<std::string_view>,
    typename CheckingTypes = master_data_types
>
requires(std::invocable<SetupFun, const ArgsContainer&, const std::string_view, std::ostream&>)
struct MetaScalarHandler
{
    std::string_view command_name_or_usage_;
    std::string_view op_name_;
    std::string_view capitalized_op_name_;
    SetupFun setup_fun_;

    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename ImageLoaderFun = MetaImageIO::Loader,
        typename OStreamT = std::ostream
    >
    requires(is_loader_for_std_tuple<CheckingTypes, ImageLoaderFun>::value &&
             std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream> &&
             std::invocable<SetupFun, const ArgsContainer&, const std::string_view, OStreamT&>)
    constexpr void operator()(Workspace& workspace, const RangeT& args, OStreamT& os = std::cout, ImageLoaderFun&& image_loader_fun = ImageLoaderFun{}) const
    {
        const std::string_view policy_str = extract_policy_string(args);
        const ArgsContainer filtered_args = args_filter<ArgsContainer>(args);

        if (std::ranges::size(filtered_args) < MinArgs)
        {
            print_command_usage(os, command_name_or_usage_);
            return;
        }

        auto arg_it = std::ranges::begin(filtered_args);
        const std::string_view input_arg(*arg_it);
        std::string_view output_arg = "";
        ++arg_it;
        if (arg_it != std::ranges::end(filtered_args))
        {
            output_arg = std::string_view(*arg_it);
        }

        std::optional<std::any> final_result_opt;

        // Polymorphic lambda to cleanly execute the algorithm dynamically independent of data type
        auto process_scalar = [&]<typename DataT>(DataT&& input_data)
        {
            auto core_processor = setup_fun_(filtered_args, policy_str, os);
            final_result_opt = core_processor(std::forward<DataT>(input_data));
        };

        if (!dispatch_data_operation<CheckingTypes>(input_arg, workspace, image_loader_fun, process_scalar))
        {
            os << "Error: Memory variable not found or unsupported type.\n";
            return;
        }

        if (final_result_opt.has_value())
        {
            std::any scalar_result_any = std::move(*final_result_opt);
            store_or_print_scalar_any(
                scalar_result_any,
                output_arg,
                op_name_,
                capitalized_op_name_,
                workspace,
                os
            );
        }
    }
};

//  make_meta_scalar_handler template function implementation
template <std::size_t MinArgs, typename CheckingTypes = master_data_types, typename SetupFun, typename ArgsContainer = std::vector<std::string_view>>
constexpr auto make_meta_scalar_handler(std::string_view command_name_or_usage, std::string_view op_name, std::string_view capitalized_op_name, SetupFun&& setup)
{
    return MetaScalarHandler<MinArgs, std::remove_cvref_t<SetupFun>, ArgsContainer, CheckingTypes>{
        command_name_or_usage, op_name, capitalized_op_name, std::forward<SetupFun>(setup)
    };
}

template <typename TupleT, typename SaverFun>
struct is_saver_for_std_tuple : std::false_type {};

template <typename... OutTs, typename SaverFun>
struct is_saver_for_std_tuple<std::tuple<OutTs...>, SaverFun>
    : std::bool_constant<(std::invocable<SaverFun&, const std::string_view, Workspace&, OutTs&&> && ...)> {};

template <
    typename OutputCheckingTypes,
    typename OStreamT = std::ostream,
    typename ImageSaverFun = MetaImageIO::Saver
>
requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
constexpr void save_or_report_data_any(
    std::any& output_any,
    const std::string_view output_arg,
    Workspace& workspace,
    OStreamT& os,
    ImageSaverFun&& image_saver_fun = ImageSaverFun{})
{
    auto try_save_output = [&]<typename OutT>() -> bool
    {
        if (output_any.type() == typeid(OutT))
        {
            image_saver_fun(output_arg, workspace, std::move(std::any_cast<OutT&>(output_any)));
            os << "Saved to " << output_arg << "\n";
            return true;
        }
        return false;
    };

    if (!match_any_type<OutputCheckingTypes>(try_save_output))
    {
        os << "Error: Output type from processor is unknown or unsupported. Type Name: ["
           << output_any.type().name() << "]\n";
    }
}

//  MetaTransformHandler template struct implementation
//  Generic Meta Handler strictly refactoring transform commands like abs, bicubic_resize, dct2, dct3, idct2, and lanczos_resample
template <
    std::size_t MinArgs,
    typename SetupFun,
    typename ArgsContainer = std::vector<std::string_view>,
    typename CheckingTypes = master_image_types,
    typename OutputCheckingTypes = CheckingTypes
>
requires (TinyDIP::is_tuple<CheckingTypes>::value &&
          TinyDIP::is_tuple<OutputCheckingTypes>::value &&
          string_token_range<ArgsContainer> &&
          std::ranges::sized_range<ArgsContainer> &&
          std::default_initializable<ArgsContainer> &&
          std::invocable<SetupFun, const ArgsContainer&, const std::string_view, std::ostream&>)
struct MetaTransformHandler
{
    std::string_view command_name_or_usage_;
    SetupFun setup_fun_;

    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename ImageLoaderFun = MetaImageIO::Loader,
        typename ImageSaverFun = MetaImageIO::Saver,
        typename OStreamT = std::ostream
    >
    requires(is_loader_for_std_tuple<CheckingTypes, ImageLoaderFun>::value &&
             is_saver_for_std_tuple<OutputCheckingTypes, ImageSaverFun>::value &&
             std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream> &&
             std::invocable<SetupFun, const ArgsContainer&, const std::string_view, OStreamT&>)
    constexpr void operator()(Workspace& workspace, const RangeT& args, OStreamT& os = std::cout, ImageLoaderFun&& image_loader_fun = ImageLoaderFun{}, ImageSaverFun&& image_saver_fun = ImageSaverFun{}) const
    {
        const std::string_view policy_str = extract_policy_string(args);
        const ArgsContainer filtered_args = args_filter<ArgsContainer>(args);

        if (std::ranges::size(filtered_args) < MinArgs)
        {
            print_command_usage(os, command_name_or_usage_);
            return;
        }

        auto arg_it = std::ranges::begin(filtered_args);
        const std::string_view input_arg(*arg_it);
        ++arg_it;
        const std::string_view output_arg(*arg_it);

        std::optional<std::any> final_result_opt{};

        auto process_wrapper = [&]<typename ImageType>(ImageType&& input_img)
        {
            // Invoke setup_fun_ only after input type is matched so skipped chain handlers do not print premature logs
            auto core_processor = setup_fun_(filtered_args, policy_str, os);
            final_result_opt = core_processor(std::forward<ImageType>(input_img));
        };

        if (!dispatch_data_operation<CheckingTypes>(input_arg, workspace, image_loader_fun, process_wrapper))
        {
            throw std::invalid_argument(
                std::string("Input '") + std::string(input_arg) +
                "' is not handled by this type slice or variable not found."
            );
        }

        if (final_result_opt.has_value())
        {
            std::any output_any = std::move(*final_result_opt);
            save_or_report_data_any<OutputCheckingTypes>(output_any, output_arg, workspace, os, image_saver_fun);
        }
    }
};


//  make_meta_transform_handler template function implementation
template <
    std::size_t MinArgs,
    typename CheckingTypes = master_image_types,
    typename OutputCheckingTypes = CheckingTypes,
    typename SetupFun,
    typename ArgsContainer = std::vector<std::string_view>
>
requires(std::invocable<SetupFun, ArgsContainer, const std::string_view, std::ostream&>)
constexpr auto make_meta_transform_handler(std::string_view command_name_or_usage, SetupFun&& setup)
{
    return MetaTransformHandler<MinArgs, std::remove_cvref_t<SetupFun>, ArgsContainer, CheckingTypes, OutputCheckingTypes>{
        command_name_or_usage, std::forward<SetupFun>(setup)
    };
}

template <
    typename Op,
    bool AllowScalarFallback = true,
    typename CheckingTypes = master_data_types,
    typename OutputCheckingTypes = CheckingTypes,
    string_token_range RangeT = std::span<const std::string_view>,
    typename OStreamT = std::ostream
>
requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
constexpr void execute_unary_transform_command(
    Workspace& workspace,
    const RangeT& args,
    OStreamT& os,
    const std::string_view command_name,
    const std::string_view op_label,
    const std::string_view action_prefix,
    const std::string_view action_suffix = "")
{
    auto transform_handler = make_meta_transform_handler<2, CheckingTypes, OutputCheckingTypes>(
        command_name,
        [op_label, action_prefix, action_suffix]<typename StreamT = std::ostream>(
            const auto& filtered_args,
            const std::string_view policy_str,
            StreamT& os_inner)
        requires(std::derived_from<std::remove_cvref_t<StreamT>, std::ostream>)
        {
            os_inner << action_prefix << filtered_args[0] << action_suffix;
            if (!std::ranges::empty(policy_str))
            {
                os_inner << " (Policy: " << policy_str << ")";
            }
            os_inner << "...\n";

            return [policy_str, op_label, &os_inner]<typename DataT>(DataT&& data) -> std::any
            {
                return execute_unary_data_op<Op, AllowScalarFallback>(
                    std::forward<DataT>(data),
                    policy_str,
                    os_inner,
                    op_label
                );
            };
        }
    );

    transform_handler(workspace, args, os);
}

namespace handlers
{

    //  add template function implementation
    template <
        std::ranges::input_range RangeT,
        typename ImageLoaderFun = MetaImageIO::Loader,
        typename ImageSaverFun = MetaImageIO::Saver
    >
    requires ((std::same_as<std::remove_cvref_t<std::ranges::range_value_t<RangeT>>, std::string_view> or
               std::same_as<std::remove_cvref_t<std::ranges::range_value_t<RangeT>>, std::string> or
               std::convertible_to<std::ranges::range_value_t<RangeT>, std::string_view> or
               std::convertible_to<std::ranges::range_value_t<RangeT>, std::string>) and
              std::invocable<ImageLoaderFun, const std::string_view, Workspace&> &&
              std::invocable<ImageSaverFun, const std::string_view, Workspace&, TinyDIP::Image<TinyDIP::RGB>&&> &&
              std::invocable<ImageSaverFun, const std::string_view, Workspace&, TinyDIP::Image<double>&&> &&
              std::invocable<ImageSaverFun, const std::string_view, Workspace&, TinyDIP::Image<TinyDIP::HSV>&&>)
    constexpr void add(
        Workspace& workspace,
        const RangeT& args,
        std::ostream& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{},
        ImageSaverFun&& image_saver_fun = ImageSaverFun{})
    {
        const std::string_view policy_str = extract_policy_string(args);
        const auto filtered_args = args_filter(args);

        if (std::ranges::size(filtered_args) < 3)
        {
            os << "Usage: add [execution_policy] <input1_data | $var> <input2_data | $var> <output_var | $var>\n";
            return;
        }

        const std::string_view input1_arg = filtered_args[0];
        const std::string_view input2_arg = filtered_args[1];
        const std::string_view output_arg = filtered_args[2];

        os << "Adding " << input2_arg << " to " << input1_arg;
        if (!std::ranges::empty(policy_str))
        {
            os << " (Policy: " << policy_str << ")";
        }
        os << "...\n";

        auto process_input1 = [&]<typename Data1T>(Data1T&& data1)
        {
            auto process_input2 = [&]<typename Data2T>(Data2T&& data2)
            {
                using Decayed1T = std::remove_cvref_t<Data1T>;
                using Decayed2T = std::remove_cvref_t<Data2T>;

                auto exec_default = [&]() -> std::any
                {
                    if constexpr (TinyDIP::is_bool_data_v<Decayed1T> || TinyDIP::is_bool_data_v<Decayed2T>)
                    {
                        throw std::invalid_argument("Mathematical addition is explicitly disabled for boolean data types.");
                        return std::any{};
                    }
                    else if constexpr (requires { std::forward<Data1T>(data1) + std::forward<Data2T>(data2); })
                    {
                        return std::forward<Data1T>(data1) + std::forward<Data2T>(data2);
                    }
                    else
                    {
                        throw std::invalid_argument(std::string("Input types [") + std::string(get_type_name<Decayed1T>()) + "] and [" + std::string(get_type_name<Decayed2T>()) + "] do not support addition.");
                        return std::any{};
                    }
                };

                auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                    requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                {
                    if constexpr (TinyDIP::is_bool_data_v<Decayed1T> || TinyDIP::is_bool_data_v<Decayed2T>)
                    {
                        throw std::invalid_argument("Mathematical addition is explicitly disabled for boolean data types.");
                        return std::any{};
                    }
                    else if constexpr (requires { TinyDIP::add(std::forward<ExecPolicy>(exec_policy), std::forward<Data1T>(data1), std::forward<Data2T>(data2)); })
                    {
                        return TinyDIP::add(std::forward<ExecPolicy>(exec_policy), std::forward<Data1T>(data1), std::forward<Data2T>(data2));
                    }
                    else if constexpr (requires { std::forward<Data1T>(data1) + std::forward<Data2T>(data2); })
                    {
                        if (!std::ranges::empty(policy_str))
                        {
                            os << "Warning: Execution policy requested but not supported natively for these data types. Falling back to default.\n";
                        }
                        return std::forward<Data1T>(data1) + std::forward<Data2T>(data2);
                    }
                    else
                    {
                        if (!std::ranges::empty(policy_str))
                        {
                            os << "Warning: Execution policy requested but not supported for these data types/operation. Falling back to default.\n";
                        }
                        return exec_default();
                    }
                };

                try
                {
                    std::any result = dispatch_policy_string(policy_str, exec_policy, exec_default, os);

                    // std::any{} indicates an error occurred and was caught safely in the default blocks
                    if (!result.has_value())
                    {
                        return;
                    }

                    auto try_save_output = [&]<typename OutT>() -> bool
                    {
                        if (result.type() == typeid(OutT))
                        {
                            image_saver_fun(output_arg, workspace, std::move(std::any_cast<OutT&>(result)));
                            os << "Saved to " << output_arg << "\n";
                            return true;
                        }
                        return false;
                    };

                    if (!match_any_type<master_data_types>(try_save_output))
                    {
                        os << "Error: Output type from processor is unknown or unsupported. Type Name: [" 
                           << result.type().name() << "]\n";
                    }
                }
                catch (const std::exception& e)
                {
                    os << "Error calculating add: " << e.what() << '\n';
                }
            };

            using Decayed1T = std::remove_cvref_t<Data1T>;
            bool success2 = false;

            if constexpr (TinyDIP::is_Image<Decayed1T>::value)
            {
                success2 = dispatch_data_operation<master_image_types>(input2_arg, workspace, image_loader_fun, process_input2);
            }
            else if constexpr (is_vector_v<Decayed1T>)
            {
                success2 = dispatch_data_operation<all_vector_types>(input2_arg, workspace, image_loader_fun, process_input2);
            }
            else if constexpr (is_deque_v<Decayed1T>)
            {
                success2 = dispatch_data_operation<all_deque_types>(input2_arg, workspace, image_loader_fun, process_input2);
            }
            else if constexpr (is_list_v<Decayed1T>)
            {
                success2 = dispatch_data_operation<all_list_types>(input2_arg, workspace, image_loader_fun, process_input2);
            }
            else if constexpr (is_std_array_v<Decayed1T>)
            {
                success2 = dispatch_data_operation<all_array_types>(input2_arg, workspace, image_loader_fun, process_input2);
            }
            else
            {
                success2 = dispatch_data_operation<core_numeric_types>(input2_arg, workspace, image_loader_fun, process_input2);
            }

            if (!success2)
            {
                os << "Error: Memory variable not found or structurally incompatible type for input2: " << input2_arg << "\n";
            }
        };

        if (!dispatch_data_operation<master_data_types>(input1_arg, workspace, image_loader_fun, process_input1))
        {
            os << "Error: Memory variable not found or unsupported type for input1: " << input1_arg << "\n";
        }
    }


    //  construct_rgb template function implementation
    template <
        typename ImageLoaderFun = MetaImageIO::Loader,
        typename ImageSaverFun = MetaImageIO::Saver,
        typename ArgsContainer = std::vector<std::string_view>
    >
    requires (std::invocable<ImageLoaderFun, const std::string_view, Workspace&> &&
              std::invocable<ImageSaverFun, const std::string_view, Workspace&, TinyDIP::Image<TinyDIP::RGB>&&>)
    constexpr void construct_rgb(
        Workspace& workspace,
        std::span<const std::string_view> args,
        std::ostream& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{},
        ImageSaverFun&& image_saver_fun = ImageSaverFun{})
    {
        const std::string_view policy_str = extract_policy_string(args);
        const ArgsContainer filtered_args = args_filter<ArgsContainer>(args);

        if (std::ranges::size(filtered_args) < 4)
        {
            os << "Usage: constructRGB [execution_policy] <R_img | $var> <G_img | $var> <B_img | $var> <output_img | $var>\n";
            os << "       Optional Execution policies: seq, par, par_unseq, unseq\n";
            return;
        }

        const std::string_view r_arg = filtered_args[0];
        const std::string_view g_arg = filtered_args[1];
        const std::string_view b_arg = filtered_args[2];
        const std::string_view output_arg = filtered_args[3];

        os << "Constructing RGB image from " << r_arg << ", " << g_arg << ", " << b_arg;
        if (!std::ranges::empty(policy_str))
        {
            os << " (Policy: " << policy_str << ")";
        }
        os << "...\n";

        // Restrict allowed types to strictly 8-bit unsigned integers to mathematically prevent template combinatorial explosions
        using AllowedTypes = std::tuple<TinyDIP::Image<std::uint8_t>, TinyDIP::Image<unsigned char>>;

        auto process_r = [&]<typename ImgR>(ImgR&& img_r)
        {
            auto process_g = [&]<typename ImgG>(ImgG&& img_g)
            {
                auto process_b = [&]<typename ImgB>(ImgB&& img_b)
                {
                    if constexpr (
                        (!std::same_as<std::remove_cvref_t<ImgR>, TinyDIP::Image<std::uint8_t>> &&
                         !std::same_as<std::remove_cvref_t<ImgR>, TinyDIP::Image<unsigned char>>) ||
						(!std::same_as<std::remove_cvref_t<ImgG>, TinyDIP::Image<std::uint8_t>> &&
						 !std::same_as<std::remove_cvref_t<ImgG>, TinyDIP::Image<unsigned char>>) ||
						(!std::same_as<std::remove_cvref_t<ImgB>, TinyDIP::Image<std::uint8_t>>&&
                         !std::same_as<std::remove_cvref_t<ImgB>, TinyDIP::Image<unsigned char>>)
                        )
                    {
                        throw std::invalid_argument("R / G / B plane image must be 8-bit unsigned integer type.");
                    }
                    else
                    {
                        const std::size_t width = img_r.getWidth();
                        const std::size_t height = img_r.getHeight();

                        if (width != img_g.getWidth() || height != img_g.getHeight() ||
                            width != img_b.getWidth() || height != img_b.getHeight())
                        {
                            throw std::invalid_argument("Dimension mismatch among R, G, B plane images.");
                        }

                        TinyDIP::Image<TinyDIP::RGB> output_image(width, height);

                        auto exec_default = [&]() -> std::any
                            {
                                for (std::size_t y = 0; y < height; ++y)
                                {
                                    for (std::size_t x = 0; x < width; ++x)
                                    {
                                        TinyDIP::RGB pixel{};
                                        pixel.channels[0] = static_cast<std::uint8_t>(img_r.at(x, y));
                                        pixel.channels[1] = static_cast<std::uint8_t>(img_g.at(x, y));
                                        pixel.channels[2] = static_cast<std::uint8_t>(img_b.at(x, y));
                                        output_image.at(x, y) = pixel;
                                    }
                                }
                                return output_image;
                            };

                        auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy && exec_policy) -> std::any
                            requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                        {
                            auto indices = std::views::iota(std::size_t{ 0 }, width * height);
                            std::for_each(
                                std::forward<ExecPolicy>(exec_policy),
                                std::ranges::begin(indices),
                                std::ranges::end(indices),
                                [&](const std::size_t idx)
                                {
                                    const std::size_t y = idx / width;
                                    const std::size_t x = idx % width;

                                    TinyDIP::RGB pixel{};
                                    pixel.channels[0] = static_cast<std::uint8_t>(img_r.at(x, y));
                                    pixel.channels[1] = static_cast<std::uint8_t>(img_g.at(x, y));
                                    pixel.channels[2] = static_cast<std::uint8_t>(img_b.at(x, y));
                                    output_image.at(x, y) = pixel;
                                }
                            );
                            return output_image;
                        };

                        std::any final_result = dispatch_policy_string(policy_str, exec_policy, exec_default, os);
                        image_saver_fun(output_arg, workspace, std::move(std::any_cast<TinyDIP::Image<TinyDIP::RGB>&>(final_result)));
                        os << "Saved to " << output_arg << "\n";
                    }
                };

                if (!dispatch_data_operation<AllowedTypes>(b_arg, workspace, image_loader_fun, process_b))
                {
                    os << "Error: Memory variable for B plane not found or not an 8-bit unsigned integer type. Use 'im2uint8' first.\n";
                }
            };

            if (!dispatch_data_operation<AllowedTypes>(g_arg, workspace, image_loader_fun, process_g))
            {
                os << "Error: Memory variable for G plane not found or not an 8-bit unsigned integer type. Use 'im2uint8' first.\n";
            }
        };

        if (!dispatch_data_operation<AllowedTypes>(r_arg, workspace, image_loader_fun, process_r))
        {
            os << "Error: Memory variable for R plane not found or not an 8-bit unsigned integer type. Use 'im2uint8' first.\n";
        }
    }
    
    //  create_container template function implementation
    template <
        typename ImageLoaderFun = MetaImageIO::Loader
    >
    requires (std::invocable<ImageLoaderFun, const std::string_view, Workspace&>)
    constexpr void create_container(
        Workspace& workspace,
        std::span<const std::string_view> args,
        std::ostream& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{})
    {
        if (std::ranges::size(args) < 2)
        {
            os << "Usage: create_container <prototype_element | $var> <output_container | $var>\n";
            return;
        }

        const std::string_view input_arg = args[0];
        const std::string_view output_arg = args[1];

        if (!output_arg.starts_with('$'))
        {
            os << "Error: Output must be a memory variable starting with '$'.\n";
            return;
        }

        os << "Creating container based on type of " << input_arg << "...\n";

        auto process_create = [&]<typename CandidateType, typename DecayedT = std::remove_cvref_t<CandidateType>>(CandidateType&& candidate)
        {
            std::vector<DecayedT> new_vec;
            // Utilizing emplace_back to insert the initial candidate prototype safely and efficiently
            new_vec.emplace_back(std::forward<CandidateType>(candidate));

            workspace.store(output_arg.substr(1), std::move(new_vec));
            os << "Created container and added initial element. Saved [std::vector<" << get_type_name<DecayedT>() << ">] to " << output_arg << ".\n";
        };

        using AllElementTypes = tuple_cat_t<master_data_types>;

        if (!dispatch_data_operation<AllElementTypes>(input_arg, workspace, image_loader_fun, process_create))
        {
            os << "Error: Memory variable not found or unsupported type.\n";
        }
    }

    //  create_image_with_initial_value template function implementation
    template <
        std::invocable<const std::string_view, Workspace&, TinyDIP::Image<double>&&> ImageSaverFun = MetaImageIO::Saver
    >
    constexpr void create_image_with_initial_value(
        Workspace& workspace,
        std::span<const std::string_view> args,
        const double initial_value,
        const std::string_view command_name,
        std::ostream& os = std::cout,
        ImageSaverFun&& image_saver_fun = ImageSaverFun{})
    {
        if (std::ranges::size(args) < 2)
        {
            os << "Usage: " << command_name << " <output_img | $var> <dim1> [dim2] [dim3] ...\n";
            return;
        }

        const std::string_view output_arg = args[0];
        
        std::vector<std::size_t> sizes;
        sizes.reserve(std::ranges::size(args) - 1);
        std::size_t total_elements = 1;
        
        for (std::size_t i = 1; i < std::ranges::size(args); ++i)
        {
            const std::size_t dim = parse_arg<std::size_t>(args[i]);
            sizes.emplace_back(dim);
            total_elements *= dim;
        }

        os << "Generating " << command_name << " image with dimensions: ";
        for (std::size_t i = 0; i < std::ranges::size(sizes); ++i)
        {
            os << sizes[i];
            if (i + 1 < std::ranges::size(sizes))
            {
                os << " x ";
            }
        }
        os << "...\n";

        std::vector<double> data(total_elements, initial_value);
        TinyDIP::Image<double> output_img(data, sizes);

        if constexpr (requires { output_img.setAllValue(initial_value); })
        {
            output_img.setAllValue(initial_value);
        }

        image_saver_fun(output_arg, workspace, std::move(output_img));
        os << "Saved to " << output_arg << "\n";
    }

    //  dct3 template function implementation
    template <std::ranges::input_range RangeT = std::span<const std::string_view>>
    requires (std::same_as<std::remove_cvref_t<std::ranges::range_value_t<RangeT>>, std::string_view> or
              std::same_as<std::remove_cvref_t<std::ranges::range_value_t<RangeT>>, std::string> or
              std::convertible_to<std::ranges::range_value_t<RangeT>, std::string_view> or
              std::convertible_to<std::ranges::range_value_t<RangeT>, std::string>)
    constexpr void dct3(
        Workspace& workspace,
        std::span<const std::string_view> args,
        std::ostream& os = std::cout
    )
    {
        auto transform_handler = make_meta_transform_handler<2, master_image_container_types>(
            "dct3 [execution_policy] <input_container | $var> <output_container | $var>",
            [](const auto& filtered_args, const std::string_view policy_str, std::ostream& os)
            {
                os << "Calculating DCT-3 for " << filtered_args[0];
                if (!std::ranges::empty(policy_str))
                {
                    os << " (Policy: " << policy_str << ")";
                }
                os << "...\n";

                return [policy_str, &os]<typename ImageType>(ImageType && img) -> std::any
                {
                    auto exec_default = [&]() -> std::any
                    {
                        if constexpr (requires { TinyDIP::dct3(std::forward<ImageType>(img)); })
                        {
                            return TinyDIP::dct3(std::forward<ImageType>(img));
                        }
                        else
                        {
                            throw std::invalid_argument("Input image container type does not support dct3 operation.");
                        }
                        return std::any{};
                    };

                    auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy && exec_policy) -> std::any
                        requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                    {
                        if constexpr (requires { TinyDIP::dct3(std::forward<ExecPolicy>(exec_policy), std::forward<ImageType>(img)); })
                        {
                            return TinyDIP::dct3(std::forward<ExecPolicy>(exec_policy), std::forward<ImageType>(img));
                        }
                        else
                        {
                            if (!std::ranges::empty(policy_str))
                            {
                                os << "Warning: Execution policy requested but not supported for this image type/operation. Falling back to default.\n";
                            }
                            return exec_default();
                        }
                    };

                    return dispatch_policy_string(policy_str, exec_policy, exec_default, os);
                };
            }
        );

        transform_handler(workspace, args, os);
    }

    //  copy function implementation
    constexpr void copy(
        Workspace& workspace,
        std::span<const std::string_view> args,
        std::ostream& os = std::cout)
    {
        if (std::ranges::size(args) < 2)
        {
            os << "Usage: copy <$src_var> <$dst_var>\n";
            return;
        }

        const std::string_view src_arg = args[0];
        const std::string_view dst_arg = args[1];

        if (!src_arg.starts_with('$') || !dst_arg.starts_with('$'))
        {
            os << "Error: Both arguments must be memory variables starting with '$'.\n";
            return;
        }

        const std::string_view src_name = src_arg.substr(1);
        const std::string_view dst_name = dst_arg.substr(1);

        auto val_opt = workspace.retrieve_any(src_name);
        if (val_opt.has_value())
        {
            // std::any naturally performs a safe deep copy of the underlying type erased object
            workspace.store(dst_name, val_opt.value());
            os << "Copied variable $" << src_name << " to $" << dst_name << ".\n";
        }
        else
        {
            os << "Error: Memory variable $" << src_name << " not found.\n";
        }
    }

    //  erase_element template function implementation
    template <
        typename ImageLoaderFun = MetaImageIO::Loader
    >
    requires (std::invocable<ImageLoaderFun, const std::string_view, Workspace&>)
    constexpr void erase_element(
        Workspace& workspace,
        std::span<const std::string_view> args,
        std::ostream& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{})
    {
        if (std::ranges::size(args) < 3)
        {
            os << "Usage: erase_element <input_container | $var> <output_var | $var> <index>\n";
            return;
        }

        const std::string_view input_arg = args[0];
        const std::string_view output_arg = args[1];

        if (!output_arg.starts_with('$'))
        {
            os << "Error: Output must be a memory variable starting with '$'.\n";
            return;
        }

        const std::size_t index = parse_arg<std::size_t>(args[2]);

        os << "Erasing element at index " << index << " from " << input_arg << "...\n";

        auto process_erase = [&]<typename CandidateType, typename DecayedT = std::remove_cvref_t<CandidateType>>(CandidateType&& candidate)
        {
            // Mathematically verify that the type is a registered container that supports erase
            if constexpr (is_vector_v<DecayedT> || is_deque_v<DecayedT> || is_list_v<DecayedT>)
            {
                if (index >= std::ranges::size(candidate))
                {
                    os << "Error: Index " << index << " is out of bounds for container of size " << std::ranges::size(candidate) << ".\n";
                    return;
                }

                DecayedT new_container = candidate; // Copy original container completely independently
                
                // Natively advance iterator and execute erase to dynamically resize the sequence
                auto it = std::ranges::begin(new_container);
                std::ranges::advance(it, index);
                new_container.erase(it);
                
                workspace.store(output_arg.substr(1), std::move(new_container));
                os << "Saved updated container to " << output_arg << ".\n";
            }
            else
            {
                os << "Error: Input type [" << get_type_name<DecayedT>() << "] is not a supported container type that supports erasing.\n";
            }
        };

        // Leverage tuple_cat_t to flawlessly support both scalar containers and newly registered image containers!
        using AllContainerTypes = tuple_cat_t<master_data_types, master_image_container_types>;

        if (!dispatch_data_operation<AllContainerTypes>(input_arg, workspace, image_loader_fun, process_erase))
        {
            os << "Error: Memory variable not found or unsupported type.\n";
        }
    }

    //  estimate_gaussian_params_2d function implementation
    constexpr void estimate_gaussian_params_2d(
        Workspace& workspace,
        std::span<const std::string_view> args,
        std::ostream& os = std::cout)
    {
        auto transform_handler = make_meta_scalar_handler<2>(
            "estimate_gaussian_params_2d [execution_policy] <input_img | $var> <output_var | $var> [max_iterations=1000] [tolerance=1e-7]", 
            "estimate_gaussian_params_2d", "Estimate Gaussian Parameters 2D", 
            [](const auto& filtered_args, const std::string_view policy_str, std::ostream& os)
            {
                std::size_t max_iterations = 1000;
                double tolerance = 1e-7;
                if (std::ranges::size(filtered_args) > 2)
                {
                    max_iterations = parse_arg<std::size_t>(filtered_args[2]);
                }
                if (std::ranges::size(filtered_args) > 3)
                {
                    tolerance = parse_arg<double>(filtered_args[3]);
                }

                os << "Estimating 2D Gaussian parameters for " << filtered_args[0] << "...\n";

                return [max_iterations, tolerance, policy_str, &os]<typename DataT>(DataT&& data) -> std::any
                {
                    using DecayedDataT = std::remove_cvref_t<DataT>;

                    if constexpr (TinyDIP::is_Image<DecayedDataT>::value)
                    {
                        using ElementT = TinyDIP::get_deep_scalar_t<DecayedDataT>;
                        
                        if constexpr (std::is_arithmetic_v<ElementT> && !TinyDIP::is_bool_data_v<ElementT>)
                        {
                            auto exec_default = [&]() -> std::any
                            {
                                if constexpr (requires { TinyDIP::estimate_gaussian_parameters_2d(std::execution::seq, std::forward<DataT>(data), max_iterations, tolerance); })
                                {
                                    return TinyDIP::estimate_gaussian_parameters_2d(std::execution::seq, std::forward<DataT>(data), max_iterations, tolerance);
                                }
                                else if constexpr (requires { TinyDIP::estimate_gaussian_parameters_2d(std::forward<DataT>(data), max_iterations, tolerance); })
                                {
                                    // Just in case the backend doesn't support execution policies natively yet
                                    return TinyDIP::estimate_gaussian_parameters_2d(std::forward<DataT>(data), max_iterations, tolerance);
                                }
                                else
                                {
                                    throw std::invalid_argument(std::string("Input image type [") + std::string(get_type_name<DecayedDataT>()) + "] does not support estimate_gaussian_parameters_2d.");
                                    return std::any{};
                                }
                            };

                            auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                                requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                            {
                                if constexpr (requires { TinyDIP::estimate_gaussian_parameters_2d(std::forward<ExecPolicy>(exec_policy), std::forward<DataT>(data), max_iterations, tolerance); })
                                {
                                    return TinyDIP::estimate_gaussian_parameters_2d(std::forward<ExecPolicy>(exec_policy), std::forward<DataT>(data), max_iterations, tolerance);
                                }
                                else
                                {
                                    if (!std::ranges::empty(policy_str))
                                    {
                                        os << "Warning: Execution policy requested but not supported for this image type/operation. Falling back to default.\n";
                                    }
                                    return exec_default();
                                }
                            };

                            return dispatch_policy_string(policy_str, exec_policy, exec_default, os);
                        }
                        else
                        {
                            throw std::invalid_argument("Input image must have arithmetic elements to estimate Gaussian parameters.");
                            return std::any{};
                        }
                    }
                    else
                    {
                        throw std::invalid_argument("Input data type must be an Image.");
                        return std::any{};
                    }
                };
            }
        );

        transform_handler(workspace, args, os);
    }

    //  gaussian_figure_2d template function implementation
    template <
        std::invocable<const std::string_view, Workspace&, TinyDIP::Image<double>&&> ImageSaverFun = MetaImageIO::Saver
    >
    constexpr void gaussian_figure_2d(
        Workspace& workspace,
        std::span<const std::string_view> args,
        std::ostream& os = std::cout,
        ImageSaverFun&& image_saver_fun = ImageSaverFun{})
    {
        if (std::ranges::size(args) < 6)
        {
            os << "Usage: gaussian_figure_2d <output_img | $var> <width> <height> <center_x> <center_y> <sigma>\n";
            return;
        }

        const std::string_view output_arg = args[0];
        const std::size_t width = parse_arg<std::size_t>(args[1]);
        const std::size_t height = parse_arg<std::size_t>(args[2]);
        const std::size_t center_x = parse_arg<std::size_t>(args[3]);
        const std::size_t center_y = parse_arg<std::size_t>(args[4]);
        const double sigma = parse_arg<double>(args[5]);

        os << "Generating Gaussian Figure 2D with dimensions: " << width << " x " << height 
           << ", center: (" << center_x << ", " << center_y << "), sigma: " << sigma << "...\n";

        // Generate the 2D Gaussian Figure utilizing the native double precision wrapper directly from the TinyDIP engine
        auto output_img = TinyDIP::gaussianFigure2D(width, height, center_x, center_y, sigma);

        image_saver_fun(output_arg, workspace, std::move(output_img));
        os << "Saved to " << output_arg << "\n";
    }

    //  get_element template function implementation
    template <
        typename ImageLoaderFun = MetaImageIO::Loader
    >
    requires (std::invocable<ImageLoaderFun, const std::string_view, Workspace&>)
    constexpr void get_element(
        Workspace& workspace,
        std::span<const std::string_view> args,
        std::ostream& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{})
    {
        if (std::ranges::size(args) < 3)
        {
            os << "Usage: get_element <input_container | $var> <output_var | $var> <index>\n";
            return;
        }

        const std::string_view input_arg = args[0];
        const std::string_view output_arg = args[1];

        if (!output_arg.starts_with('$'))
        {
            os << "Error: Output must be a memory variable starting with '$'.\n";
            return;
        }

        const std::size_t index = parse_arg<std::size_t>(args[2]);

        os << "Extracting element at index " << index << " from " << input_arg << "...\n";

        auto process_element = [&]<typename CandidateType>(CandidateType&& candidate)
        {
            using DecayedT = std::remove_cvref_t<CandidateType>;

            // Verify the type is a mathematically registered container
            if constexpr (is_vector_v<DecayedT> || is_deque_v<DecayedT> || is_list_v<DecayedT> || is_std_array_v<DecayedT>)
            {
                if (index >= std::ranges::size(candidate))
                {
                    os << "Error: Index " << index << " is out of bounds for container of size " << std::ranges::size(candidate) << ".\n";
                    return;
                }

                // Cleanly traverse using ranges to natively support both vectors and lists
                auto it = std::ranges::begin(candidate);
                std::ranges::advance(it, index);
                
                // Store the extracted element safely into the workspace (invokes copy constructor to preserve independence)
                workspace.store(output_arg.substr(1), *it);
                os << "Saved element to " << output_arg << ".\n";
            }
            else
            {
                os << "Error: Input type [" << get_type_name<DecayedT>() << "] is not a supported container type.\n";
            }
        };

        // Leverage tuple_cat_t to flawlessly support both scalar containers and newly registered image containers!
        using AllContainerTypes = tuple_cat_t<master_data_types, master_image_container_types>;

        if (!dispatch_data_operation<AllContainerTypes>(input_arg, workspace, image_loader_fun, process_element))
        {
            os << "Error: Memory variable not found or unsupported type.\n";
        }
    }

    //  get_sift_potential_keypoint template function implementation
    template <
        typename ImageLoaderFun = MetaImageIO::Loader
    >
    requires (std::invocable<ImageLoaderFun, const std::string_view, Workspace&>)
    constexpr void get_sift_potential_keypoint(
        Workspace& workspace,
        std::span<const std::string_view> args,
        std::ostream& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{})
    {
        std::string_view policy_str = "";
        std::vector<std::string_view> filtered_args;
        filtered_args.reserve(std::ranges::size(args));

        for (const auto& arg : args)
        {
            if (arg == "seq" || arg == "par" || arg == "par_unseq" || arg == "unseq")
            {
                policy_str = arg;
            }
            else
            {
                filtered_args.emplace_back(arg);
            }
        }

        if (std::ranges::size(filtered_args) < 2)
        {
            os << "Usage: get_sift_potential_keypoint [execution_policy] <input_img | $var> <output_var | $var> "
               << "[octaves=4] [levels=5] [sigma=1.6] [k=1.414] [contrast_thresh=8.0] [edge_thresh=12.1] [resampling=bicubic]\n";
            return;
        }

        const std::string_view input_arg = filtered_args[0];
        const std::string_view output_arg = filtered_args[1];

        if (!output_arg.starts_with('$'))
        {
            os << "Error: Output must be a memory variable starting with '$'.\n";
            return;
        }

        const std::size_t octaves = (std::ranges::size(filtered_args) > 2) ? parse_arg<std::size_t>(filtered_args[2]) : 4;
        const std::size_t levels = (std::ranges::size(filtered_args) > 3) ? parse_arg<std::size_t>(filtered_args[3]) : 5;
        const double sigma = (std::ranges::size(filtered_args) > 4) ? parse_arg<double>(filtered_args[4]) : 1.6;
        const double k = (std::ranges::size(filtered_args) > 5) ? parse_arg<double>(filtered_args[5]) : std::numbers::sqrt2_v<double>;
        const double contrast = (std::ranges::size(filtered_args) > 6) ? parse_arg<double>(filtered_args[6]) : 8.0;
        const double edge = (std::ranges::size(filtered_args) > 7) ? parse_arg<double>(filtered_args[7]) : 12.1;
        const std::string_view resample_str = (std::ranges::size(filtered_args) > 8) ? filtered_args[8] : "bicubic";

        os << "Extracting SIFT potential keypoints from " << input_arg;
        if (!std::ranges::empty(policy_str))
        {
            os << " (Policy: " << policy_str << ")";
        }
        os << "...\n";

        auto process_sift = [&]<typename ImageType>(ImageType&& input_img)
        {
            using DecayedImageType = std::remove_cvref_t<ImageType>;

            if constexpr (TinyDIP::is_bool_data_v<DecayedImageType> || TinyDIP::is_complex_data_v<DecayedImageType>)
            {
                os << "Error: Input image type [" << get_type_name<DecayedImageType>() << "] does not support SIFT keypoint extraction.\n";
                return;
            }
            else
            {
                // Helper to cleanly execute SIFT after mathematical elevation to double precision
                auto process_sift_impl = [&]<typename T>(T&& double_img)
                {
                    using ImplDecayedT = std::remove_cvref_t<T>;
                    // Fetch the exact elevated element type (e.g., double or RGB_DOUBLE)
                    using ImplElementT = std::remove_cvref_t<decltype(double_img.at(0, 0))>;

                    // Create a default polymorphic lambda acting as the ResamplingFunc bridge
                    auto resample_fn = [resample_str](const auto& img, const std::size_t w, const std::size_t h) 
                    {
                        if (resample_str == "lanczos") 
                        {
                            return TinyDIP::lanczos_resample(img, w, h);
                        } 
                        else if (resample_str == "bicubic") 
                        {
                            return TinyDIP::copyResizeBicubic(img, w, h);
                        }
                        else
                        {
                            throw std::invalid_argument("Unknown resampling method. Use 'lanczos' or 'bicubic'.");
                        }
                    };

                    auto exec_default = [&]() -> std::any
                    {
                        if constexpr (requires { TinyDIP::SIFT_impl::get_potential_keypoint(std::forward<T>(double_img), octaves, levels, sigma, k, static_cast<ImplElementT>(contrast), static_cast<ImplElementT>(edge), resample_fn); })
                        {
                            return TinyDIP::SIFT_impl::get_potential_keypoint(std::forward<T>(double_img), octaves, levels, sigma, k, static_cast<ImplElementT>(contrast), static_cast<ImplElementT>(edge), resample_fn);
                        }
                        else
                        {
                            throw std::invalid_argument(std::string("Input image type [") + std::string(get_type_name<ImplDecayedT>()) + "] does not support SIFT keypoint extraction.");
                            return std::any{};
                        }
                    };

                    auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                        requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                    {
                        if constexpr (requires { TinyDIP::SIFT_impl::get_potential_keypoint(std::forward<ExecPolicy>(exec_policy), std::forward<T>(double_img), octaves, levels, sigma, k, static_cast<ImplElementT>(contrast), static_cast<ImplElementT>(edge), resample_fn); })
                        {
                            return TinyDIP::SIFT_impl::get_potential_keypoint(std::forward<ExecPolicy>(exec_policy), std::forward<T>(double_img), octaves, levels, sigma, k, static_cast<ImplElementT>(contrast), static_cast<ImplElementT>(edge), resample_fn);
                        }
                        else
                        {
                            if (!std::ranges::empty(policy_str))
                            {
                                os << "Warning: Execution policy requested but not supported. Falling back to default.\n";
                            }
                            return exec_default();
                        }
                    };

                    return dispatch_policy_string(policy_str, exec_policy, exec_default, os);
                };

                using RawScalarT = TinyDIP::get_deep_scalar_t<DecayedImageType>;

                // Elevate the input image strictly to double precision before executing the mathematical pipeline
                if constexpr (std::same_as<RawScalarT, double>)
                {
                    std::any result = process_sift_impl(std::forward<ImageType>(input_img));
                    workspace.store(output_arg.substr(1), std::move(result));
                    os << "Saved keypoints to " << output_arg << ".\n";
                }
                else if constexpr (requires { TinyDIP::im2double(std::forward<ImageType>(input_img)); })
                {
                    std::any result = process_sift_impl(TinyDIP::im2double(std::forward<ImageType>(input_img)));
                    workspace.store(output_arg.substr(1), std::move(result));
                    os << "Saved keypoints to " << output_arg << ".\n";
                }
                else
                {
                    os << "Error: Input image type [" << get_type_name<DecayedImageType>() << "] cannot be converted to double precision for SIFT.\n";
                }
            }
        };

        if (!dispatch_data_operation<master_image_types>(input_arg, workspace, image_loader_fun, process_sift))
        {
            os << "Error: Memory variable not found or unsupported type.\n";
        }
    }

    //  getPlane_channel_description function implementation
    constexpr auto getPlane_channel_description(const std::size_t channel_index)
    {
        if (channel_index == 0)
        {
            return "getRplane [execution_policy] <input_img | $var> <output_img | $var>";
        }
        else if (channel_index == 1)
        {
            return "getGplane [execution_policy] <input_img | $var> <output_img | $var>";
        }
        else if (channel_index == 2)
        {
            return "getBplane [execution_policy] <input_img | $var> <output_img | $var>";
        }
        return "";
    }

    //  getPlane function implementation
    constexpr void getPlane(
        Workspace& workspace,
        std::span<const std::string_view> args,
        std::ostream& os = std::cout,
        const std::size_t channel_index = 0
    )
    {
        auto transform_handler = make_meta_transform_handler<2>(
                getPlane_channel_description(channel_index), 
                [&](const auto& filtered_args, const std::string_view policy_str, std::ostream& os)
                {
                    os << "Extracting channel " << std::to_string(channel_index) << " of " << filtered_args[0];
                    if (!std::ranges::empty(policy_str))
                    {
                        os << " (Policy: " << policy_str << ")";
                    }
                    os << "...\n";

                    return [policy_str, &os, channel_index]<typename ImageType>(ImageType&& img) -> std::any
                    {
                        auto exec_default = [&]() -> std::any
                        {
                            if constexpr (requires { TinyDIP::getPlane(std::forward<ImageType>(img), channel_index); })
                            {
                                return TinyDIP::getPlane(std::forward<ImageType>(img), channel_index);
                            }
                            else
                            {
                                throw std::invalid_argument("Input image does not support multi-channel plane extraction.");
                                return std::any{};
                            }
                        };

                        auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                            requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                        {
                            if constexpr (requires { TinyDIP::getPlane(std::forward<ExecPolicy>(exec_policy), std::forward<ImageType>(img), channel_index); })
                            {
                                return TinyDIP::getPlane(std::forward<ExecPolicy>(exec_policy), std::forward<ImageType>(img), channel_index);
                            }
                            else
                            {
                                if (!std::ranges::empty(policy_str))
                                {
                                    os << "Warning: Execution policy requested but not supported for this image type/operation. Falling back to default.\n";
                                }
                                return exec_default();
                            }
                        };

                        return dispatch_policy_string(policy_str, exec_policy, exec_default, os);
                    };
                }
            );

        transform_handler(workspace, args, os);
    }

    //  grid_generator template function implementation
    template <
        std::invocable<const std::string_view, Workspace&, TinyDIP::Image<TinyDIP::RGB>&&> ImageSaverFun = MetaImageIO::Saver
    >
    constexpr void grid_generator(
        Workspace& workspace,
        std::span<const std::string_view> args,
        std::ostream& os = std::cout,
        ImageSaverFun&& image_saver_fun = ImageSaverFun{})
    {
        std::string_view policy_str = "";
        std::vector<std::string_view> filtered_args;
        filtered_args.reserve(std::ranges::size(args));

        for (const auto& arg : args)
        {
            if (arg == "seq" || arg == "par" || arg == "par_unseq" || arg == "unseq")
            {
                policy_str = arg;
            }
            else
            {
                filtered_args.emplace_back(arg);
            }
        }

        if (std::ranges::size(filtered_args) < 3)
        {
            os << "Usage: grid [execution_policy] <output_bmp | $var> <width> <height> [grid_size=10]\n";
            os << "       Optional Execution policies: seq, par, par_unseq, unseq\n";
            return;
        }

        const std::string_view output_arg = filtered_args[0];
        const std::size_t width = parse_arg<std::size_t>(filtered_args[1]);
        const std::size_t height = parse_arg<std::size_t>(filtered_args[2]);
        std::size_t grid_size = 10;
        
        if (std::ranges::size(filtered_args) > 3)
        {
            grid_size = parse_arg<std::size_t>(filtered_args[3]);
        }

        if (!std::ranges::empty(policy_str))
        {
            os << "Generating grid image (" << width << "x" << height << ") with cell size " << grid_size << " (Policy: " << policy_str << ")...\n";
        }
        else
        {
            os << "Generating grid image (" << width << "x" << height << ") with cell size " << grid_size << "...\n";
        }

        auto exec_default = [&]() -> std::any
        {
            TinyDIP::Image<TinyDIP::RGB> output_img(width, height);
            for (std::size_t y = 0; y < height; ++y)
            {
                for (std::size_t x = 0; x < width; ++x)
                {
                    TinyDIP::RGB pixel{};
                    if (x % grid_size == 0 || y % grid_size == 0)
                    {
                        // Grid line (Black)
                        pixel.channels[0] = 0;
                        pixel.channels[1] = 0;
                        pixel.channels[2] = 0;
                    }
                    else
                    {
                        // Background (White)
                        pixel.channels[0] = 255;
                        pixel.channels[1] = 255;
                        pixel.channels[2] = 255;
                    }
                    output_img.at(x, y) = pixel;
                }
            }
            return output_img;
        };

        auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
            requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
        {
            TinyDIP::Image<TinyDIP::RGB> output_img(width, height);
            auto indices = std::views::iota(std::size_t{0}, width * height);
            std::for_each(
                std::forward<ExecPolicy>(exec_policy),
                std::ranges::begin(indices),
                std::ranges::end(indices),
                [&](const std::size_t idx)
                {
                    const std::size_t y = idx / width;
                    const std::size_t x = idx % width;

                    TinyDIP::RGB pixel{};
                    if (x % grid_size == 0 || y % grid_size == 0)
                    {
                        // Grid line (Black)
                        pixel.channels[0] = 0;
                        pixel.channels[1] = 0;
                        pixel.channels[2] = 0;
                    }
                    else
                    {
                        // Background (White)
                        pixel.channels[0] = 255;
                        pixel.channels[1] = 255;
                        pixel.channels[2] = 255;
                    }
                    output_img.at(x, y) = pixel;
                }
            );
            return output_img;
        };

        std::any final_result = dispatch_policy_string(policy_str, exec_policy, exec_default, os);
        image_saver_fun(output_arg, workspace, std::move(std::any_cast<TinyDIP::Image<TinyDIP::RGB>&>(final_result)));
        os << "Saved to " << output_arg << "\n";
    }

    //  help function implementation
    constexpr void help(
        const CommandRegistry& registry,
        Workspace& workspace,
        std::span<const std::string_view> args,
        std::ostream& os = std::cout)
    {
        (void)workspace;
        (void)args;
        registry.list_commands(os);
    }


    //  idct2 function implementation
    constexpr void idct2(
        Workspace& workspace,
        std::span<const std::string_view> args,
        std::ostream& os = std::cout
    )
    {
        auto transform_handler = make_meta_transform_handler<2>(
                "idct2 [execution_policy] <input_img | $var> <output_img | $var>", 
                [](const auto& filtered_args, const std::string_view policy_str, std::ostream& os)
                {
                    os << "Calculating Inverse DCT-2 for " << filtered_args[0];
                    if (!std::ranges::empty(policy_str))
                    {
                        os << " (Policy: " << policy_str << ")";
                    }
                    os << "...\n";

                    return [policy_str, &os]<typename ImageType>(ImageType&& img) -> std::any
                    {
                        auto exec_default = [&]() -> std::any
                        {
                            return TinyDIP::idct2(std::forward<ImageType>(img));
                        };

                        auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                            requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                        {
                            if constexpr (requires { TinyDIP::idct2(std::forward<ExecPolicy>(exec_policy), std::forward<ImageType>(img)); })
                            {
                                return TinyDIP::idct2(std::forward<ExecPolicy>(exec_policy), std::forward<ImageType>(img));
                            }
                            else
                            {
                                if (!std::ranges::empty(policy_str))
                                {
                                    os << "Warning: Execution policy requested but not supported for this image type/operation. Falling back to default.\n";
                                }
                                return exec_default();
                            }
                        };

                        return dispatch_policy_string(policy_str, exec_policy, exec_default, os);
                    };
                }
            );
            
        transform_handler(workspace, args, os);
    }


    //  load_workspace function implementation
    constexpr void load_workspace(
        Workspace& workspace,
        std::span<const std::string_view> args,
        std::ostream& os = std::cout)
    {
        if (std::ranges::size(args) < 1)
        {
            os << "Usage: load_workspace <directory_bundle_path>\n";
            return;
        }

        const std::string_view clean_arg = sanitize_string_view(args[0]);
        const std::filesystem::path dir_path = std::string(clean_arg);

        if (!std::filesystem::exists(dir_path) || !std::filesystem::is_directory(dir_path))
        {
            os << "Error: Workspace directory bundle does not exist: " << dir_path.string() << "\n";
            return;
        }

        os << "Loading workspace bundle from " << dir_path.string() << "...\n";

        for (const auto& entry : std::filesystem::directory_iterator(dir_path))
        {
            if (entry.is_regular_file())
            {
                const std::string name = entry.path().stem().string();
                const std::string ext = entry.path().extension().string();

                if (ext == ".bmp")
                {
                    auto img = TinyDIP::bmp_read(entry.path().string().c_str(), true);
                    workspace.store(name, std::move(img));
                    os << "  Loaded " << entry.path().filename().string() << " -> $" << name << "\n";
                }
                else if (ext == ".dbmp")
                {
                    auto img = TinyDIP::double_image::read(entry.path().string().c_str(), true);
                    workspace.store(name, std::move(img));
                    os << "  Loaded " << entry.path().filename().string() << " -> $" << name << "\n";
                }
                else if (ext == ".hsv")
                {
                    auto img = TinyDIP::hsv_read(entry.path().string().c_str(), true);
                    workspace.store(name, std::move(img));
                    os << "  Loaded " << entry.path().filename().string() << " -> $" << name << "\n";
                }
                else if (ext == ".csv")
                {
                    auto img = TinyDIP::double_image::read_from_csv(entry.path().string().c_str());
                    workspace.store(name, std::move(img));
                    os << "  Loaded " << entry.path().filename().string() << " -> $" << name << "\n";
                }
                else if (ext == ".ppm")
                {
                    auto img = TinyDIP::pnm::read(entry.path());
                    workspace.store(name, std::move(img));
                    os << "  Loaded " << entry.path().filename().string() << " -> $" << name << "\n";
                }
            }
        }
        os << "Workspace loaded successfully.\n";
    }

	//  manhattan_distance template function implementation
    template <
        typename ImageLoaderFun = MetaImageIO::Loader,
        typename ArgsContainer = std::vector<std::string_view>
    >
    requires (std::invocable<ImageLoaderFun, const std::string_view, Workspace&>)
    constexpr void manhattan_distance(
        Workspace& workspace,
        std::span<const std::string_view> args,
        std::ostream& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{})
    {
        std::string_view policy_str = extract_policy_string(args);
        ArgsContainer filtered_args = args_filter<ArgsContainer>(args);

        if (std::ranges::size(filtered_args) < 2)
        {
            os << "Usage: manhattan_distance [execution_policy] <input1_data | $var> <input2_data | $var> [output_var | $var]\n";
            return;
        }

        const std::string_view input1_arg = filtered_args[0];
        const std::string_view input2_arg = filtered_args[1];
        std::string_view output_arg = "";
        
        if (std::ranges::size(filtered_args) > 2)
        {
            output_arg = filtered_args[2];
        }

        os << "Calculating Manhattan distance between " << input1_arg << " and " << input2_arg;
        if (!std::ranges::empty(policy_str))
        {
            os << " (Policy: " << policy_str << ")";
        }
        os << "...\n";

        auto process_input1 = [&]<typename Data1T>(Data1T&& data1)
        {
            auto process_input2 = [&]<typename Data2T>(Data2T&& data2)
            {
                using Decayed1T = std::remove_cvref_t<Data1T>;
                using Decayed2T = std::remove_cvref_t<Data2T>;

                auto exec_default = [&]() -> std::any
                {
                    if constexpr (requires { TinyDIP::manhattan_distance(std::forward<Data1T>(data1), std::forward<Data2T>(data2)); })
                    {
                        return TinyDIP::manhattan_distance(std::forward<Data1T>(data1), std::forward<Data2T>(data2));
                    }
                    else
                    {
                        throw std::invalid_argument(std::string("Input types [") + std::string(get_type_name<Decayed1T>()) + "] and [" + std::string(get_type_name<Decayed2T>()) + "] do not support manhattan_distance.");
                        return std::any{};
                    }
                };

                auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                    requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                {
                    if constexpr (requires { TinyDIP::manhattan_distance(std::forward<ExecPolicy>(exec_policy), std::forward<Data1T>(data1), std::forward<Data2T>(data2)); })
                    {
                        return TinyDIP::manhattan_distance(std::forward<ExecPolicy>(exec_policy), std::forward<Data1T>(data1), std::forward<Data2T>(data2));
                    }
                    else
                    {
                        if (!std::ranges::empty(policy_str))
                        {
                            os << "Warning: Execution policy requested but not supported for these data types/operation. Falling back to default.\n";
                        }
                        return exec_default();
                    }
                };

                try
                {
                    std::any result = dispatch_policy_string(policy_str, exec_policy, exec_default, os);

                    // std::any{} indicates an error occurred and was caught safely in the default blocks
                    if (!result.has_value())
                    {
                        return;
                    }

                    bool handled = false;
                    auto handle_result = [&]<typename ScalarT>() -> bool
                    {
                        if (result.type() == typeid(ScalarT))
                        {
                            auto& scalar_result = std::any_cast<ScalarT&>(result);
                            if (!std::ranges::empty(output_arg))
                            {
                                if (output_arg.starts_with('$'))
                                {
                                    workspace.store(output_arg.substr(1), scalar_result);
                                    os << "Saved Manhattan Distance result to " << output_arg << "\n";
                                }
                                else
                                {
                                    os << "Error: Output must be a memory variable starting with '$'.\n";
                                }
                            }
                            else
                            {
                                if constexpr (is_vector_v<ScalarT> || is_deque_v<ScalarT> || is_list_v<ScalarT> || is_std_array_v<ScalarT>)
                                {
                                    os << "Manhattan Distance result: {";
                                    bool first = true;
                                    for (const auto& elem : scalar_result)
                                    {
                                        if (!first)
                                        {
                                            os << ", ";
                                        }
                                        os << +elem;
                                        first = false;
                                    }
                                    os << "}\n";
                                }
                                else if constexpr (requires { os << scalar_result; })
                                {
                                    if constexpr (sizeof(ScalarT) == 1 && std::is_integral_v<ScalarT>)
                                    {
                                        os << "Manhattan Distance result: " << +scalar_result << "\n";
                                    }
                                    else
                                    {
                                        os << "Manhattan Distance result: " << scalar_result << "\n";
                                    }
                                }
                                else
                                {
                                    os << "Manhattan Distance result evaluated successfully (Non-printable complex type).\n";
                                }
                            }
                            handled = true;
                            return true;
                        }
                        return false;
                    };

                    if (!match_any_type<master_scalar_types>(handle_result))
                    {
                        os << "Error: Output type from processor is unknown or unsupported. Type Name: [" 
                           << result.type().name() << "]\n";
                    }
                }
                catch (const std::exception& e)
                {
                    os << "Error calculating manhattan_distance: " << e.what() << '\n';
                }
            };

            if (!dispatch_data_operation<master_data_types>(input2_arg, workspace, image_loader_fun, process_input2))
            {
                os << "Error: Memory variable not found or unsupported type for input2: " << input2_arg << "\n";
            }
        };

        if (!dispatch_data_operation<master_data_types>(input1_arg, workspace, image_loader_fun, process_input1))
        {
            os << "Error: Memory variable not found or unsupported type for input1: " << input1_arg << "\n";
        }
    }

    //  max template function implementation
    template <std::ranges::input_range RangeT>
    requires (std::same_as<std::remove_cvref_t<std::ranges::range_value_t<RangeT>>, std::string_view> or
              std::same_as<std::remove_cvref_t<std::ranges::range_value_t<RangeT>>, std::string> or
              std::convertible_to<std::ranges::range_value_t<RangeT>, std::string_view> or
              std::convertible_to<std::ranges::range_value_t<RangeT>, std::string>)
    constexpr void max(
        Workspace& workspace,
        const RangeT& args,
        std::ostream& os = std::cout
    )
    {
        auto transform_handler = make_meta_scalar_handler<1>(
                "max <input_data | $var> [output_var | $var]", 
                "max", "Max", 
                [](const auto& filtered_args, const std::string_view policy_str, std::ostream& os)
                {
                    if (!std::ranges::empty(policy_str))
                    {
                        os << "Warning: Execution policy '" << policy_str << "' is ignored for 'max'.\n";
                    }
                    os << "Calculating max of " << filtered_args[0] << "...\n";

                    return []<typename DataT>(DataT&& data) -> std::any
                    {
                        using DecayedDataT = std::remove_cvref_t<DataT>;
                        
                        if constexpr (TinyDIP::is_complex_data_v<DecayedDataT>)
                        {
                            throw std::invalid_argument("Input data type (complex) does not support max (elements are not comparable).");
                            return std::any{};
                        }
                        else if constexpr (TinyDIP::is_Image<DecayedDataT>::value)
                        {
                            if constexpr (requires { TinyDIP::max(std::forward<DataT>(data)); })
                            {
                                return TinyDIP::max(std::forward<DataT>(data));
                            }
                            else
                            {
                                throw std::invalid_argument("Input image type does not support max.");
                                return std::any{};
                            }
                        }
                        else
                        {
                            if constexpr (requires { std::ranges::max(std::forward<DataT>(data)); })
                            {
                                return std::ranges::max(std::forward<DataT>(data));
                            }
                            else
                            {
                                throw std::invalid_argument("Input container type does not support max (elements are not comparable).");
                                return std::any{};
                            }
                        }
                    };
                }
            );

        transform_handler(workspace, args, os);
    }

    //  min template function implementation
    template <std::ranges::input_range RangeT>
    requires (std::same_as<std::remove_cvref_t<std::ranges::range_value_t<RangeT>>, std::string_view> or
              std::same_as<std::remove_cvref_t<std::ranges::range_value_t<RangeT>>, std::string> or
              std::convertible_to<std::ranges::range_value_t<RangeT>, std::string_view> or
              std::convertible_to<std::ranges::range_value_t<RangeT>, std::string>)
    constexpr void min(
        Workspace& workspace,
        const RangeT& args,
        std::ostream& os = std::cout
    )
    {
        auto transform_handler = make_meta_scalar_handler<1>(
            "min <input_data | $var> [output_var | $var]", 
            "min", "Min", 
            [](const auto& filtered_args, const std::string_view policy_str, std::ostream& os)
            {
                if (!std::ranges::empty(policy_str))
                {
                    os << "Warning: Execution policy '" << policy_str << "' is ignored for 'min'.\n";
                }
                os << "Calculating min of " << filtered_args[0] << "...\n";

                return []<typename DataT>(DataT&& data) -> std::any
                {
                    using DecayedDataT = std::remove_cvref_t<DataT>;
                    
                    if constexpr (TinyDIP::is_complex_data_v<DecayedDataT>)
                    {
                        throw std::invalid_argument("Input data type (complex) does not support min (elements are not comparable).");
                        return std::any{};
                    }
                    else if constexpr (TinyDIP::is_Image<DecayedDataT>::value)
                    {
                        if constexpr (requires { TinyDIP::min(std::forward<DataT>(data)); })
                        {
                            return TinyDIP::min(std::forward<DataT>(data));
                        }
                        else
                        {
                            throw std::invalid_argument("Input image type does not support min.");
                            return std::any{};
                        }
                    }
                    else
                    {
                        if constexpr (requires { std::ranges::min(std::forward<DataT>(data)); })
                        {
                            return std::ranges::min(std::forward<DataT>(data));
                        }
                        else
                        {
                            throw std::invalid_argument("Input container type does not support min (elements are not comparable).");
                            return std::any{};
                        }
                    }
                };
            }
        );

        transform_handler(workspace, args, os);
    }

    //  multiply template function implementation
    template <std::ranges::input_range RangeT>
    requires (std::same_as<std::remove_cvref_t<std::ranges::range_value_t<RangeT>>, std::string_view> or
              std::same_as<std::remove_cvref_t<std::ranges::range_value_t<RangeT>>, std::string> or
              std::convertible_to<std::ranges::range_value_t<RangeT>, std::string_view> or
              std::convertible_to<std::ranges::range_value_t<RangeT>, std::string>)
    constexpr void multiply(
        Workspace& workspace,
        const RangeT& args,
        std::ostream& os = std::cout)
    {
        auto transform_handler = make_meta_transform_handler<3, master_data_types>(
            "multiply [execution_policy] <input_data | $var> <output_var | $var> <scalar>", 
            [](const auto& filtered_args, const std::string_view policy_str, std::ostream& os)
            {
                const double scalar_val = parse_arg<double>(filtered_args[2]);

                os << "Multiplying " << filtered_args[0] << " by " << scalar_val;
                if (!std::ranges::empty(policy_str))
                {
                    os << " (Policy: " << policy_str << ")";
                }
                os << "...\n";

                return [scalar_val, policy_str, &os]<typename DataT>(DataT&& data) -> std::any
                {
                    using DecayedDataT = std::remove_cvref_t<DataT>;

                    auto mult_op = [scalar_val](auto&& element)
                    {
                        using ValT = std::remove_cvref_t<decltype(element)>;
                        if constexpr (std::is_integral_v<ValT>)
                        {
                            return static_cast<ValT>(std::clamp(
                                static_cast<double>(element) * scalar_val,
                                static_cast<double>(std::numeric_limits<ValT>::lowest()),
                                static_cast<double>(std::numeric_limits<ValT>::max())
                            ));
                        }
                        else if constexpr (std::is_floating_point_v<ValT>)
                        {
                            return static_cast<ValT>(element * static_cast<ValT>(scalar_val));
                        }
                        else if constexpr (TinyDIP::is_complex_data_v<ValT>)
                        {
                            using S = TinyDIP::get_deep_scalar_t<ValT>;
                            if constexpr (requires { element * static_cast<S>(scalar_val); })
                            {
                                return static_cast<ValT>(element * static_cast<S>(scalar_val));
                            }
                            else
                            {
                                throw std::invalid_argument("Input element type does not support scalar multiplication.");
                                return ValT{};
                            }
                        }
                        else if constexpr (requires { std::forward<decltype(element)>(element) * scalar_val; })
                        {
                            // Provide support for natively overloaded structures like RGB
                            return std::forward<decltype(element)>(element) * scalar_val;
                        }
                        else
                        {
                            throw std::invalid_argument("Input element type does not support scalar multiplication.");
                            return ValT{};
                        }
                    };

                    auto exec_default = [&]() -> std::any
                    {
                        if constexpr (TinyDIP::is_Image<DecayedDataT>::value)
                        {
                            // Short-circuit evaluation: Place !is_bool_data_v and !is_complex_data_v on the left side of && to prevent
                            // SFINAE hard errors when instantiating unsupported native functions with boolean or complex channels!
                            if constexpr (!TinyDIP::is_bool_data_v<DecayedDataT> && !TinyDIP::is_complex_data_v<DecayedDataT> && requires { TinyDIP::multiplies(std::forward<DataT>(data), scalar_val); })
                            {
                                return TinyDIP::multiplies(std::forward<DataT>(data), scalar_val);
                            }
                            else if constexpr (!TinyDIP::is_bool_data_v<DecayedDataT> && !TinyDIP::is_complex_data_v<DecayedDataT> && requires { std::forward<DataT>(data) * scalar_val; })
                            {
                                return std::forward<DataT>(data) * scalar_val;
                            }
                            else if constexpr (requires { TinyDIP::pixelwise_transform(mult_op, std::forward<DataT>(data)); })
                            {
                                return TinyDIP::pixelwise_transform(mult_op, std::forward<DataT>(data));
                            }
                            else
                            {
                                throw std::invalid_argument("Input image type does not support scalar multiplication.");
                                return std::any{};
                            }
                        }
                        else if constexpr (std::ranges::input_range<DecayedDataT> &&
                            requires { TinyDIP::recursive_transform<TinyDIP::recursive_depth<DecayedDataT>()>(mult_op, std::forward<DataT>(data)); })
                        {
                            return TinyDIP::recursive_transform<TinyDIP::recursive_depth<DecayedDataT>()>(
                                mult_op,
                                std::forward<DataT>(data)
                            );
                        }
                        else if constexpr (std::is_invocable_v<decltype(mult_op), DataT>)
                        {
                            return mult_op(std::forward<DataT>(data));
                        }
                        else
                        {
                            throw std::invalid_argument("Input data type does not support scalar multiplication.");
                            return std::any{};
                        }
                    };

                    auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                        requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                    {
                        if constexpr (TinyDIP::is_Image<DecayedDataT>::value)
                        {
                            if constexpr (!TinyDIP::is_bool_data_v<DecayedDataT> && !TinyDIP::is_complex_data_v<DecayedDataT> && requires { TinyDIP::multiplies(std::forward<ExecPolicy>(exec_policy), std::forward<DataT>(data), scalar_val); })
                            {
                                return TinyDIP::multiplies(std::forward<ExecPolicy>(exec_policy), std::forward<DataT>(data), scalar_val);
                            }
                            else if constexpr (requires { TinyDIP::pixelwise_transform(std::forward<ExecPolicy>(exec_policy), mult_op, std::forward<DataT>(data)); })
                            {
                                return TinyDIP::pixelwise_transform(std::forward<ExecPolicy>(exec_policy), mult_op, std::forward<DataT>(data));
                            }
                            else
                            {
                                if (!std::ranges::empty(policy_str))
                                {
                                    os << "Warning: Execution policy requested but not supported for this image type/operation. Falling back to default.\n";
                                }
                                return exec_default();
                            }
                        }
                        else if constexpr (std::ranges::input_range<DecayedDataT> &&
                            requires { TinyDIP::recursive_transform<TinyDIP::recursive_depth<DecayedDataT>()>(std::forward<ExecPolicy>(exec_policy), mult_op, std::forward<DataT>(data)); })
                        {
                            return TinyDIP::recursive_transform<TinyDIP::recursive_depth<DecayedDataT>()>(
                                std::forward<ExecPolicy>(exec_policy),
                                mult_op,
                                std::forward<DataT>(data)
                            );
                        }
                        else
                        {
                            if (!std::ranges::empty(policy_str))
                            {
                                os << "Warning: Execution policy requested but not supported for this data type/operation. Falling back to default.\n";
                            }
                            return exec_default();
                        }
                    };

                    return dispatch_policy_string(policy_str, exec_policy, exec_default, os);
                };
            }
        );

        transform_handler(workspace, args, os);
    }

	//  read template function implementation
    template <
        std::ranges::input_range RangeT,
        std::invocable<const std::string_view, Workspace&> ImageLoaderFun = MetaImageIO::Loader,
        std::invocable<const std::string_view, Workspace&, TinyDIP::Image<TinyDIP::RGB>&&> ImageSaverFun = MetaImageIO::Saver
    >
    requires (std::same_as<std::remove_cvref_t<std::ranges::range_value_t<RangeT>>, std::string_view> or
              std::same_as<std::remove_cvref_t<std::ranges::range_value_t<RangeT>>, std::string> or
              std::convertible_to<std::ranges::range_value_t<RangeT>, std::string_view> or
              std::convertible_to<std::ranges::range_value_t<RangeT>, std::string>)
    constexpr void read(
        Workspace& workspace,
        const RangeT& args,
        std::ostream& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{},
        ImageSaverFun&& image_saver_fun = ImageSaverFun{})
    {
        if (std::ranges::empty(args))
        {
            os << "Usage: read <input_file> [$var]\n";
            return;
        }

        const std::string_view input_arg = args[0];
        std::string output_arg_str{};
        std::string_view output_arg{};

        if (std::ranges::size(args) > 1)
        {
            output_arg = args[1];
            if (!output_arg.starts_with('$'))
            {
                os << "Error: Output must be a memory variable starting with '$'.\n";
                return;
            }
        }
        else
        {
            // Dynamically assign variable name from origin file name stem securely
            const std::string_view clean_input = sanitize_string_view(input_arg);
            const std::filesystem::path input_path = std::string(clean_input);
            output_arg_str = "$" + input_path.stem().string();
            output_arg = output_arg_str;
        }

        os << "Reading " << input_arg << " into memory as " << output_arg << "...\n";
        
        auto process_read = [&]<typename ImageType>(ImageType&& input_img)
        {
            image_saver_fun(output_arg, workspace, std::forward<ImageType>(input_img));
        };

        if (!dispatch_data_operation<master_image_types>(input_arg, workspace, image_loader_fun, process_read))
        {
            os << "Error: Memory variable not found or unsupported type.\n";
            return;
        }

        os << "Done.\n";
    }

	//  save_workspace template function implementation
    template <std::ranges::input_range RangeT>
    requires (std::same_as<std::remove_cvref_t<std::ranges::range_value_t<RangeT>>, std::string_view> or
              std::same_as<std::remove_cvref_t<std::ranges::range_value_t<RangeT>>, std::string> or
              std::convertible_to<std::ranges::range_value_t<RangeT>, std::string_view> or
              std::convertible_to<std::ranges::range_value_t<RangeT>, std::string>)
    constexpr void save_workspace(
        Workspace& workspace,
        const RangeT& args,
        std::ostream& os = std::cout)
    {
        if (std::ranges::size(args) < 1)
        {
            os << "Usage: save_workspace <directory_bundle_path>\n";
            return;
        }

        const std::string_view clean_arg = sanitize_string_view(args[0]);
        const std::filesystem::path dir_path = std::string(clean_arg);
        std::filesystem::create_directories(dir_path);

        os << "Saving workspace bundle to " << dir_path.string() << "...\n";

        for (const auto& [name, value] : workspace.memory_store)
        {
            auto try_save_image = [&]<typename T>() -> bool
            {
                if (value.type() == typeid(T))
                {
                    const auto* img_ptr = std::any_cast<T>(&value);
                    const std::filesystem::path file_path = dir_path / (name);
                    
                    if constexpr (std::is_same_v<T, TinyDIP::Image<TinyDIP::RGB>>)
                    {
                        TinyDIP::bmp_write(file_path.string().c_str(), *img_ptr); 
                        os << "  Saved $" << name << " -> " << file_path.string() << ".bmp\n";
                    }
                    else if constexpr (std::is_same_v<T, TinyDIP::Image<double>>)
                    {
                        TinyDIP::double_image::write(file_path.string().c_str(), *img_ptr); 
                        os << "  Saved $" << name << " -> " << file_path.string() << ".dbmp\n";
                    }
                    else if constexpr (std::is_same_v<T, TinyDIP::Image<TinyDIP::HSV>>)
                    {
                        TinyDIP::hsv_write(file_path.string().c_str(), *img_ptr); 
                        os << "  Saved $" << name << " -> " << file_path.string() << ".hsv\n";
                    }
                    return true;
                }
                return false;
            };

            using saveable_image_types = std::tuple<
                TinyDIP::Image<TinyDIP::RGB>,
                TinyDIP::Image<double>,
                TinyDIP::Image<TinyDIP::HSV>
            >;

            if (match_any_type<saveable_image_types>(try_save_image))
            {
                // Saved successfully
            }
            else
            {
                auto try_skip_image = [&]<typename T>() -> bool
                {
                    if (value.type() == typeid(T))
                    {
                        os << "  Skipped $" << name << " (Serialization not implemented for this image type)\n";
                        return true;
                    }
                    return false;
                };

                if (!match_any_type<master_image_types>(try_skip_image))
                {
                    os << "  Skipped $" << name << " (Unsupported serialization type)\n";
                }
            }
        }
        os << "Workspace saved successfully.\n";
    }

    //  subtract template function implementation
    template <
        std::ranges::input_range RangeT,
        typename ImageLoaderFun = MetaImageIO::Loader,
        typename ImageSaverFun = MetaImageIO::Saver
    >
    requires ((std::same_as<std::remove_cvref_t<std::ranges::range_value_t<RangeT>>, std::string_view> or
               std::same_as<std::remove_cvref_t<std::ranges::range_value_t<RangeT>>, std::string> or
               std::convertible_to<std::ranges::range_value_t<RangeT>, std::string_view> or
               std::convertible_to<std::ranges::range_value_t<RangeT>, std::string>) and
              std::invocable<ImageLoaderFun, const std::string_view, Workspace&> and
              std::invocable<ImageSaverFun, const std::string_view, Workspace&, TinyDIP::Image<TinyDIP::RGB>&&> and
              std::invocable<ImageSaverFun, const std::string_view, Workspace&, TinyDIP::Image<double>&&> and
              std::invocable<ImageSaverFun, const std::string_view, Workspace&, TinyDIP::Image<TinyDIP::HSV>&&>)
    constexpr void subtract(
        Workspace& workspace,
        const RangeT& args,
        std::ostream& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{},
        ImageSaverFun&& image_saver_fun = ImageSaverFun{})
    {
        const std::string_view policy_str = extract_policy_string(args);
        const auto filtered_args = args_filter(args);

        if (std::ranges::size(filtered_args) < 3)
        {
            os << "Usage: subtract [execution_policy] <input1_data | $var> <input2_data | $var> <output_var | $var>\n";
            return;
        }

        const std::string_view input1_arg = filtered_args[0];
        const std::string_view input2_arg = filtered_args[1];
        const std::string_view output_arg = filtered_args[2];

        os << "Subtracting " << input2_arg << " from " << input1_arg;
        if (!std::ranges::empty(policy_str))
        {
            os << " (Policy: " << policy_str << ")";
        }
        os << "...\n";

        auto process_input1 = [&]<typename Data1T>(Data1T&& data1)
        {
            auto process_input2 = [&]<typename Data2T>(Data2T&& data2)
            {
                using Decayed1T = std::remove_cvref_t<Data1T>;
                using Decayed2T = std::remove_cvref_t<Data2T>;

                auto exec_default = [&]() -> std::any
                {
                    if constexpr (TinyDIP::is_bool_data_v<Decayed1T> || TinyDIP::is_bool_data_v<Decayed2T>)
                    {
                        throw std::invalid_argument("Mathematical subtraction is explicitly disabled for boolean data types.");
                        return std::any{};
                    }
                    else if constexpr (requires { std::forward<Data1T>(data1) - std::forward<Data2T>(data2); })
                    {
                        return std::forward<Data1T>(data1) - std::forward<Data2T>(data2);
                    }
                    else
                    {
                        throw std::invalid_argument(std::string("Input types [") + std::string(get_type_name<Decayed1T>()) + "] and [" + std::string(get_type_name<Decayed2T>()) + "] do not support subtraction.");
                        return std::any{};
                    }
                };

                auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                    requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                {
                    if constexpr (TinyDIP::is_bool_data_v<Decayed1T> || TinyDIP::is_bool_data_v<Decayed2T>)
                    {
                        throw std::invalid_argument("Mathematical subtraction is explicitly disabled for boolean data types.");
                        return std::any{};
                    }
                    else if constexpr (requires { TinyDIP::subtract(std::forward<ExecPolicy>(exec_policy), std::forward<Data1T>(data1), std::forward<Data2T>(data2)); })
                    {
                        return TinyDIP::subtract(std::forward<ExecPolicy>(exec_policy), std::forward<Data1T>(data1), std::forward<Data2T>(data2));
                    }
                    else if constexpr (requires { std::forward<Data1T>(data1) - std::forward<Data2T>(data2); })
                    {
                        if (!std::ranges::empty(policy_str))
                        {
                            os << "Warning: Execution policy requested but not supported natively for these data types. Falling back to default.\n";
                        }
                        return std::forward<Data1T>(data1) - std::forward<Data2T>(data2);
                    }
                    else
                    {
                        if (!std::ranges::empty(policy_str))
                        {
                            os << "Warning: Execution policy requested but not supported for these data types/operation. Falling back to default.\n";
                        }
                        return exec_default();
                    }
                };

                try
                {
                    std::any result = dispatch_policy_string(policy_str, exec_policy, exec_default, os);

                    // std::any{} indicates an error occurred and was caught safely in the default blocks
                    if (!result.has_value())
                    {
                        return;
                    }

                    auto try_save_output = [&]<typename OutT>() -> bool
                    {
                        if (result.type() == typeid(OutT))
                        {
                            image_saver_fun(output_arg, workspace, std::move(std::any_cast<OutT&>(result)));
                            os << "Saved to " << output_arg << "\n";
                            return true;
                        }
                        return false;
                    };

                    if (!match_any_type<master_data_types>(try_save_output))
                    {
                        os << "Error: Output type from processor is unknown or unsupported. Type Name: [" 
                           << result.type().name() << "]\n";
                    }
                }
                catch (const std::exception& e)
                {
                    os << "Error calculating subtract: " << e.what() << '\n';
                }
            };

            using Decayed1T = std::remove_cvref_t<Data1T>;
            bool success2 = false;

            if constexpr (TinyDIP::is_Image<Decayed1T>::value)
            {
                success2 = dispatch_data_operation<master_image_types>(input2_arg, workspace, image_loader_fun, process_input2);
            }
            else if constexpr (is_vector_v<Decayed1T>)
            {
                success2 = dispatch_data_operation<all_vector_types>(input2_arg, workspace, image_loader_fun, process_input2);
            }
            else if constexpr (is_deque_v<Decayed1T>)
            {
                success2 = dispatch_data_operation<all_deque_types>(input2_arg, workspace, image_loader_fun, process_input2);
            }
            else if constexpr (is_list_v<Decayed1T>)
            {
                success2 = dispatch_data_operation<all_list_types>(input2_arg, workspace, image_loader_fun, process_input2);
            }
            else if constexpr (is_std_array_v<Decayed1T>)
            {
                success2 = dispatch_data_operation<all_array_types>(input2_arg, workspace, image_loader_fun, process_input2);
            }
            else
            {
                success2 = dispatch_data_operation<core_numeric_types>(input2_arg, workspace, image_loader_fun, process_input2);
            }

            if (!success2)
            {
                os << "Error: Memory variable not found or structurally incompatible type for input2: " << input2_arg << "\n";
            }
        };

        if (!dispatch_data_operation<master_data_types>(input1_arg, workspace, image_loader_fun, process_input1))
        {
            os << "Error: Memory variable not found or unsupported type for input1: " << input1_arg << "\n";
        }
    }

    //  sum function implementation
    constexpr void sum(
        Workspace& workspace,
        std::span<const std::string_view> args,
        std::ostream& os = std::cout)
    {
        auto transform_handler = make_meta_scalar_handler<1>(
            "sum [execution_policy] <input_data | $var> [output_var | $var]", 
            "sum", "Sum", 
            [](const auto& filtered_args, const std::string_view policy_str, std::ostream& os)
            {
                os << "Calculating sum of " << filtered_args[0];
                if (!std::ranges::empty(policy_str))
                {
                    os << " (Policy: " << policy_str << ")";
                }
                os << "...\n";

                return [policy_str, &os]<typename DataT>(DataT&& img) -> std::any
                {
                    // Helper to safely execute sum on the potentially casted image or generic container
                    auto process_sum_impl = [&]<typename T>(T&& actual_data) -> std::any
                    {
                        using DecayedT = std::remove_cvref_t<T>;
                        
                        auto exec_default = [&]() -> std::any
                        {
                            if constexpr (TinyDIP::is_Image<DecayedT>::value)
                            {
                                if constexpr (requires { TinyDIP::sum(std::forward<T>(actual_data)); })
                                {
                                    return TinyDIP::sum(std::forward<T>(actual_data));
                                }
                                else
                                {
                                    throw std::invalid_argument("Input image type does not support sum.");
                                    return std::any{};
                                }
                            }
                            else
                            {
                                using ValT = std::ranges::range_value_t<DecayedT>;
                                return std::accumulate(std::ranges::begin(actual_data), std::ranges::end(actual_data), ValT{});
                            }
                        };

                        auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                            requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                        {
                            if constexpr (TinyDIP::is_Image<DecayedT>::value)
                            {
                                if constexpr (requires { TinyDIP::sum(std::forward<ExecPolicy>(exec_policy), std::forward<T>(actual_data)); })
                                {
                                    return TinyDIP::sum(std::forward<ExecPolicy>(exec_policy), std::forward<T>(actual_data));
                                }
                                else
                                {
                                    if (!std::ranges::empty(policy_str))
                                    {
                                        os << "Warning: Execution policy requested but not supported for this image type/operation. Falling back to default.\n";
                                    }
                                    return exec_default();
                                }
                            }
                            else if constexpr (requires { std::reduce(std::forward<ExecPolicy>(exec_policy), std::ranges::begin(actual_data), std::ranges::end(actual_data)); })
                            {
                                return std::reduce(std::forward<ExecPolicy>(exec_policy), std::ranges::begin(actual_data), std::ranges::end(actual_data));
                            }
                            else
                            {
                                if (!std::ranges::empty(policy_str))
                                {
                                    os << "Warning: Execution policy requested but not supported for this data type/operation. Falling back to default.\n";
                                }
                                return exec_default();
                            }
                        };

                        return dispatch_policy_string(policy_str, exec_policy, exec_default, os);
                    };

                    if constexpr (std::same_as<std::remove_cvref_t<DataT>, TinyDIP::Image<TinyDIP::RGB>>)
                    {
                        // Explicitly cast to RGB_DOUBLE prior to calling process_sum_impl to prevent internal summation overflow
                        return process_sum_impl(TinyDIP::im2double(std::forward<DataT>(img)));
                    }
                    else
                    {
                        return process_sum_impl(std::forward<DataT>(img));
                    }
                };
            }
        );

        transform_handler(workspace, args, os);
    }

    //  transform_container template function implementation
	template <typename ImageLoaderFun = MetaImageIO::Loader>
    requires (std::invocable<ImageLoaderFun, const std::string_view, Workspace&>)
    constexpr void transform_container(
        Workspace& workspace,
        std::span<const std::string_view> args,
        const CommandRegistry& registry,
        std::ostream& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{})
    {
        std::string_view policy_str = "";
        std::vector<std::string_view> filtered_args{};
        filtered_args.reserve(std::ranges::size(args));

        constexpr std::array<std::string_view, 4> policies = { "seq", "par", "par_unseq", "unseq" };

        for (const auto& arg : args)
        {
            if (match_any(arg, policies))
            {
                policy_str = arg;
            }
            else
            {
                filtered_args.emplace_back(arg);
            }
        }

        if (std::ranges::size(filtered_args) < 3)
        {
            os << "Usage: transform_container [execution_policy] <input_container | $var> <output_container | $var> <command_name> [command_args...]\n";
            return;
        }

        const std::string_view input_arg = filtered_args[0];
        const std::string_view output_arg = filtered_args[1];
        const std::string_view cmd_name = filtered_args[2];
        
        std::vector<std::string_view> sub_args{};
        for(std::size_t i = 3; i < std::ranges::size(filtered_args); ++i)
        {
            sub_args.emplace_back(filtered_args[i]);
        }

        os << "Applying command '" << cmd_name << "' to elements of " << input_arg << "...\n";

        auto process_container = [&]<typename CandidateType>(CandidateType&& candidate) -> std::any
        {
            using DecayedT = std::remove_cvref_t<CandidateType>;

            if constexpr (is_vector_v<DecayedT> || is_deque_v<DecayedT> || is_list_v<DecayedT>)
            {
                if (std::ranges::empty(candidate))
                {
                    os << "Warning: Input container is empty. Output will be an empty container.\n";
                    workspace.store(output_arg.substr(1), std::vector<typename DecayedT::value_type>{});
                    return std::any{};
                }
                
                const std::size_t total_elements = std::ranges::size(candidate);
                std::vector<std::any> result_anys(total_elements);
                
                auto exec_default = [&]() -> std::any
                {
                    std::size_t idx = 0;
                    for(const auto& element : candidate)
                    {
                        const std::string temp_in = "__tc_in_" + std::to_string(idx);
                        const std::string temp_out = "__tc_out_" + std::to_string(idx);
                        
                        workspace.store(temp_in, element); 
                        
                        std::vector<std::string> local_args_str{};
                        if (!std::ranges::empty(policy_str)) 
                        {
                            local_args_str.emplace_back(std::string(policy_str));
                        }
                        local_args_str.emplace_back("$" + temp_in);
                        local_args_str.emplace_back("$" + temp_out);
                        for (const auto& sa : sub_args) 
                        {
                            local_args_str.emplace_back(std::string(sa));
                        }
                        
                        std::vector<std::string_view> local_args_sv{};
                        for (const auto& s : local_args_str) 
                        {
                            local_args_sv.emplace_back(s);
                        }
                        
                        std::stringstream ss{};
                        registry.execute(workspace, std::string(cmd_name), local_args_sv, ss);
                        
                        auto out_any = workspace.retrieve_any(temp_out);
                        if (out_any.has_value())
                        {
                            result_anys[idx] = out_any.value();
                        }
                        else
                        {
                            throw std::runtime_error("Command failed to produce output variable: $" + temp_out + "\nLog: " + ss.str());
                        }
                        
                        workspace.remove(temp_in);
                        workspace.remove(temp_out);
                        ++idx;
                    }
                    return std::any{};
                };

                auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                    requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                {
                    std::vector<typename DecayedT::value_type> elements(std::ranges::begin(candidate), std::ranges::end(candidate));
                    auto indices = std::views::iota(std::size_t{0}, total_elements);
                    
                    std::for_each(
                        std::forward<ExecPolicy>(exec_policy),
                        std::ranges::begin(indices),
                        std::ranges::end(indices),
                        [&](const std::size_t idx)
                        {
                            const std::string temp_in = "__tc_in_" + std::to_string(idx);
                            const std::string temp_out = "__tc_out_" + std::to_string(idx);
                            
                            workspace.store(temp_in, elements[idx]); 
                            
                            std::vector<std::string> local_args_str{};
                            if (!std::ranges::empty(policy_str)) 
                            {
                                local_args_str.emplace_back(std::string(policy_str));
                            }
                            local_args_str.emplace_back("$" + temp_in);
                            local_args_str.emplace_back("$" + temp_out);
                            for (const auto& sa : sub_args) 
                            {
                                local_args_str.emplace_back(std::string(sa));
                            }
                            
                            std::vector<std::string_view> local_args_sv{};
                            for (const auto& s : local_args_str) 
                            {
                                local_args_sv.emplace_back(s);
                            }
                            
                            std::stringstream ss{};
                            registry.execute(workspace, std::string(cmd_name), local_args_sv, ss);
                            
                            auto out_any = workspace.retrieve_any(temp_out);
                            if (out_any.has_value())
                            {
                                result_anys[idx] = out_any.value();
                            }
                            else
                            {
                                throw std::runtime_error("Command failed to produce output variable: $" + temp_out + "\nLog: " + ss.str());
                            }
                            
                            workspace.remove(temp_in);
                            workspace.remove(temp_out);
                        }
                    );
                    return std::any{};
                };

                try
                {
                    dispatch_policy_string(policy_str, exec_policy, exec_default, os);
                }
                catch (const std::exception& e)
                {
                    os << "Error during transform_container execution: " << e.what() << "\n";
                    return std::any{};
                }
                
                if (std::ranges::empty(result_anys) || !result_anys[0].has_value())
                {
                    os << "Error: Output results are empty or invalid.\n";
                    return std::any{};
                }

                bool reconstructed = false;
                auto try_reconstruct = [&]<typename OutT>() -> bool
                {
                    if (result_anys[0].type() == typeid(OutT))
                    {
                        std::vector<OutT> final_vec{};
                        final_vec.reserve(total_elements);
                        for (std::size_t i = 0; i < total_elements; ++i)
                        {
                            if (result_anys[i].type() != typeid(OutT))
                            {
                                throw std::runtime_error("Inconsistent output types detected during transformation.");
                            }
                            // Leverage std::move and std::any_cast<OutT&> to natively preserve zero-copy performance!
                            final_vec.emplace_back(std::move(std::any_cast<OutT&>(result_anys[i])));
                        }
                        workspace.store(output_arg.substr(1), std::move(final_vec));
                        os << "Successfully transformed container. Saved to " << output_arg << ".\n";
                        reconstructed = true;
                        return true;
                    }
                    return false;
                };

                using ReconstructibleTypes = tuple_cat_t<master_data_types, all_gaussian_params_types>; 
                
                if (!match_any_type<ReconstructibleTypes>(try_reconstruct))
                {
                    os << "Error: Unrecognized output type from transformation. Hash: " << result_anys[0].type().hash_code() << "\n";
                }

                return std::any{};
            }
            else
            {
                os << "Error: Input type [" << get_type_name<DecayedT>() << "] is not a supported container type for transformation.\n";
                return std::any{};
            }
        };

        using AllContainerTypes = tuple_cat_t<master_data_types, master_image_container_types>;

        if (!dispatch_data_operation<AllContainerTypes>(input_arg, workspace, image_loader_fun, process_container))
        {
            os << "Error: Memory variable not found or unsupported type.\n";
        }
    }
}

#endif //TINYDIP_MAIN_H
