/* Developed by Jimmy Hu */

#ifndef TINYDIP_BASIC_FUNCTIONS_H
#define TINYDIP_BASIC_FUNCTIONS_H

#include <algorithm>
#include <array>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <complex>
#include <concepts>
#include <coroutine>
#include <deque>
#include <execution>
#include <exception>
#ifdef __cpp_lib_format
#include <format>
#endif
#include <functional>
#include <future>
#if __cplusplus >= 202302L || _HAS_CXX23 
#include <generator>
#endif
#include <iostream>
#include <iterator>
#include <limits>
#include <list>
#include <map>
#include <memory_resource>
#include <mutex>
#include <numeric>
#include <optional>
#include <ranges>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>
#include <version>
#include "base_types.h"
//#define USE_BOOST_MULTIDIMENSIONAL_ARRAY
#ifdef USE_BOOST_MULTIDIMENSIONAL_ARRAY
#include <boost/multi_array.hpp>
#include <boost/multi_array/algorithm.hpp>
#include <boost/multi_array/base.hpp>
#include <boost/multi_array/collection_concept.hpp>
#endif

namespace TinyDIP
{
    //  Image class forward declaration
    template <typename ElementT>
    class Image;

    //  is_back_inserterable concept implementation
    //  Verifies that the container actually supports
    //  push_back as required by std::back_insert_iterator
    template<typename T>
    concept is_back_inserterable =
        std::ranges::range<T> and
        requires(T& x, std::ranges::range_value_t<T> v)
        {
            x.push_back(v);
            std::back_inserter(x);
        };

    //  is_inserterable concept implementation
    //  Verifies that the container actually supports
    //  two-argument insert as required by std::insert_iterator
    template<typename T>
    concept is_inserterable =
        std::ranges::range<T> and
        requires(T& x, std::ranges::range_value_t<T> v)
        {
            x.insert(std::ranges::end(x), v);
            std::inserter(x, std::ranges::end(x));
        };

    template<typename T>
    concept is_minusable = requires(T x) { x - x; };

    template<typename T1, typename T2>
    concept is_minusable2 = requires(T1 x1, T2 x2) { x1 - x2; };

    template<typename T>
    concept is_multiplicable = requires(T x)
    {
        x * x;
    };

    template<typename T>
    concept is_divisible = requires(T x)
    {
        x / x;
    };

    #ifdef USE_BOOST_MULTIDIMENSIONAL_ARRAY
    template<typename T>
    concept is_multi_array = requires(T x)
    {
        x.num_dimensions();
        x.shape();
        boost::multi_array(x);
    };

    template<typename T1, typename T2>
    concept is_multi_array_dimensionality_equal =
    is_multi_array<T1> && is_multi_array<T2> && requires(T1 x, T2 y)
    {
        T1::dimensionality == T2::dimensionality;
    };
    #endif

    template<typename T1, typename T2>
    concept is_std_powable = requires(T1 x1, T2 x2)
    {
        std::pow(x1, x2);
    };

    //  Reference: https://stackoverflow.com/a/64287611/6667035
    template <typename T>
    struct is_complex : std::false_type {};

    template <typename T>
    struct is_complex<std::complex<T>> : std::true_type {};

    //  Reference: https://stackoverflow.com/a/48458312/6667035
    template <typename>
    struct is_tuple : std::false_type {};

    template <typename ...T>
    struct is_tuple<std::tuple<T...>> : std::true_type {};

    //  is_MultiChannel struct implementation
    template <typename>
    struct is_MultiChannel : std::false_type {};

    template <std::size_t N, typename T>
    struct is_MultiChannel<MultiChannel<T, N>> : std::true_type {};

    template <typename T> struct get_deep_scalar { using type = std::remove_cvref_t<T>; };
    template <typename T> struct get_deep_scalar<std::complex<T>> { using type = typename get_deep_scalar<T>::type; };
    template <typename T> struct get_deep_scalar<TinyDIP::Image<T>> { using type = typename get_deep_scalar<T>::type; };
    template <typename T, std::size_t N> struct get_deep_scalar<TinyDIP::MultiChannel<T, N>> { using type = typename get_deep_scalar<T>::type; };
    template <typename T, typename A> struct get_deep_scalar<std::vector<T, A>> { using type = typename get_deep_scalar<T>::type; };
    template <typename T, typename A> struct get_deep_scalar<std::deque<T, A>> { using type = typename get_deep_scalar<T>::type; };
    template <typename T, typename A> struct get_deep_scalar<std::list<T, A>> { using type = typename get_deep_scalar<T>::type; };
    template <typename T, std::size_t N> struct get_deep_scalar<std::array<T, N>> { using type = typename get_deep_scalar<T>::type; };

    template <typename T> using get_deep_scalar_t = typename get_deep_scalar<std::remove_cvref_t<T>>::type;

    // ------------------------------------------------------------------------------------
    //  Unsigned & bool & complex Type Detection Traits (Reusing get_deep_scalar_t)
    // ------------------------------------------------------------------------------------

    template <typename T>
    struct is_unsigned_data
        : std::bool_constant<
              std::is_unsigned_v<get_deep_scalar_t<T>> ||
              std::is_same_v<get_deep_scalar_t<T>, TinyDIP::RGB> ||
              std::is_same_v<get_deep_scalar_t<T>, TinyDIP::YCbCr>> {};

    template <typename T> inline constexpr bool is_unsigned_data_v = is_unsigned_data<T>::value;

    template <typename T>
    struct is_bool_data : std::is_same<get_deep_scalar_t<T>, bool> {};

    template <typename T> inline constexpr bool is_bool_data_v = is_bool_data<T>::value;

    template <typename T> struct is_complex_data : std::false_type {};
    template <typename T> struct is_complex_data<std::complex<T>> : std::true_type {};
    template <typename T> struct is_complex_data<TinyDIP::Image<T>> : is_complex_data<T> {};
    template <typename T, std::size_t N> struct is_complex_data<TinyDIP::MultiChannel<T, N>> : is_complex_data<T> {};
    template <typename T, typename A> struct is_complex_data<std::vector<T, A>> : is_complex_data<T> {};
    template <typename T, typename A> struct is_complex_data<std::deque<T, A>> : is_complex_data<T> {};
    template <typename T, typename A> struct is_complex_data<std::list<T, A>> : is_complex_data<T> {};
    template <typename T, std::size_t N> struct is_complex_data<std::array<T, N>> : is_complex_data<T> {};

    template <typename T> inline constexpr bool is_complex_data_v = is_complex_data<T>::value;

    //  Direct Element Type Detection Trait (preserves MultiChannel, RGB, and std::complex pixel types)
    template <typename T> struct get_element_type { using type = std::remove_cvref_t<T>; };
    template <typename T> struct get_element_type<TinyDIP::Image<T>> { using type = T; };
    template <typename T, typename A> struct get_element_type<std::vector<T, A>> { using type = T; };
    template <typename T, typename A> struct get_element_type<std::deque<T, A>> { using type = T; };
    template <typename T, typename A> struct get_element_type<std::list<T, A>> { using type = T; };
    template <typename T, std::size_t N> struct get_element_type<std::array<T, N>> { using type = T; };

    template <typename T> using get_element_type_t = typename get_element_type<std::remove_cvref_t<T>>::type;

    //  complex_or_floating_point concept implementation
    template <typename T>
    concept complex_or_floating_point =
        std::floating_point<T> ||
        (is_complex_data_v<T> && std::floating_point<typename T::value_type>);

    // ------------------------------------------------------------------------------------
    //  Scalar Extraction Trait (Reuses get_underlying_real_type from base_types.h)
    // ------------------------------------------------------------------------------------

    template <typename T>
    using get_scalar_type = get_underlying_real_type<std::remove_cvref_t<T>>;

    template <typename T>
    using get_scalar_type_t = typename get_scalar_type<T>::type;

    template <typename, typename>
    struct check_tuple_element_type {};

    template <typename TargetType, typename ...ElementT>
    struct check_tuple_element_type<TargetType, std::tuple<ElementT...>>
        : std::bool_constant<(std::is_same_v<ElementT, TargetType> || ...)>
    {
    };

    // Single-type recursive_unwrap_type implementation
    template<std::size_t unwrap_level, typename T>
    struct recursive_unwrap_type
    {
    };

    // Base case: unwrap_level is 0
    template<typename T>
    struct recursive_unwrap_type<0, T>
    {
        using type = T;
    };

    // Recursive step: unwrap_level > 0 for any input_range
    template<std::size_t unwrap_level, std::ranges::input_range Range>
    requires (
        (unwrap_level > 0) and
        requires
        {
            typename recursive_unwrap_type<
                unwrap_level - 1,
                std::ranges::range_value_t<Range>
            >::type;
        }
    )
    struct recursive_unwrap_type<unwrap_level, Range>
    {
        using type = typename recursive_unwrap_type<
            unwrap_level - 1,
            std::ranges::range_value_t<Range>
        >::type;
    };

    template<std::size_t unwrap_level, typename T>
    using recursive_unwrap_type_t = typename recursive_unwrap_type<unwrap_level, T>::type;

    //  Concept verifying that one or more types can all be unwrapped to unwrap_level
    template<std::size_t unwrap_level, typename... Ts>
    concept recursively_unwrappable =
        (sizeof...(Ts) > 0) and
        (requires { typename recursive_unwrap_type_t<unwrap_level, Ts>; } and ...);

    // Multi-type unwrapping struct returning a std::tuple of all unwrapped types
    template<std::size_t unwrap_level, typename... Ts>
    requires recursively_unwrappable<unwrap_level, Ts...>
    struct recursive_unwrap_types
    {
        using type = std::tuple<recursive_unwrap_type_t<unwrap_level, Ts>...>;
    };

    template<std::size_t unwrap_level, typename... Ts>
    using recursive_unwrap_types_t = typename recursive_unwrap_types<unwrap_level, Ts...>::type;

    // Realistic use case: Checking if an N-ary functor is invocable at a given unwrap_level
    template<std::size_t unwrap_level, typename F, typename... Args>
    concept recursive_invocable =
        recursively_unwrappable<unwrap_level, Args...> and
        std::invocable<F, recursive_unwrap_type_t<unwrap_level, Args>...>;

    //  recursive_regular_invocable concept implementation
    template<std::size_t unwrap_level, typename F, typename... Args>
    concept recursive_regular_invocable =
        recursive_invocable<unwrap_level, F, Args...> and
        std::regular_invocable<F, recursive_unwrap_type_t<unwrap_level, Args>...>;
    
    // Helper trait to rebind allocator or dependent arguments inside RestArgs...
    template<typename Arg, typename OldType, typename NewType>
    struct rebind_container_arg
    {
        using type = Arg;
    };

    template<typename Alloc, typename OldType, typename NewType>
    requires (std::is_class_v<Alloc> && requires
    {
        typename std::allocator_traits<Alloc>::template rebind_alloc<NewType>;
    })
    struct rebind_container_arg<Alloc, OldType, NewType>
    {
        using type =
            typename std::allocator_traits<Alloc>::template rebind_alloc<NewType>;
    };

    //  rebind_container struct implementation
    //  Replaces the value_type of a container while preserving its outer template structure
    template<typename Container, typename NewType>
    struct rebind_container;

    //  Specialization for standard type-parameterized containers
    // (e.g., std::vector, std::deque, std::list)
    template<
        template<typename...> class Container,
        typename OldType,
        typename... RestArgs,
        typename NewType
    >
    struct rebind_container<Container<OldType, RestArgs...>, NewType>
    {
        using type = Container<
            NewType,
            typename rebind_container_arg<RestArgs, OldType, NewType>::type...
        >;
    };

    //  Specialization for fixed-size NTTP containers
    // (e.g., std::array<T, N>, MultiChannel<T, N>)
    template<
        template<typename, std::size_t> class Container,
        typename OldType,
        std::size_t N,
        typename NewType
    >
    struct rebind_container<Container<OldType, N>, NewType>
    {
        using type = Container<NewType, N>;
    };

    template<typename Container, typename NewType>
    using rebind_container_t =
        typename rebind_container<std::remove_cvref_t<Container>, NewType>::type;

    //  rebindable_range concept definition
    template<typename Range, typename NewType>
    concept rebindable_range =
        std::ranges::input_range<Range> and
        requires
        {
            typename rebind_container_t<Range, NewType>;
        };

    //  recursive_variadic_invoke_result struct implementation (Unified C++20 Concept version)
    template<std::size_t unwrap_level, typename F, typename T1, typename... Ts>
    struct recursive_variadic_invoke_result { };

    //  Base case: unwrap_level is 0
    template<typename F, typename T1, typename... Ts>
    requires(recursive_invocable<0, F, T1, Ts...>)
    struct recursive_variadic_invoke_result<0, F, T1, Ts...>
    {
        using type = std::invoke_result_t<F, T1, Ts...>;
    };

    //  Recursive step: unwrap_level > 0
    template<
        std::size_t unwrap_level,
        std::copy_constructible F,
        std::ranges::input_range Range1,
        std::ranges::input_range... RestRanges
    >
    requires (
        (unwrap_level > 0) and
        recursive_invocable<unwrap_level, F, Range1, RestRanges...> and
        rebindable_range<
            Range1,
            typename recursive_variadic_invoke_result<
                unwrap_level - 1,
                F,
                std::ranges::range_value_t<Range1>,
                std::ranges::range_value_t<RestRanges>...
            >::type
        >
    )
    struct recursive_variadic_invoke_result<unwrap_level, F, Range1, RestRanges...>
    {
        using inner_result_t = typename recursive_variadic_invoke_result<
            unwrap_level - 1,
            F,
            std::ranges::range_value_t<Range1>,
            std::ranges::range_value_t<RestRanges>...
        >::type;

        using type = rebind_container_t<Range1, inner_result_t>;
    };

    template<std::size_t unwrap_level, std::copy_constructible F, typename T1, typename... Ts>
    using recursive_variadic_invoke_result_t = typename recursive_variadic_invoke_result<unwrap_level, F, T1, Ts...>::type;

    //  recursive_invoke_result alias implementation (Merged into recursive_variadic_invoke_result)
    template<std::size_t unwrap_level, std::copy_constructible F, typename T>
    using recursive_invoke_result = recursive_variadic_invoke_result<unwrap_level, F, T>;

    template<std::size_t unwrap_level, std::copy_constructible F, typename T>
    using recursive_invoke_result_t =
        recursive_variadic_invoke_result_t<unwrap_level, F, T>;

    //  recursive_array_invoke_result alias implementation
    //  (Merged into recursive_variadic_invoke_result)
    template<
        std::size_t unwrap_level,
        typename F,
        template<class, std::size_t> class Container,
        typename T,
        std::size_t N,
        typename... Ts
    >
    using recursive_array_invoke_result =
        recursive_variadic_invoke_result<unwrap_level, F, Container<T, N>, Ts...>;

    template<
        std::size_t unwrap_level,
        typename F,
        template<class, std::size_t> class Container,
        typename T,
        std::size_t N,
        typename... Ts
    >
    using recursive_array_invoke_result_t =
        recursive_variadic_invoke_result_t<unwrap_level, F, Container<T, N>, Ts...>;

    //  Reference: https://stackoverflow.com/a/58067611/6667035
    template <typename T>
    concept arithmetic = std::integral<T> or std::floating_point<T> or is_complex<T>::value;

    constexpr bool is_integer()
    {
        return false;
    }

    //  Reference: https://codereview.stackexchange.com/q/288432/231235
    template<std::floating_point T>
    constexpr bool is_integer(const T input)
    {
        T integer_part;
        return std::modf(input, &integer_part) == T{};
    }

    template<std::integral T>
    constexpr bool is_integer(const T input)
    {
        return true;
    }

    #ifdef USE_BOOST_MULTIDIMENSIONAL_ARRAY
    namespace multi_array_detail
    {
        template<is_multi_array T1, is_multi_array T2, typename ElemBinaryOp>
        requires (is_multi_array_dimensionality_equal<T1, T2> &&
                  std::copy_constructible<ElemBinaryOp> &&
                  std::invocable<const ElemBinaryOp&, decltype(std::declval<const T1&>()[0]), decltype(std::declval<const T2&>()[0])>)
        constexpr auto apply_multi_array_binary(const T1& input1, const T2& input2, const ElemBinaryOp op)
        {
            if (input1.num_dimensions() != input2.num_dimensions())
                throw std::logic_error("Array dimensions are different");
            if (*input1.shape() != *input2.shape())
                throw std::logic_error("Array shapes are different");
            boost::multi_array output(input1);
            for (decltype(+input1.shape()[0]) i = 0; i < input1.shape()[0]; ++i)
                output[i] = std::invoke(op, input1[i], input2[i]);
            return output;
        }
    }

    //  Multiplication
    template<typename T1, typename T2>
    requires(std::invocable<std::multiplies<>, const T1&, const T2&>)
    constexpr auto element_wise_multiplication(const T1& input1, const T2& input2)
    {
        return input1 * input2;
    }

    template<is_multi_array T1, is_multi_array T2>
    requires (is_multi_array_dimensionality_equal<T1, T2>)
    constexpr auto element_wise_multiplication(const T1& input1, const T2& input2)
    {
        return multi_array_detail::apply_multi_array_binary(
            input1,
            input2,
            [](const auto& a, const auto& b) { return element_wise_multiplication(a, b); }
        );
    }

    //  Division
    template<is_divisible T1, is_divisible T2>
    constexpr auto element_wise_division(const T1& input1, const T2& input2)
    {
        if (input2 == 0)
            throw std::logic_error("Divide by zero exception");     //  Handle the case of dividing by zero exception
        return input1 / input2;
    }

    template<is_multi_array T1, is_multi_array T2>
    requires (is_multi_array_dimensionality_equal<T1, T2>)
    constexpr auto element_wise_division(const T1& input1, const T2& input2)
    {
        if (input1.num_dimensions() != input2.num_dimensions())     //  Dimensions are different, unable to perform element-wise add operation
            throw std::logic_error("Array dimensions are different");
        if (*input1.shape() != *input2.shape())                     //  Shapes are different, unable to perform element-wise add operation
            throw std::logic_error("Array shapes are different");
        boost::multi_array output(input1);                          //  drawback to be improved: avoiding copying whole input1 array into output, but with appropriate memory allocation
        for (decltype(+input1.shape()[0]) i = 0; i < input1.shape()[0]; ++i)
            output[i] = element_wise_division(input1[i], input2[i]);
        return output;
    }
    #endif
    
    //  print_tuple template function implementation
    //  Copy from https://stackoverflow.com/a/41171552
    template<class TupType, std::size_t... I>
    void print_tuple(const TupType& _tup, std::index_sequence<I...>)
    {
        std::cout << "(";
        #ifdef __cpp_lib_format
        (..., (std::cout << (I == 0 ? "" : ", ") << std::format("{}", std::get<I>(_tup))));
        #else
        (..., (std::cout << (I == 0 ? "" : ", ") << std::get<I>(_tup)));
        #endif
        std::cout << ")\n";
    }

    //  print_tuple template function implementation
    template<class... T>
    void print_tuple(const std::tuple<T...>& _tup)
    {
        print_tuple(_tup, std::make_index_sequence<sizeof...(T)>());
    }

    //  recursive_depth_to template function implementation
    //  Unified single-function implementation using if constexpr
    template<typename T_Base, typename T, typename... Rest>
    constexpr std::size_t recursive_depth_to()
    {
        if constexpr (sizeof...(Rest) > 0)
        {
            return std::min({
                recursive_depth_to<T_Base, T>(),
                recursive_depth_to<T_Base, Rest>()...
            });
        }
        else if constexpr (
            std::ranges::input_range<T> and
            not std::same_as<std::remove_cvref_t<T>, std::remove_cvref_t<T_Base>>
        )
        {
            return recursive_depth_to<T_Base, std::ranges::range_value_t<T>>() + std::size_t{ 1 };
        }
        else
        {
            return std::size_t{ 0 };
        }
    }

    //  recursive_depth template function implementation
    //  Delegates directly to recursive_depth_to with void as an unreachable base type
    template<typename T, typename... Rest>
    constexpr std::size_t recursive_depth()
    {
        return recursive_depth_to<void, T, Rest...>();
    }

    //  recursive_project_invocable concept implementation (Non-recursive C++20 version)
    template<std::size_t unwrap_level, typename Proj, typename F, typename... Args>
    concept recursive_project_invocable =
        recursive_invocable<unwrap_level, Proj, Args...> and
        std::invocable<
            F,
            std::invoke_result_t<Proj, recursive_unwrap_type_t<unwrap_level, Args>...>
        >;

    //  recursive_regular_project_invocable concept implementation
    template<std::size_t unwrap_level, typename Proj, typename F, typename... Args>
    concept recursive_regular_project_invocable =
        recursive_regular_invocable<unwrap_level, Proj, Args...> and
        std::regular_invocable<
            F,
            std::invoke_result_t<Proj, recursive_unwrap_type_t<unwrap_level, Args>...>
        >;

    //  is_recursive_invocable template function implementation (Backward-compatible wrapper)
    template<std::size_t unwrap_level, class F, class... Args>
    static constexpr bool is_recursive_invocable() noexcept
    {
        return recursive_invocable<unwrap_level, F, Args...>;
    }

    //  is_recursive_project_invocable template function implementation
    //  (Backward-compatible wrapper)
    template<std::size_t unwrap_level, class Proj, class F, class... Args>
    static constexpr bool is_recursive_project_invocable() noexcept
    {
        return recursive_project_invocable<unwrap_level, Proj, F, Args...>;
    }

    /*  recursive_all_of template function implementation with unwrap level
    */
    template<std::size_t unwrap_level, class T, class Proj = std::identity, class UnaryPredicate>
    requires(   recursive_project_invocable<unwrap_level, Proj, UnaryPredicate, T>)
    constexpr auto recursive_all_of(T&& value, UnaryPredicate&& p, Proj&& proj = {}) {
        if constexpr (unwrap_level > 0)
        {
            return std::ranges::all_of(value, [&](auto&& element) {
                return recursive_all_of<unwrap_level - 1>(element, p, proj);
            });
        }
        else
        {
            return std::invoke(p, std::invoke(proj, value));
        }
    }

    /*  recursive_find template function implementation with unwrap level
    */
    template<std::size_t unwrap_level, class R, class T, class Proj = std::identity>
    requires(recursive_invocable<unwrap_level, Proj, R>)
    constexpr auto recursive_find(R&& range, T&& target, Proj&& proj = {})
    {
        if constexpr (unwrap_level)
        {
            return std::ranges::find_if(range, [&](auto& element) {
                return recursive_find<unwrap_level - 1>(element, target, proj);
            }) != std::ranges::end(range);
        }
        else
        {
            return target == std::invoke(proj, range);
        }
    }

    /*  recursive_find template function implementation with unwrap level, execution policy
    */
    template<std::size_t unwrap_level, class ExecutionPolicy, class R, class T, class Proj = std::identity>
    requires(recursive_invocable<unwrap_level, Proj, R>&&
            std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr auto recursive_find(ExecutionPolicy&& execution_policy, R&& range, T&& target, Proj&& proj = {})
    {
        if constexpr (unwrap_level)
        {
            return std::find_if(std::forward<ExecutionPolicy>(execution_policy),
                        std::ranges::begin(range),
                        std::ranges::end(range),
                        [&](auto& element) {
                return recursive_find<unwrap_level - 1>(std::forward<ExecutionPolicy>(execution_policy), element, target, proj);
            }) != std::ranges::end(range);
        }
        else
        {
            return target == std::invoke(proj, range);
        }
    }

    /*  recursive_find_if template function implementation with unwrap level
    */
    template<std::size_t unwrap_level, class T, class Proj = std::identity, class UnaryPredicate>
    requires(   recursive_project_invocable<unwrap_level, Proj, UnaryPredicate, T>)
    constexpr auto recursive_find_if(T&& value, UnaryPredicate&& p, Proj&& proj = {}) {
        if constexpr (unwrap_level > 0)
        {
            return std::ranges::find_if(value, [&](auto& element) {
                return recursive_find_if<unwrap_level - 1>(element, p, proj);
            }) != std::ranges::end(value);
        }
        else
        {
            return std::invoke(p, std::invoke(proj, value));
        }
    }

    //  recursive_any_of template function implementation with unwrap level
    template<std::size_t unwrap_level, class T, class Proj = std::identity, class UnaryPredicate>
    requires(recursive_project_invocable<unwrap_level, Proj, UnaryPredicate, T>)
    constexpr auto recursive_any_of(T&& value, UnaryPredicate&& p, Proj&& proj = {})
    {
        return recursive_find_if<unwrap_level>(value, p, proj);
    }
    
    //  recursive_none_of template function implementation with unwrap level
    template<std::size_t unwrap_level, class T, class Proj = std::identity, class UnaryPredicate>
    constexpr auto recursive_none_of(T&& value, UnaryPredicate&& p, Proj&& proj = {})
    {
        return !recursive_any_of<unwrap_level>(value, p, proj);
    }

    template<std::size_t index = 1, typename Arg, typename... Args>
    constexpr static auto& get_from_variadic_template(const Arg& first, const Args&... inputs)
    {
        if constexpr (index > 1)
            return get_from_variadic_template<index - 1>(inputs...);
        else
            return first;
    }

    //  first_of template function implementation
    template<typename... Args>
    constexpr static auto& first_of(const Args&... inputs) {
        return get_from_variadic_template<1>(inputs...);
    }

    template<std::size_t, typename, typename...>
    struct get_from_variadic_template_struct { };

    template<typename T1, typename... Ts>
    struct get_from_variadic_template_struct<1, T1, Ts...>
    {
        using type = T1;
    };

    template<std::size_t index, typename T1, typename... Ts>
    requires ( requires { typename get_from_variadic_template_struct<index - 1, Ts...>::type; })
    struct get_from_variadic_template_struct<index, T1, Ts...>
    {
        using type = typename get_from_variadic_template_struct<index - 1, Ts...>::type;
    };

    template<std::size_t index, typename... Ts>
    using get_from_variadic_template_t = typename get_from_variadic_template_struct<index, Ts...>::type;

    //  recursive_count implementation

    //  recursive_count implementation (the version with unwrap_level)
    template<std::size_t unwrap_level, class T>
    requires(unwrap_level <= recursive_depth<T>())
    constexpr auto recursive_count(const T& input, const auto& target)
    {
        if constexpr (unwrap_level > 0)
        {
            return std::transform_reduce(std::ranges::cbegin(input), std::ranges::cend(input), std::size_t{}, std::plus<std::size_t>(), [&target](auto&& element) {
                return recursive_count<unwrap_level - 1>(element, target);
                });
        }
        else
        {
            return (input == target) ? 1 : 0;
        }
    }

    //  recursive_count implementation (the version with unwrap_level and execution policy)
    template<class ExPo, std::size_t unwrap_level, class T>
    requires(unwrap_level <= recursive_depth<T>() &&
             std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr auto recursive_count(ExPo execution_policy, const T& input, const auto& target)
    {
        if constexpr (unwrap_level > 0)
        {
            return std::transform_reduce(std::ranges::cbegin(input), std::ranges::cend(input), std::size_t{}, std::plus<std::size_t>(), [&target](auto&& element) {
                return recursive_count<unwrap_level - 1>(element, target);
                });
        }
        else
        {
            return (input == target) ? 1 : 0;
        }
    }

    template<typename Pred, typename T>
    static constexpr bool is_auto_recursive_predicate()
    {
        if constexpr (std::predicate<Pred, const T&>)
        {
            return true;
        }
        else if constexpr (std::ranges::input_range<T>)
        {
            return is_auto_recursive_predicate<Pred, std::ranges::range_value_t<T>>();
        }
        else
        {
            return false;
        }
    }

    //  recursive_count_if implementation
    template<typename T, typename Pred>
    requires(is_auto_recursive_predicate<Pred, T>())
    constexpr std::size_t recursive_count_if(const T& input, const Pred& predicate)
    {
        if constexpr (std::predicate<Pred, const T&>)
        {
            return std::invoke(predicate, input) ? std::size_t{ 1 } : std::size_t{ 0 };
        }
        else
        {
            return std::transform_reduce(
                std::ranges::cbegin(input),
                std::ranges::cend(input),
                std::size_t{ 0 },
                std::plus<std::size_t>{},
                [&predicate](const auto& element)
                {
                    return recursive_count_if(element, predicate);
                }
            );
        }
    }

    //  recursive_count_if implementation (with execution policy)
    template<class ExecutionPolicy, typename T, typename Pred>
    requires (
        std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> and
        is_auto_recursive_predicate<Pred, T>()
    )
    constexpr std::size_t recursive_count_if(
        ExecutionPolicy&& execution_policy,
        const T& input,
        const Pred& predicate
    )
    {
        if constexpr (std::predicate<Pred, const T&>)
        {
            return std::invoke(predicate, input) ? std::size_t{ 1 } : std::size_t{ 0 };
        }
        else if constexpr (std::ranges::forward_range<const T>)
        {
            return std::transform_reduce(
                std::forward<ExecutionPolicy>(execution_policy),
                std::ranges::cbegin(input),
                std::ranges::cend(input),
                std::size_t{ 0 },
                std::plus<std::size_t>{},
                [&execution_policy, &predicate](const auto& element)
                {
                    return recursive_count_if(execution_policy, element, predicate);
                }
            );
        }
        else
        {
            return recursive_count_if(input, predicate);
        }
    }

    //  recursive_count_if implementation (the version with unwrap_level)
    template<std::size_t unwrap_level, typename T, typename Pred>
    requires (
        (unwrap_level <= recursive_depth<T>()) and
        recursive_invocable<unwrap_level, Pred, const T&>
    )
    constexpr std::size_t recursive_count_if(const T& input, const Pred& predicate)
    {
        if constexpr (unwrap_level == 0)
        {
            return std::invoke(predicate, input) ? std::size_t{ 1 } : std::size_t{ 0 };
        }
        else if constexpr (unwrap_level == 1)
        {
            return static_cast<std::size_t>(
                std::ranges::count_if(input, predicate)
            );
        }
        else
        {
            return std::transform_reduce(
                std::ranges::cbegin(input),
                std::ranges::cend(input),
                std::size_t{ 0 },
                std::plus<std::size_t>{},
                [&predicate](const auto& element)
                {
                    return recursive_count_if<unwrap_level - 1>(element, predicate);
                }
            );
        }
    }

    //  recursive_count_if template function implementation (the version with unwrap_level and execution policy)
    template<std::size_t unwrap_level, class ExecutionPolicy, typename T, typename Pred>
    requires (
        std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> and
        (unwrap_level <= recursive_depth<T>()) and
        recursive_invocable<unwrap_level, Pred, const T&>
    )
    constexpr std::size_t recursive_count_if(
        ExecutionPolicy&& execution_policy,
        const T& input,
        const Pred& predicate
    )
    {
        if constexpr (unwrap_level == 0)
        {
            return std::invoke(predicate, input) ? std::size_t{ 1 } : std::size_t{ 0 };
        }
        else if constexpr (unwrap_level == 1 and std::ranges::forward_range<const T>)
        {
            return static_cast<std::size_t>(
                std::count_if(
                    std::forward<ExecutionPolicy>(execution_policy),
                    std::ranges::cbegin(input),
                    std::ranges::cend(input),
                    predicate
                )
            );
        }
        else if constexpr (unwrap_level > 1 and std::ranges::forward_range<const T>)
        {
            return std::transform_reduce(
                std::forward<ExecutionPolicy>(execution_policy),
                std::ranges::cbegin(input),
                std::ranges::cend(input),
                std::size_t{ 0 },
                std::plus<std::size_t>{},
                [&execution_policy, &predicate](const auto& element)
                {
                    return recursive_count_if<unwrap_level - 1>(
                        execution_policy,
                        element,
                        predicate
                    );
                }
            );
        }
        else
        {
            return recursive_count_if<unwrap_level>(input, predicate);
        }
    }

    //  batch_recursive_count_if implementation (the version with unwrap_level)
    template<std::size_t unwrap_level = 1, std::ranges::range T, class Pred1>
    requires(unwrap_level <= recursive_depth<T>())
    constexpr auto batch_recursive_count_if(const T& input, const Pred1& predicate1)
    {
        std::vector<decltype(recursive_count_if<unwrap_level>(input, predicate1))> output;
        output.push_back(recursive_count_if<unwrap_level>(input, predicate1));
        return output;
    }

    template<std::size_t unwrap_level = 1, std::ranges::range T, class Pred1, class... Preds>
    requires(unwrap_level <= recursive_depth<T>())
    constexpr auto batch_recursive_count_if(const T& input, const Pred1& predicate1, const Preds&... predicates)
    {
        auto output1 = batch_recursive_count_if<unwrap_level>(input, predicate1);
        auto output2 = batch_recursive_count_if<unwrap_level>(input, predicates...);
        output1.insert(std::ranges::cend(output1), std::ranges::cbegin(output2), std::ranges::cend(output2));
        return output1;
    }

    //  recursive_max template function implementation
    template<class T, class Proj = std::identity,
             std::indirect_strict_weak_order<std::projected<const T*, Proj>> Comp = std::ranges::less>
    requires(!std::ranges::input_range<T>)
    [[nodiscard]] constexpr T recursive_max(const T inputNumber, Comp comp = {}, Proj proj = {})
    {
        return std::invoke(proj, inputNumber);
    }

    template<std::ranges::input_range T, class Proj = std::identity,
             std::indirect_strict_weak_order<std::projected<const T*, Proj>> Comp = std::ranges::less>
    [[nodiscard]] constexpr auto recursive_max(const T& numbers, Comp comp = {}, Proj proj = {})
    {
        auto output = recursive_max(numbers.at(0), comp, proj);
        for (auto& element : numbers)
        {
            output = std::ranges::max(
                output,
                recursive_max(element, comp, proj),
                comp,
                proj);
        }
        return output;
    }

    //  recursive_min template function implementation
    template<class T, class Proj = std::identity,
             std::indirect_strict_weak_order<
             std::projected<const T*, Proj>> Comp = std::ranges::less>
    requires(!std::ranges::input_range<T>)          //  non-range overloading
    static inline T recursive_min(T inputNumber, Comp comp = {}, Proj proj = {})
    {
        return std::invoke(proj, inputNumber);
    }

    template<std::ranges::input_range T, class Proj = std::identity,
             std::indirect_strict_weak_order<
             std::projected<const T*, Proj>> Comp = std::ranges::less>
    static inline auto recursive_min(const T& numbers, Comp comp = {}, Proj proj = {})
    {
        auto output = recursive_min(numbers.at(0), comp, proj);
        for (auto& element : numbers)
        {
            output = std::ranges::min(
                output,
                recursive_min(element, comp, proj),
                comp,
                proj);
        }
        return output;
    }

    //  recursive_print template function implementation
    template<typename T>
    constexpr void recursive_print(const T& input, const std::size_t level = 0)
    {
        #ifdef __cpp_lib_format
        std::cout << std::string(level, ' ') << std::format("{}", input) << '\n';
        #else
        std::cout << std::string(level, ' ') << input << '\n';
        #endif
    }

    template<std::ranges::input_range Range>
    constexpr void recursive_print(const Range& input, const std::size_t level = 0)
    {
        std::cout << std::string(level, ' ') << "Level " << level << ":" << std::endl;
        std::ranges::for_each(input, [level](auto&& element) {
            recursive_print(element, level + 1);
        });
    }

    //  RecursiveSizeCalculator struct implementation
    //  Default functor with call operator for recursive size accumulation
    struct RecursiveSizeCalculator
    {
        template<typename ElementT>
        constexpr auto operator()(const ElementT& element) const;
    };

    //  recursive_size template function implementation (Unified automatic unwrapping)
    /*
    * Usage:
    const std::vector<std::array<int, 4>> mixed_nested{
        std::array<int, 4>{ 1, 2, 3, 4 },
        std::array<int, 4>{ 5, 6, 7, 8 }
    };

    TinyDIP::recursive_size(mixed_nested); //    output is 8
    * 
    */
    template<typename T>
    constexpr std::size_t recursive_size(const T& input)
    {
        if constexpr (not std::ranges::input_range<T>)
        {
            return std::size_t{ 1 };
        }
        else if constexpr (not std::ranges::input_range<std::ranges::range_value_t<T>>)
        {
            if constexpr (std::ranges::sized_range<const T>)
            {
                return std::ranges::size(input);
            }
            else
            {
                return static_cast<std::size_t>(std::ranges::distance(input));
            }
        }
        else
        {
            return std::transform_reduce(
                std::ranges::cbegin(input),
                std::ranges::cend(input),
                std::size_t{ 0 },
                std::plus<std::size_t>{},
                RecursiveSizeCalculator{}
            );
        }
    }

    template<typename ElementT>
    constexpr auto RecursiveSizeCalculator::operator()(const ElementT& element) const
    {
        return recursive_size(element);
    }

    //  recursive_size template function implementation (with unwrap_level)
    template<std::size_t unwrap_level, std::ranges::input_range T>
    requires(unwrap_level <= recursive_depth<T>())
    constexpr auto recursive_size(const T& input)
    {
        if constexpr (unwrap_level == 0)
        {
            return std::size_t{ 1 };
        }
        else if constexpr (unwrap_level > 1)
        {
            if (std::ranges::empty(input))
            {
                return std::size_t{ 0 };
            }
            return recursive_size<unwrap_level - 1>(*std::ranges::cbegin(input));
        }
        else
        {
            if constexpr (std::ranges::sized_range<const T>)
            {
                return std::ranges::size(input);
            }
            else
            {
                return static_cast<std::size_t>(std::ranges::distance(input));
            }
        }
    }
    
    /*  recursive_reduce_all template function performs operation on input container exhaustively
    */
    template<arithmetic T>
    constexpr auto recursive_reduce_all(const T& input)
    {
        return input;
    }

    //  recursive_reduce template function implementation
    //  Reference: https://codereview.stackexchange.com/a/251310/231235
    template<std::size_t unwrap_level = 1, class T, class ValueType, class Function = std::plus<ValueType>>
    constexpr auto recursive_reduce(const T& input, ValueType init, const Function& f = std::plus<ValueType>())
    {
        if constexpr (unwrap_level > 0)
        {
            for (const auto& element : input) {
                init = recursive_reduce<unwrap_level - 1>(element, init, f);
            }
            return init;
        }
        else
        {
            return std::invoke(f, init, input);
        }
    }

    template<typename T>
    concept is_recursive_reduceable = requires(T x)
    {
        recursive_reduce(x, T{});
    };

    template<typename T>
    concept is_recursive_sizeable = requires(T x)
    {
        recursive_size(x);
    };

    //  arithmetic_mean implementation
    template<class T = double, is_recursive_sizeable Container>
    constexpr auto arithmetic_mean(const Container& input)
    {
        if (recursive_size(input) == 0) //  Check the case of dividing by zero exception
        {
            throw std::logic_error("Divide by zero exception"); //  Handle the case of dividing by zero exception
        }
        return (recursive_reduce(input, T{})) / (recursive_size(input));
    }

    //  recursive_for_each function implementation
    template<std::size_t unwrap_level = 1, class UnaryFunction, typename Range>
    requires(unwrap_level <= recursive_depth<Range>())
    constexpr UnaryFunction recursive_for_each(UnaryFunction op, Range& input)
    {
        if constexpr (unwrap_level > 1)
        {
            std::for_each(
                std::ranges::begin(input),
                std::ranges::end(input),
                [&](auto&& element) { return recursive_for_each<unwrap_level - 1>(op, element); }
            );
            return op;
        }
        else
        {
            std::for_each(
                std::ranges::cbegin(input),
                std::ranges::cend(input),
                op);
            return op;
        }
    }

    //  recursive_for_each function implementation (with execution policy)
    template<std::size_t unwrap_level = 1, class ExPo, class UnaryFunction, typename Range>
    requires (unwrap_level <= recursive_depth<Range>() &&
              std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr UnaryFunction recursive_for_each(ExPo execution_policy, UnaryFunction op, Range& input)
    {
        if constexpr (unwrap_level > 1)
        {
            std::for_each(
                execution_policy,
                std::ranges::begin(input),
                std::ranges::end(input),
                [&](auto&& element) { return recursive_for_each<unwrap_level - 1>(execution_policy, op, element); }
            );
            return op;
        }
        else
        {
            std::for_each(
                execution_policy,
                std::ranges::cbegin(input),
                std::ranges::cend(input),
                op);
            return op;
        }
    }

    namespace impl {
        
        template<class F, class Proj = std::identity>
        struct recursive_for_each_state {
            F f;
            Proj proj;
        };

        //  recursive_foreach_all template function implementation
        template<class T, class State>
        requires (recursive_depth<T>() == 0)
        constexpr void recursive_foreach_all(T& value, State& state) {
            std::invoke(state.f, std::invoke(state.proj, value));
        }

        template<class T, class State>
        requires (recursive_depth<T>() != 0)
        constexpr void recursive_foreach_all(T& inputRange, State& state) {
            for (auto& item: inputRange)
                impl::recursive_foreach_all(item, state);
        }

        //  recursive_reverse_foreach_all template function implementation
        template<class T, class State>
        requires (recursive_depth<T>() == 0)
        constexpr void recursive_reverse_foreach_all(T& value, State& state) {
            std::invoke(state.f, std::invoke(state.proj, value));
        }

        template<class T, class State>
        requires (recursive_depth<T>() != 0)
        constexpr void recursive_reverse_foreach_all(T& inputRange, State& state) {
            for (auto& item: inputRange | std::views::reverse)
                impl::recursive_reverse_foreach_all(item, state);
        }
    }

    template<class T, class Proj = std::identity, class F>
    requires (
        std::ranges::bidirectional_range<T> &&
        std::move_constructible<F> &&
        std::move_constructible<Proj> &&
        requires(T& r, impl::recursive_for_each_state<F, Proj>& s) { impl::recursive_reverse_foreach_all(r, s); }
    )
    constexpr auto recursive_reverse_foreach_all(T& inputRange, F f, Proj proj = {})
    {
        impl::recursive_for_each_state state(std::move(f), std::move(proj));
        impl::recursive_reverse_foreach_all(inputRange, state);
        return std::make_pair(std::ranges::end(inputRange), std::move(state.f));
    }

    //  recursive_fold_right_all template function implementation
    //  https://codereview.stackexchange.com/q/287842/231235
    template<class T, class I, class F>
    constexpr auto recursive_fold_right_all(const T& inputRange, I init, F f)
    {
        recursive_reverse_foreach_all(inputRange, [&](auto& value) {
            init = std::invoke(f, value, init);
        });

        return init;
    }

    //  recursive_replace_copy_if template function implementation
    template<std::size_t unwrap_level = 1, std::ranges::input_range Range, class UnaryPredicate, class T>
    requires(unwrap_level <= recursive_depth<Range>() &&
            (recursive_invocable<unwrap_level, UnaryPredicate, Range>))
    constexpr auto recursive_replace_copy_if(const Range& input, const UnaryPredicate& unary_predicate, const T& new_value)
    {
        if constexpr(unwrap_level == 1)
        {
            Range output{};
            std::ranges::replace_copy_if(
                std::ranges::cbegin(input),
                std::ranges::cend(input),
                std::inserter(output, std::ranges::end(output)),
                unary_predicate,
                new_value);
            return output;
        }
        else
        {
            Range output{};

            std::ranges::transform(
                std::ranges::cbegin(input),
                std::ranges::cend(input),
                std::inserter(output, std::ranges::end(output)),
                [&](auto&& element) { return recursive_replace_copy_if<unwrap_level - 1>(element, unary_predicate, new_value); }
            );
            return output;
        }

    }

    //  recursive_remove_copy_if function implementation with unwrap level
    template <std::size_t unwrap_level, std::ranges::input_range Range, class UnaryPredicate>
    requires(recursive_invocable<unwrap_level, UnaryPredicate, Range> &&
             is_inserterable<Range> &&
             unwrap_level > 0 &&
             unwrap_level <= recursive_depth<Range>())
    constexpr auto recursive_remove_copy_if(const Range& input, const UnaryPredicate& unary_predicate)
    {
        if constexpr(unwrap_level > 1)
        {
            Range output{};
        
            std::ranges::transform(
                std::ranges::cbegin(input),
                std::ranges::cend(input),
                std::inserter(output, std::ranges::end(output)),
                [&unary_predicate](auto&& element) { return recursive_remove_copy_if<unwrap_level - 1>(element, unary_predicate); }
                );
            return output;
        }
        else
        {
            Range output{};
            std::ranges::remove_copy_if(std::ranges::cbegin(input), std::ranges::cend(input),
                std::inserter(output, std::ranges::end(output)),
                unary_predicate);
            return output;
        }
    }

    //  recursive_remove_copy_if function implementation with unwrap level, execution policy
    template<std::size_t unwrap_level, class ExPo, std::ranges::input_range Range, class UnaryPredicate>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExPo>> &&
             recursive_invocable<unwrap_level, UnaryPredicate, Range> &&
             is_inserterable<Range> &&
             unwrap_level > 0 &&
             unwrap_level <= recursive_depth<Range>())
    constexpr auto recursive_remove_copy_if(ExPo execution_policy, const Range& input, const UnaryPredicate& unary_predicate)
    {
        if constexpr(unwrap_level > 1)
        {
            Range output{};
        
            std::ranges::transform(
                std::ranges::cbegin(input),
                std::ranges::cend(input),
                std::inserter(output, std::ranges::end(output)),
                [&](auto&& element) {
                    return recursive_remove_copy_if<unwrap_level - 1>(execution_policy, element, unary_predicate); 
                    }
                );
            return output;
        }
        else
        {
            Range output{};
            std::remove_copy_if(execution_policy, std::ranges::cbegin(input), std::ranges::cend(input),
                std::inserter(output, std::ranges::end(output)),
                unary_predicate);
            return output;
        }
    }

    //  recursive_remove_copy function implementation with unwrap level
    template <std::size_t unwrap_level, std::ranges::input_range Range, class T>
    requires(is_inserterable<Range> &&
             unwrap_level > 0 &&
             unwrap_level <= recursive_depth<Range>())
    constexpr auto recursive_remove_copy(const Range& input, const T& value)
    {
        return recursive_remove_copy_if<unwrap_level>(input, [&](auto&& element) { return element == value; });
    }

    //  recursive_remove_copy function implementation with unwrap level, execution policy
    template <std::size_t unwrap_level, class ExPo, std::ranges::input_range Range, class T>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExPo>> &&
             is_inserterable<Range> &&
             unwrap_level > 0 &&
             unwrap_level <= recursive_depth<Range>())
    constexpr auto recursive_remove_copy(ExPo execution_policy, const Range& input, const T& value)
    {
        return recursive_remove_copy_if<unwrap_level>(execution_policy, input, [&](auto&& element) { return element == value; });
    }

    //  DefaultTransformOp struct implementation
    //  Default functor with call operator returning the first argument or sum of arguments
    struct DefaultTransformOp
    {
        template<typename T, typename... Rest>
        constexpr auto operator()(T&& first, Rest&&... rest) const
        {
            if constexpr (sizeof...(Rest) == 0)
            {
                return std::forward<T>(first);
            }
            else
            {
                return (std::forward<T>(first) + ... + std::forward<Rest>(rest));
            }
        }
    };

    //  transform template function implementation (Sequential version)
    template<
        typename OutputIt,
        std::copy_constructible NAryOperation = DefaultTransformOp,
        std::input_iterator InputIt,
        std::input_iterator... InputIts
    >
    requires (
        std::regular_invocable<
            NAryOperation&,
            std::iter_reference_t<InputIt>,
            std::iter_reference_t<InputIts>...
        > and
        std::output_iterator<
            OutputIt,
            std::invoke_result_t<
                NAryOperation&,
                std::iter_reference_t<InputIt>,
                std::iter_reference_t<InputIts>...
            >
        >
    )
    constexpr OutputIt transform(
        OutputIt d_first,
        NAryOperation op,
        InputIt first,
        const InputIt last,
        InputIts... rest
    )
    {
        while (first != last)
        {
            *d_first++ = std::invoke(op, *first++, (*rest++)...);
        }
        return d_first;
    }

    //  transform template function implementation (Parallel ExecutionPolicy)
    //  Supports N-ary random access iterators beyond std::transform's 2-range limit
    template<
        class ExecutionPolicy,
        std::random_access_iterator OutputIt,
        std::copy_constructible NAryOperation = DefaultTransformOp,
        std::random_access_iterator InputIt,
        std::random_access_iterator... InputIts
    >
    requires (
        std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> and
        std::regular_invocable<
            const NAryOperation&,
            std::iter_reference_t<InputIt>,
            std::iter_reference_t<InputIts>...
        > and
        std::indirectly_writable<
            OutputIt,
            std::invoke_result_t<
                const NAryOperation&,
                std::iter_reference_t<InputIt>,
                std::iter_reference_t<InputIts>...
            >
        >
    )
    constexpr OutputIt transform(
        ExecutionPolicy&& execution_policy,
        const OutputIt d_first,
        const NAryOperation op,
        const InputIt first,
        const InputIt last,
        const InputIts... rest
    )
    {
        const auto count = last - first;
        if (count <= 0)
        {
            return d_first;
        }

        const auto indices = std::views::iota(
            static_cast<std::iter_difference_t<InputIt>>(0),
            count
        );

        std::for_each(
                std::forward<ExecutionPolicy>(execution_policy),
                std::ranges::cbegin(indices),
                std::ranges::cend(indices),
                [&](const auto idx)
                {
                    *(d_first + idx) = std::invoke(
                        op,
                        *(first + idx),
                        *(rest + idx)...
                    );
                }
            );
        return d_first + count;
    }

    //  recursive_transform template function implementation (Unified for all containers and std::array)
    template<std::size_t unwrap_level = 1, std::copy_constructible F, class Arg1, class... Args>
    requires (
        (unwrap_level <= recursive_depth<Arg1, Args...>()) and
        recursive_regular_invocable<unwrap_level, F, Arg1, Args...>
    )
    constexpr auto recursive_transform(const F& f, const Arg1& arg1, const Args&... args)
    {
        if constexpr (unwrap_level > 0)
        {
            using OutputContainerT =
                recursive_variadic_invoke_result_t<unwrap_level, F, Arg1, Args...>;
            OutputContainerT output{};

            if constexpr (
                std::ranges::sized_range<Arg1> and
                requires(OutputContainerT& c, std::size_t n) { c.reserve(n); }
            )
            {
                output.reserve(std::ranges::size(arg1));
            }

            auto child_transform = [&f](const auto& element1, const auto&... elements)
            {
                return recursive_transform<unwrap_level - 1>(f, element1, elements...);
            };

            if constexpr (is_inserterable<OutputContainerT>)
            {
                transform(
                    std::inserter(output, std::ranges::end(output)),
                    child_transform,
                    std::ranges::cbegin(arg1),
                    std::ranges::cend(arg1),
                    std::ranges::cbegin(args)...
                );
            }
            else
            {
                transform(
                    std::ranges::begin(output),
                    child_transform,
                    std::ranges::cbegin(arg1),
                    std::ranges::cend(arg1),
                    std::ranges::cbegin(args)...
                );
            }
            return output;
        }
        else if constexpr (std::regular_invocable<F, Arg1, Args...>)
        {
            return std::invoke(f, arg1, args...);
        }
        else
        {
            static_assert(
                std::regular_invocable<F, Arg1, Args...>,
                "The function passed to recursive_transform() cannot be invoked "
                "with the element types at the given recursion level."
            );
        }
    }

    //  recursive_transform template function implementation (the version with unwrap_level, with execution policy)
    template<std::size_t unwrap_level = 1, class ExPo, class T, class F>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExPo>> &&
              unwrap_level <= recursive_depth<T>() &&
              requires { typename recursive_invoke_result_t<unwrap_level, F, T>; })
    constexpr auto recursive_transform(ExPo&& execution_policy, const F& f, const T& input)
    {
        if constexpr (unwrap_level > 0)
        {
            recursive_invoke_result_t<unwrap_level, F, T> output{};
            output.resize(input.size());
            std::mutex mutex;
            std::transform(std::forward<ExPo>(execution_policy), std::ranges::cbegin(input), std::ranges::cend(input), std::ranges::begin(output),
                [&](auto&& element)
                {
                    std::lock_guard lock(mutex);
                    return recursive_transform<unwrap_level - 1>(execution_policy, f, element);
                });
            return output;
        }
        else if constexpr (std::regular_invocable<F, T>)
        {
            return std::invoke(f, input);
        }
        else
        {
            static_assert(!std::regular_invocable<F, T>,    "The function passed to recursive_transform() cannot be invoked"
                                                            "with the element types at the given recursion level.");
        }
    }

    //  recursive_transform template function for std::array (the version with unwrap_level, with execution policy)
    template< std::size_t unwrap_level = 1,
                class ExPo,
                template<class, std::size_t> class Container,
                typename T,
                std::size_t N,
                typename F>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExPo>> and
              std::ranges::input_range<Container<T, N>> and
              requires { typename recursive_array_invoke_result_t<unwrap_level, F, Container, T, N>; })
    constexpr auto recursive_transform(ExPo&& execution_policy, const F& f, const Container<T, N>& arg1)
    {
        if constexpr (unwrap_level > 0)
        {
            recursive_array_invoke_result_t<unwrap_level, F, Container, T, N> output{};
            
            std::mutex mutex;
            std::transform(std::forward<ExPo>(execution_policy), std::ranges::cbegin(arg1), std::ranges::cend(arg1), std::ranges::begin(output),
                [&](auto&& element)
                {
                    std::lock_guard lock(mutex);
                    return recursive_transform<unwrap_level - 1>(execution_policy, f, element);
                });
            return output;
        }
        else if constexpr(std::regular_invocable<F, Container<T, N>>)
        {
            return std::invoke(f, arg1);
        }
        else
        {
            static_assert(!std::regular_invocable<F, Container<T, N>>, "The function passed to recursive_transform() cannot be invoked"
                                                                       "with the element types at the given recursion level.");
        }
    }

    #ifdef USE_BOOST_ITERATOR
    #include <boost/iterator/zip_iterator.hpp>

    //  recursive_transform template function for the binary operation cases (the version with unwrap_level, with execution policy)
    template<std::size_t unwrap_level = 1, class ExPo, class T1, class T2, class F>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExPo>> &&
              unwrap_level <= recursive_depth<T>())
    constexpr auto recursive_transform(ExPo execution_policy, const F& f, const T1& input1, const T2& input2)
    {
        if constexpr (unwrap_level > 0)
        {
            recursive_variadic_invoke_result_t<unwrap_level, F, T1, T2> output{};
            assert(input1.size() == input2.size());
            std::mutex mutex;

            //  Reference: https://stackoverflow.com/a/10457201/6667035
            //  Reference: https://www.boost.org/doc/libs/1_76_0/libs/iterator/doc/zip_iterator.html
            std::for_each(execution_policy,
                boost::make_zip_iterator(
                    boost::make_tuple(std::ranges::cbegin(input1), std::ranges::cbegin(input2))
                ),
                boost::make_zip_iterator(
                    boost::make_tuple(std::ranges::cend(input1), std::ranges::cend(input2))
                ),
                [&](auto&& elements)
                {
                    auto result = recursive_transform<unwrap_level - 1>(execution_policy, f, boost::get<0>(elements), boost::get<1>(elements));
                    std::lock_guard lock(mutex);
                    output.emplace_back(std::move(result));
                }
            );

            return output;
        }
        else
        {
            return std::invoke(f, input1, input2);
        }
    }
    #endif

    //  recursive_copy_if template function implementation
    template <std::ranges::input_range Range, std::invocable<std::ranges::range_value_t<Range>> UnaryPredicate>
    constexpr auto recursive_copy_if(const Range& input, const UnaryPredicate& unary_predicate)
    {
        Range output{};
        std::ranges::copy_if(std::ranges::cbegin(input), std::ranges::cend(input),
            std::inserter(output, std::ranges::end(output)),
            unary_predicate);
        return output;
    }

    template <
        std::ranges::input_range Range,
        class UnaryPredicate>
    constexpr auto recursive_copy_if(const Range& input, const UnaryPredicate& unary_predicate)
    {
        Range output{};

        std::ranges::transform(
            std::ranges::cbegin(input),
            std::ranges::cend(input),
            std::inserter(output, std::ranges::end(output)),
            [&unary_predicate](auto&& element) { return recursive_copy_if(element, unary_predicate); }
        );
        return output;
    }

    //  recursive_copy_if function implementation with unwrap level
    //  Reference: https://codereview.stackexchange.com/q/291308/231235
    template <std::size_t unwrap_level, std::ranges::input_range Range, class UnaryPredicate>
    requires(recursive_invocable<unwrap_level, UnaryPredicate, Range> &&
            is_inserterable<Range> &&
            unwrap_level > 0)
    constexpr auto recursive_copy_if(const Range& input, const UnaryPredicate& unary_predicate)
    {
        if constexpr(unwrap_level > 1)
        {
            Range output{};
        
            std::ranges::transform(
                std::ranges::cbegin(input),
                std::ranges::cend(input),
                std::inserter(output, std::ranges::end(output)),
                [&unary_predicate](auto&& element) { return recursive_copy_if<unwrap_level - 1>(element, unary_predicate); }
                );
            return output;
        }
        else
        {
            Range output{};
            std::ranges::copy_if(std::ranges::cbegin(input), std::ranges::cend(input),
                std::inserter(output, std::ranges::end(output)),
                unary_predicate);
            return output;
        }
    }

    //  recursive_transform_reduce template function implementation
    template<class Input, class T, class UnaryOp, class BinaryOp = std::plus<T>>
    constexpr auto recursive_transform_reduce(const Input& input, T init, const UnaryOp& unary_op, const BinaryOp& binop = std::plus<T>())
    {
        return binop(init, unary_op(input));
    }

    template<std::ranges::range Input, class T, class UnaryOp, class BinaryOp = std::plus<T>>
    constexpr auto recursive_transform_reduce(const Input& input, T init, const UnaryOp& unary_op, const BinaryOp& binop = std::plus<T>())
    {
        return std::transform_reduce(std::ranges::begin(input), std::ranges::end(input), init, binop, [&](auto& element) {
            return recursive_transform_reduce(element, T{}, unary_op, binop);
            });
    }

    //  recursive_transform_reduce template function implementation with execution policy
    template<class ExPo, class Input, class T, class UnaryOp, class BinaryOp = std::plus<T>>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExPo>>&&
              !std::ranges::range<Input>)
    constexpr auto recursive_transform_reduce(ExPo execution_policy, const Input& input, T init, const UnaryOp& unary_op, const BinaryOp& binop = std::plus<T>())
    {
        return binop(init, unary_op(input));
    }

    template<class ExPo, std::ranges::range Input, class T, class UnaryOp, class BinaryOp = std::plus<T>>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExPo>>)
    constexpr auto recursive_transform_reduce(ExPo execution_policy, const Input& input, T init, const UnaryOp& unary_op, const BinaryOp& binop = std::plus<T>())
    {
        return std::transform_reduce(execution_policy, std::ranges::begin(input), std::ranges::end(input), init, binop, [&](auto& element) {
            return recursive_transform_reduce(execution_policy, element, T{}, unary_op, binop);
            });
    }

    //  recursive_transform_reduce template function implementation
    template<std::size_t unwrap_level, class Input, class T, class UnaryOp = std::identity, class BinaryOp = std::plus<T>>
    requires(recursive_invocable<unwrap_level, UnaryOp, Input>)
    constexpr auto recursive_transform_reduce(const Input& input, T init = {}, const UnaryOp& unary_op = {}, const BinaryOp& binop = std::plus<T>())
    {
        if constexpr (unwrap_level > 0)
        {
            return std::transform_reduce(std::ranges::begin(input), std::ranges::end(input), init, binop, [&](auto& element) {
                return recursive_transform_reduce<unwrap_level - 1>(element, T{}, unary_op, binop);
            });
        }
        else
        {
            return std::invoke(unary_op, input);
        }
    }

    //  recursive_transform_reduce template function implementation with execution policy
    template<std::size_t unwrap_level, class ExecutionPolicy, class Input, class T, class UnaryOp = std::identity, class BinaryOp = std::plus<T>>
    requires(recursive_invocable<unwrap_level, UnaryOp, Input>&&
            std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr auto recursive_transform_reduce(ExecutionPolicy execution_policy, const Input& input, T init = {}, const UnaryOp& unary_op = {}, const BinaryOp& binop = std::plus<T>())
    {
        if constexpr (unwrap_level > 0)
        {
            return std::transform_reduce(
                execution_policy,
                std::ranges::begin(input),
                std::ranges::end(input),
                init,
                binop,
                [&](auto& element) {
                return recursive_transform_reduce<unwrap_level - 1>(execution_policy, element, T{}, unary_op, binop);
            });
        }
        else
        {
            return std::invoke(unary_op, input);
        }
    }

    //  two_input_map_reduce Template Function Implementation
    template<
        class ExecutionPolicy,
        std::ranges::input_range Input1,
        std::ranges::input_range Input2,
        class T,
        class BinaryOp1 = std::minus<T>,
        class BinaryOp2 = std::plus<T>
    >
    requires (
        std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
        std::ranges::sized_range<const Input1> &&
        std::ranges::sized_range<const Input2> &&
        std::copy_constructible<T> &&
        std::invocable<const BinaryOp1&, std::ranges::range_reference_t<const Input1>, std::ranges::range_reference_t<const Input2>> &&
        std::invocable<
            const BinaryOp2&,
            const T&,
            std::invoke_result_t<const BinaryOp1&, std::ranges::range_reference_t<const Input1>, std::ranges::range_reference_t<const Input2>>> &&
        std::invocable<const BinaryOp2&, const T&, const T&> &&
        std::convertible_to<std::invoke_result_t<const BinaryOp2&, const T&, const T&>, T>
    )
    constexpr static auto two_input_map_reduce(
        ExecutionPolicy execution_policy,
        const Input1& input1,
        const Input2& input2,
        const T init = {},
        const BinaryOp1& binop1 = std::minus<T>(),
        const BinaryOp2& binop2 = std::plus<T>())
    {
        if (input1.size() != input2.size())
        {
            throw std::runtime_error("Size mismatched!");
        }
        #if _HAS_CXX23
        auto transformed = std::views::zip(input1, input2)
                     | std::views::transform([&](auto input) {
                           return std::invoke(binop1, std::get<0>(input), std::get<1>(input));
                       });
        return std::reduce(
            execution_policy,
            std::ranges::begin(transformed), std::ranges::end(transformed),
            init,
            binop2
        );
        #else
        (void)execution_policy;
        T output = init;
        for (std::size_t i = 0; i < input1.size(); ++i)
        {
            output = std::invoke(binop2, output, std::invoke(binop1, input1.at(i), input2.at(i)));
        }
        return output;
        #endif
    }

    template<typename T>
    concept can_calculate_variance_of = requires(const T & value)
    {
        (std::pow(value, 2) - value) / std::size_t{ 1 };
    };

    template<typename T>
    struct recursive_iter_value_t_detail
    {
        using type = T;
    };

    template <std::ranges::range T>
    struct recursive_iter_value_t_detail<T>
        : recursive_iter_value_t_detail<std::iter_value_t<T>>
    { };

    template<typename T>
    using recursive_iter_value_t = typename recursive_iter_value_t_detail<T>::type;

    //  population_variance function implementation (with recursive_transform_reduce template function)
    template<class T = double, is_recursive_sizeable Container>
    requires (can_calculate_variance_of<recursive_iter_value_t<Container>>)
    constexpr auto population_variance(const Container& input)
    {
        if (recursive_size(input) == 0) //  Check the case of dividing by zero exception
        {
            throw std::logic_error("Divide by zero exception"); //  Handle the case of dividing by zero exception
        }
        auto mean = arithmetic_mean<T>(input);
        return recursive_transform_reduce(std::execution::par,
            input, T{}, [mean](auto& element) {
                return std::pow(element - mean, 2);
            }, std::plus<T>()) / recursive_size(input);
    }

    //  population_variance function implementation (with recursive_transform_reduce template function, execution policy)
    template<class ExecutionPolicy, class T = double, is_recursive_sizeable Container>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
                can_calculate_variance_of<recursive_iter_value_t<Container>>)
    constexpr auto population_variance(ExecutionPolicy execution_policy, const Container& input)
    {
        if (recursive_size(input) == 0) //  Check the case of dividing by zero exception
        {
            throw std::logic_error("Divide by zero exception"); //  Handle the case of dividing by zero exception
        }
        auto mean = arithmetic_mean<T>(input);
        return recursive_transform_reduce(execution_policy,
            input, T{}, [mean](auto& element) {
                return std::pow(element - mean, 2);
            }, std::plus<T>()) / recursive_size(input);
    }

    //  population_standard_deviation template function implementation
    template<class T = double, is_recursive_sizeable Container>
    requires (can_calculate_variance_of<recursive_iter_value_t<Container>>)
    constexpr auto population_standard_deviation(const Container& input)
    {
        return population_standard_deviation(std::execution::par, input);
    }

    //  population_standard_deviation template function implementation
    template<class ExecutionPolicy, class T = double, is_recursive_sizeable Container>
    requires (  std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
                can_calculate_variance_of<recursive_iter_value_t<Container>>)
    constexpr auto population_standard_deviation(ExecutionPolicy execution_policy, const Container& input)
    {
        if (recursive_size(input) == 0) //  Check the case of dividing by zero exception
        {
            throw std::logic_error("Divide by zero exception"); //  Handle the case of dividing by zero exception
        }
        return std::pow(population_variance(execution_policy, input), 0.5);
    }

    //  square_sum template function implementation
    template<class ExecutionPolicy, class T = double, std::ranges::input_range Container>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr auto square_sum(ExecutionPolicy execution_policy, const Container& input)
    {
        return recursive_transform_reduce(execution_policy,
            input, T{}, [&](auto& element) {
                return std::pow(element, 2);
            }, std::plus<T>());
    }

    //  square_sum template function implementation
    template<class Container>
    constexpr auto square_sum(const Container& input)
    {
        return square_sum(std::execution::seq, input);
    }

    //  root_mean_square template function implementation
    template<class ExecutionPolicy, is_recursive_sizeable Container>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    constexpr static auto root_mean_square(ExecutionPolicy execution_policy, const Container& input)
    {
        return std::sqrt(square_sum(execution_policy, input) / recursive_size(input));
    }

    //  root_mean_square template function implementation
    template<is_recursive_sizeable Container>
    constexpr static auto root_mean_square(const Container& input)
    {
        return root_mean_square(std::execution::seq, input);
    }

    //  DefaultProjection struct implementation
    //  Default functor with call operator for element projection or type casting
    template<typename TargetT = void>
    struct DefaultProjection
    {
        template<typename T>
        constexpr auto operator()(T&& value) const
        {
            if constexpr (std::same_as<TargetT, void>)
            {
                return std::forward<T>(value);
            }
            else
            {
                return static_cast<TargetT>(std::forward<T>(value));
            }
        }
    };

    //  to_container template function implementation (Sequential)
    //  Converts any input_range into the specified template container
    template<
        template<typename...> class Container,
        typename TargetElementT = void,
        std::ranges::input_range RangeT,
        typename Proj = DefaultProjection<TargetElementT>
    >
    requires(std::regular_invocable<Proj, std::ranges::range_reference_t<const RangeT>>)
    constexpr static auto to_container(
        const RangeT& input_range,
        const Proj proj = Proj{}
    )
    {
        using RawResultT = std::invoke_result_t<
            Proj,
            std::ranges::range_reference_t<const RangeT>
        >;
        using ValueT = std::remove_cvref_t<RawResultT>;
        using OutputContainerT = Container<ValueT>;

        OutputContainerT output{};

        if constexpr (
            std::ranges::sized_range<const RangeT> and
            requires(OutputContainerT& c, std::size_t n) { c.reserve(n); }
        )
        {
            output.reserve(std::ranges::size(input_range));
        }

        for (const auto& element : input_range)
        {
            if constexpr (
                requires(OutputContainerT& c, ValueT v) { c.emplace_back(std::move(v)); }
            )
            {
                output.emplace_back(std::invoke(proj, element));
            }
            else if constexpr (
                requires(OutputContainerT& c, ValueT v) { c.emplace(std::move(v)); }
            )
            {
                output.emplace(std::invoke(proj, element));
            }
            else
            {
                output.insert(std::ranges::end(output), std::invoke(proj, element));
            }
        }

        return output;
    }

    //  to_vector template function implementation (Sequential)
    template<
        typename TargetElementT = void,
        std::ranges::input_range RangeT,
        typename Proj = DefaultProjection<TargetElementT>
    >
    requires(std::regular_invocable<Proj, std::ranges::range_reference_t<const RangeT>>)
    constexpr static auto to_vector(
        const RangeT& input_range,
        const Proj proj = Proj{}
    )
    {
        return to_container<std::vector, TargetElementT>(input_range, proj);
    }

    template<std::size_t dim, class T>
    constexpr auto n_dim_vector_generator(T input, std::size_t times)
    {
        if constexpr (dim == 0)
        {
            return input;
        }
        else
        {
            auto element = n_dim_vector_generator<dim - 1>(input, times);
            std::vector<decltype(element)> output(times, element);
            return output;
        }
    }

    //  to_vector template function implementation (with Execution Policy)
    template<
        typename TargetElementT = void,
        class ExecutionPolicy,
        std::ranges::forward_range RangeT,
        typename Proj = DefaultProjection<TargetElementT>
    >
    requires (
        std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> and
        std::regular_invocable<Proj, std::ranges::range_reference_t<const RangeT>>
    )
    constexpr static auto to_vector(
        ExecutionPolicy&& execution_policy,
        const RangeT& input_range,
        const Proj proj = Proj{}
    )
    {
        using RawResultT = std::invoke_result_t<
            Proj,
            std::ranges::range_reference_t<const RangeT>
        >;
        using ValueT = std::remove_cvref_t<RawResultT>;

        const auto count = static_cast<std::size_t>(
            std::ranges::distance(input_range)
        );
        std::vector<ValueT> output(count);

        std::transform(
            std::forward<ExecutionPolicy>(execution_policy),
            std::ranges::cbegin(input_range),
            std::ranges::cend(input_range),
            std::ranges::begin(output),
            [&proj](const auto& element)
            {
                return std::invoke(proj, element);
            }
        );

        return output;
    }

    //  to_vector_openmp template function implementation
    template<
        typename TargetElementT = void,
        std::ranges::random_access_range RangeT,
        typename Proj = DefaultProjection<TargetElementT>
    >
    requires (
        std::ranges::sized_range<const RangeT> and
        std::regular_invocable<Proj, std::ranges::range_reference_t<const RangeT>>
    )
    static auto to_vector_openmp(
        const RangeT& input_range,
        const Proj proj = Proj{}
    )
    {
        using RawResultT = std::invoke_result_t<
            Proj,
            std::ranges::range_reference_t<const RangeT>
        >;
        using ValueT = std::remove_cvref_t<RawResultT>;

        const auto count = static_cast<std::ptrdiff_t>(
            std::ranges::size(input_range)
        );
        std::vector<ValueT> output(static_cast<std::size_t>(count));
        const auto begin_it = std::ranges::cbegin(input_range);

        #pragma omp parallel for
        for (std::ptrdiff_t i = 0; i < count; ++i)
        {
            output[static_cast<std::size_t>(i)] = std::invoke(proj, *(begin_it + i));
        }

        return output;
    }

    //  to_deque template function implementation
    template<
        typename TargetElementT = void,
        std::ranges::input_range RangeT,
        typename Proj = DefaultProjection<TargetElementT>
    >
    requires(std::regular_invocable<Proj, std::ranges::range_reference_t<const RangeT>>)
    constexpr static auto to_deque(
        const RangeT& input_range,
        const Proj proj = Proj{}
    )
    {
        return to_container<std::deque, TargetElementT>(input_range, proj);
    }

    //  to_list template function implementation
    template<
        typename TargetElementT = void,
        std::ranges::input_range RangeT,
        typename Proj = DefaultProjection<TargetElementT>
    >
    requires(std::regular_invocable<Proj, std::ranges::range_reference_t<const RangeT>>)
    constexpr static auto to_list(
        const RangeT& input_range,
        const Proj proj = Proj{}
    )
    {
        return to_container<std::list, TargetElementT>(input_range, proj);
    }

    template<std::size_t dim, std::size_t times, class T>
    constexpr auto n_dim_array_generator(T input)
    {
        if constexpr (dim == 0)
        {
            return input;
        }
        else
        {
            auto element = n_dim_array_generator<dim - 1, times>(input);
            std::array<decltype(element), times> output;
            std::fill(std::ranges::begin(output), std::ranges::end(output), element);
            return output;
        }
    }

    template<std::size_t dim, class T>
    constexpr auto n_dim_deque_generator(T input, std::size_t times)
    {
        if constexpr (dim == 0)
        {
            return input;
        }
        else
        {
            auto element = n_dim_deque_generator<dim - 1>(input, times);
            std::deque<decltype(element)> output(times, element);
            return output;
        }
    }

    template<std::size_t dim, class T>
    constexpr auto n_dim_list_generator(T input, std::size_t times)
    {
        if constexpr (dim == 0)
        {
            return input;
        }
        else
        {
            auto element = n_dim_list_generator<dim - 1>(input, times);
            std::list<decltype(element)> output(times, element);
            return output;
        }
    }

    template<std::size_t dim, class T, template<class...> class Container = std::vector>
    constexpr auto n_dim_container_generator(T input, std::size_t times)
    {
        if constexpr (dim == 0)
        {
            return input;
        }
        else
        {
            return Container(times, n_dim_container_generator<dim - 1, T, Container>(input, times));
        }
    }

    namespace impl {
        struct recursive_flatten_fn
        {
            //  recursive_flatten template function implementation
            template<std::ranges::range T, class OutputContainer>
            constexpr auto operator()(const T& input, OutputContainer& output_container) const
            {
                output_container.append_range(input);
                return output_container;
            }

            template<std::ranges::range Container, class OutputContainer>
            requires (std::ranges::range<std::ranges::range_value_t<Container>>)
            constexpr auto operator()(const Container& input, OutputContainer& output_container) const
            {
                for (const auto& element : input) {
                    output_container = operator()(element, output_container);
                }
                return output_container;
            }
        };

        inline constexpr recursive_flatten_fn recursive_flatten;
    }

    //  recursive_flatten template function implementation with unwrap level
    template<std::size_t unwrap_level, class T, class OutputContainer>
    constexpr auto recursive_flatten(const T& input, OutputContainer& output_container)
    {
        if constexpr (unwrap_level > 1)
        {
            for (const auto& element : input) {
                output_container = recursive_flatten<unwrap_level - 1>(element, output_container);
            }
            return output_container;
        }
        else
        {
            #if __cplusplus > 202302L || _HAS_CXX23 
            output_container.append_range(input);
            #else
            for (const auto& element : input)
            {
                output_container.emplace_back(element);
            }
            #endif
            return output_container;
        }
    }

    #if __cplusplus > 202302L || _HAS_CXX23 
    //  recursive_flatten_view template function implementation with unwrap level
    //  Reference: https://codereview.stackexchange.com/q/295937/231235
    template<std::size_t unwrap_level, typename T>
    static std::generator<const recursive_unwrap_type_t<unwrap_level, T>&> recursive_flatten_view(const T& input)
    {
        if constexpr (unwrap_level > 0)
        {
            for (const auto& element : input)
            {
                // Yielding a nested range directly via elements_of (C++23 optimization)
                co_yield std::ranges::elements_of(recursive_flatten_view<unwrap_level - 1>(element));
            }
        }
        else
        {
            co_yield input;
        }
    }
    #else                   //  Suboptimal solution
    //  recursive_flatten_view template function implementation with unwrap level
    //  Reference: https://codereview.stackexchange.com/q/291793/231235
    template<std::size_t unwrap_level, std::ranges::range Container>
    requires (std::ranges::range<std::ranges::range_value_t<Container>>)
    constexpr static auto recursive_flatten_view(const Container& input)
    {
        recursive_unwrap_type_t<recursive_depth<Container>() - 1, Container> output_container;
        return std::views::all(recursive_flatten<unwrap_level>(input, output_container));
    }
    #endif

    //  recursive_minmax template function implementation
    //  Reference: https://codereview.stackexchange.com/q/288208/231235
    template<std::size_t unwrap_level = 1, std::ranges::forward_range T, class Proj = std::identity,
                    std::indirect_strict_weak_order<
                    std::projected<std::ranges::iterator_t<T>, Proj>> Comp = std::ranges::less>
    constexpr static auto recursive_minmax(T&& numbers, Comp comp = {}, Proj proj = {})
    {
        if constexpr (unwrap_level > 1)
        {
            return std::ranges::minmax(recursive_flatten_view<unwrap_level>(numbers), comp, proj);
        }
        else
        {
            return std::ranges::minmax(numbers, comp, proj);
        }
    }

    //  hypot Template Function Implementation
    template<typename... Args>
    constexpr auto hypot(Args... args)
    {
        return std::sqrt((std::pow(args, 2.0) + ...));
    }

    //  Multichannel Concept Implementation
    template<typename T>
    concept Multichannel = requires(T a)
    {
        { a.channels }; // or whatever is best to check for multiple channels
    };

    template<typename T> struct multichannel_channel_count : std::integral_constant<std::size_t, 0> {};
    template<typename T> requires (std::is_bounded_array_v<decltype(T::channels)>)
    struct multichannel_channel_count<T> : std::integral_constant<std::size_t, std::extent_v<decltype(T::channels)>> {};
    template<typename ElemT, std::size_t N>
    struct multichannel_channel_count<MultiChannel<ElemT, N>> : std::integral_constant<std::size_t, N> {};

    //  apply_multichannel Template Function Implementation (Unified across MultiChannel, RGB, RGB_DOUBLE, HSV)
    template<class T, class Lambda, typename... Args>
    requires (
        Multichannel<T> &&
        (multichannel_channel_count<std::remove_cvref_t<T>>::value > 0) &&
        std::invocable<Lambda&, decltype((std::declval<const T&>().channels[0])), const Args&...> &&
        std::default_initializable<std::invoke_result_t<Lambda&, decltype((std::declval<const T&>().channels[0])), const Args&...>>
    )
    [[nodiscard]] constexpr static auto apply_multichannel(const T& input, Lambda f, const Args&... args)
    {
        constexpr std::size_t channel_count = multichannel_channel_count<std::remove_cvref_t<T>>::value;
        MultiChannel<decltype(std::invoke(f, input.channels[0], args...)), channel_count> output{};
        if (std::is_constant_evaluated())
        {
            for (std::size_t i = 0; i < channel_count; ++i)
            {
                output.channels[i] = std::invoke(f, input.channels[i], args...);
            }
            return output;
        }
        std::transform(
            std::ranges::cbegin(input.channels),
            std::ranges::cend(input.channels),
            std::ranges::begin(output.channels),
            [&](const auto& ch) { return std::invoke(f, ch, args...); }
        );
        return output;
    }

    //  apply_multichannel Template Function Implementation (the version with execution policy)
    template<std::size_t channel_count = 3, class ExecutionPolicy, class T, class Lambda, typename... Args>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)&&
             ((std::same_as<T, RGB>) || (std::same_as<T, RGB_DOUBLE>) || (std::same_as<T, HSV>))
    [[nodiscard]] constexpr static auto apply_multichannel(ExecutionPolicy&& execution_policy, const T& input, Lambda f, Args... args)
    {
        MultiChannel<decltype(std::invoke(f, input.channels[0], args...)), channel_count> output;
        std::transform(std::forward<ExecutionPolicy>(execution_policy), std::ranges::cbegin(input.channels), std::ranges::cend(input.channels), std::ranges::begin(output.channels),
            [&](auto&& input) { return std::invoke(f, input, args...); });
        return output;
    }

    //  append_aux Template Function Implementation
    //  https://stackoverflow.com/a/41398948/6667035
    template <typename T, std::size_t N, std::size_t... I>
    constexpr std::array<T, N + 1> append_aux(std::array<T, N> a, T t, std::index_sequence<I...>)
    {
        return std::array<T, N + 1>{ a[I]..., t };
    }

    //  append Template Function Implementation
    //  https://stackoverflow.com/a/41398948/6667035
    template <typename T, std::size_t N>
    constexpr std::array<T, N + 1> append(std::array<T, N> a, T t)
    {
        return append_aux(a, t, std::make_index_sequence<N>());
    }

    //  generic_abs template function implementation
    template <typename T>
    constexpr auto generic_abs(T&& element)
    {
        using ElementT = std::remove_cvref_t<T>;
        if constexpr (is_unsigned_data_v<ElementT> || std::same_as<ElementT, bool>)
        {
            return static_cast<ElementT>(element);
        }
        else
        {
            return std::abs(std::forward<T>(element));
        }
    }

    namespace math_detail
    {
        template<typename T, typename LeafOp>
        struct is_math_applicable : std::bool_constant<std::invocable<const LeafOp&, const T&>> {};

        template<Multichannel T, typename LeafOp>
        struct is_math_applicable<T, LeafOp>
            : is_math_applicable<std::remove_cvref_t<decltype(std::declval<const T&>().channels[0])>, LeafOp> {};

        template<typename T, typename LeafOp>
        inline constexpr bool is_math_applicable_v = is_math_applicable<std::remove_cvref_t<T>, LeafOp>::value;

        template<typename T, typename LeafOp>
        requires is_math_applicable_v<T, LeafOp>
        [[nodiscard]] constexpr auto apply_math_op(const T& input, const LeafOp& leaf_op)
        {
            if constexpr (Multichannel<T>)
            {
                return apply_multichannel(input, [&](const auto& ch) { return apply_math_op(ch, leaf_op); });
            }
            else
            {
                return leaf_op(input);
            }
        }

        template<class ExecutionPolicy, typename T, typename LeafOp>
        requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> &&
                 is_math_applicable_v<T, LeafOp>)
        [[nodiscard]] constexpr auto apply_math_op(ExecutionPolicy&& execution_policy, const T& input, const LeafOp& leaf_op)
        {
            if constexpr (Multichannel<T>)
            {
                return apply_multichannel(
                    execution_policy,
                    input,
                    [&](const auto& ch) { return apply_math_op(execution_policy, ch, leaf_op); }
                );
            }
            else
            {
                return leaf_op(input);
            }
        }

        struct AbsLeaf   { template<typename V> requires arithmetic<std::remove_cvref_t<V>> constexpr auto operator()(const V& v) const { return generic_abs(v); } };
        struct SqrtLeaf  { template<typename V> requires requires(const V& v) { std::sqrt(v); }      constexpr auto operator()(const V& v) const { return std::sqrt(v); } };
        struct CbrtLeaf  { template<typename V> requires requires(const V& v) { std::cbrt(v); }      constexpr auto operator()(const V& v) const { return std::cbrt(v); } };
        struct SinLeaf   { template<typename V> requires requires(const V& v) { std::sin(v); }       constexpr auto operator()(const V& v) const { return std::sin(v); } };
        struct CosLeaf   { template<typename V> requires requires(const V& v) { std::cos(v); }       constexpr auto operator()(const V& v) const { return std::cos(v); } };
        struct TanLeaf   { template<typename V> requires requires(const V& v) { std::tan(v); }       constexpr auto operator()(const V& v) const { return std::tan(v); } };
        template<typename BaseLeaf>
        struct ReciprocalLeaf
        {
            template<typename V>
            requires std::invocable<BaseLeaf, const V&>
            constexpr auto operator()(const V& v) const
            {
                using ValT = std::remove_cvref_t<V>;
                const auto denom = BaseLeaf{}(v);
                if constexpr (is_complex<ValT>::value) { return static_cast<ValT>(1) / denom; }
                else { return 1 / denom; }
            }
        };
        using CotLeaf = ReciprocalLeaf<TanLeaf>;
        using SecLeaf = ReciprocalLeaf<CosLeaf>;
        using CscLeaf = ReciprocalLeaf<SinLeaf>;
        struct AsinLeaf       { template<typename V> requires requires(const V& v) { std::asin(v); }       constexpr auto operator()(const V& v) const { return std::asin(v); } };
        struct AcosLeaf       { template<typename V> requires requires(const V& v) { std::acos(v); }       constexpr auto operator()(const V& v) const { return std::acos(v); } };
        struct AtanLeaf       { template<typename V> requires requires(const V& v) { std::atan(v); }       constexpr auto operator()(const V& v) const { return std::atan(v); } };
        struct SinhLeaf       { template<typename V> requires requires(const V& v) { std::sinh(v); }       constexpr auto operator()(const V& v) const { return std::sinh(v); } };
        struct CoshLeaf       { template<typename V> requires requires(const V& v) { std::cosh(v); }       constexpr auto operator()(const V& v) const { return std::cosh(v); } };
        struct TanhLeaf       { template<typename V> requires requires(const V& v) { std::tanh(v); }       constexpr auto operator()(const V& v) const { return std::tanh(v); } };
        struct AsinhLeaf      { template<typename V> requires requires(const V& v) { std::asinh(v); }      constexpr auto operator()(const V& v) const { return std::asinh(v); } };
        struct AcoshLeaf      { template<typename V> requires requires(const V& v) { std::acosh(v); }      constexpr auto operator()(const V& v) const { return std::acosh(v); } };
        struct AtanhLeaf      { template<typename V> requires requires(const V& v) { std::atanh(v); }      constexpr auto operator()(const V& v) const { return std::atanh(v); } };
        struct ErfLeaf        { template<typename V> requires requires(const V& v) { std::erf(v); }        constexpr auto operator()(const V& v) const { return std::erf(v); } };
        struct ErfcLeaf       { template<typename V> requires requires(const V& v) { std::erfc(v); }       constexpr auto operator()(const V& v) const { return std::erfc(v); } };
        struct LgammaLeaf     { template<typename V> requires requires(const V& v) { std::lgamma(v); }     constexpr auto operator()(const V& v) const { return std::lgamma(v); } };
        struct TgammaLeaf     { template<typename V> requires requires(const V& v) { std::tgamma(v); }     constexpr auto operator()(const V& v) const { return std::tgamma(v); } };
        struct CeilLeaf       { template<typename V> requires requires(const V& v) { std::ceil(v); }       constexpr auto operator()(const V& v) const { return std::ceil(v); } };
        struct FloorLeaf      { template<typename V> requires requires(const V& v) { std::floor(v); }      constexpr auto operator()(const V& v) const { return std::floor(v); } };
        struct TruncLeaf      { template<typename V> requires requires(const V& v) { std::trunc(v); }      constexpr auto operator()(const V& v) const { return std::trunc(v); } };
        struct NearbyintLeaf  { template<typename V> requires requires(const V& v) { std::nearbyint(v); }  constexpr auto operator()(const V& v) const { return std::nearbyint(v); } };
        struct RintLeaf       { template<typename V> requires requires(const V& v) { std::rint(v); }       constexpr auto operator()(const V& v) const { return std::rint(v); } };
        struct IlogbLeaf      { template<typename V> requires requires(const V& v) { std::ilogb(v); }      constexpr auto operator()(const V& v) const { return std::ilogb(v); } };
        struct LogbLeaf       { template<typename V> requires requires(const V& v) { std::logb(v); }       constexpr auto operator()(const V& v) const { return std::logb(v); } };
        struct FpclassifyLeaf { template<typename V> requires ((std::floating_point<std::remove_cvref_t<V>> || std::integral<std::remove_cvref_t<V>>) && requires(const V& v) { std::fpclassify(v); }) constexpr auto operator()(const V& v) const { return std::fpclassify(v); } };
        struct IsfiniteLeaf   { template<typename V> requires ((std::floating_point<std::remove_cvref_t<V>> || std::integral<std::remove_cvref_t<V>>) && requires(const V& v) { std::isfinite(v); })   constexpr auto operator()(const V& v) const { return std::isfinite(v); } };
        struct IsinfLeaf      { template<typename V> requires ((std::floating_point<std::remove_cvref_t<V>> || std::integral<std::remove_cvref_t<V>>) && requires(const V& v) { std::isinf(v); })      constexpr auto operator()(const V& v) const { return std::isinf(v); } };
        struct IsnanLeaf      { template<typename V> requires ((std::floating_point<std::remove_cvref_t<V>> || std::integral<std::remove_cvref_t<V>>) && requires(const V& v) { std::isnan(v); })      constexpr auto operator()(const V& v) const { return std::isnan(v); } };
        struct IsnormalLeaf   { template<typename V> requires ((std::floating_point<std::remove_cvref_t<V>> || std::integral<std::remove_cvref_t<V>>) && requires(const V& v) { std::isnormal(v); })   constexpr auto operator()(const V& v) const { return std::isnormal(v); } };
        struct SignbitLeaf    { template<typename V> requires ((std::floating_point<std::remove_cvref_t<V>> || std::integral<std::remove_cvref_t<V>>) && requires(const V& v) { std::signbit(v); })    constexpr auto operator()(const V& v) const { return std::signbit(v); } };
        struct ExpLeaf        { template<typename V> requires requires(const V& v) { std::exp(v); }        constexpr auto operator()(const V& v) const { return std::exp(v); } };
        struct Exp2Leaf       { template<typename V> requires requires(const V& v) { std::exp2(v); }       constexpr auto operator()(const V& v) const { return std::exp2(v); } };
        struct Expm1Leaf      { template<typename V> requires requires(const V& v) { std::expm1(v); }      constexpr auto operator()(const V& v) const { return std::expm1(v); } };
        struct LogLeaf        { template<typename V> requires requires(const V& v) { std::log(v); }        constexpr auto operator()(const V& v) const { return std::log(v); } };
        struct Log10Leaf      { template<typename V> requires requires(const V& v) { std::log10(v); }      constexpr auto operator()(const V& v) const { return std::log10(v); } };
        struct Log1pLeaf      { template<typename V> requires requires(const V& v) { std::log1p(v); }      constexpr auto operator()(const V& v) const { return std::log1p(v); } };
        struct Log2Leaf       { template<typename V> requires requires(const V& v) { std::log2(v); }       constexpr auto operator()(const V& v) const { return std::log2(v); } };
        struct NegateLeaf
        {
            template<typename V>
            requires (
                (!std::same_as<std::remove_cvref_t<V>, bool>) &&
                (!std::unsigned_integral<std::remove_cvref_t<V>>) &&
                std::invocable<std::negate<>, const std::remove_cvref_t<V>&> &&
                std::same_as<std::invoke_result_t<std::negate<>, const std::remove_cvref_t<V>&>, std::remove_cvref_t<V>>
            )
            constexpr auto operator()(const V& v) const
            {
                return -v;
            }
        };

        template<typename ExpT>
        struct PowLeaf
        {
            ExpT exp;
            template<typename V>
            requires requires(const V& v, const ExpT& e) { std::pow(v, e); }
            constexpr auto operator()(const V& v) const { return std::pow(v, exp); }
        };
    }

    template<typename T> requires math_detail::is_math_applicable_v<T, math_detail::AbsLeaf>
    [[nodiscard]] constexpr static auto abs(const T& input) { return math_detail::apply_math_op(input, math_detail::AbsLeaf{}); }
    template<class ExecutionPolicy, typename T> requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> && math_detail::is_math_applicable_v<T, math_detail::AbsLeaf>)
    [[nodiscard]] constexpr static auto abs(ExecutionPolicy&& execution_policy, const T& input) { return math_detail::apply_math_op(std::forward<ExecutionPolicy>(execution_policy), input, math_detail::AbsLeaf{}); }

    //  pow Template Function Implementation
    template<typename T, typename ExpT = double>
    [[nodiscard]] constexpr static auto pow(const T& input, const ExpT exp)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input, auto&& input_exp) {return pow(_input, input_exp); }, exp);
        }
        else
        {
            return std::pow(input, exp);
        }
    }

    //  pow Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T, typename ExpT = double>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto pow(ExecutionPolicy&& execution_policy, const T& input, const ExpT exp)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(std::forward<ExecutionPolicy>(execution_policy), input, [&](auto&& _input, auto&& input_exp) {return pow(std::forward<ExecutionPolicy>(execution_policy), _input, input_exp); }, exp);
        }
        else
        {
            return std::pow(input, exp);
        }
    }
    
    //  sqrt Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto sqrt(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return sqrt(_input); });
        }
        else
        {
            return std::sqrt(input);
        }
    }

    //  sqrt Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto sqrt(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(std::forward<ExecutionPolicy>(execution_policy), input, [&](auto&& _input) {return sqrt(std::forward<ExecutionPolicy>(execution_policy), _input); });
        }
        else
        {
            return std::sqrt(input);
        }
    }

    //  cbrt Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto cbrt(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return cbrt(_input); });
        }
        else
        {
            return std::cbrt(input);
        }
    }

    //  cbrt Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto cbrt(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(std::forward<ExecutionPolicy>(execution_policy), input, [&](auto&& _input) {return cbrt(std::forward<ExecutionPolicy>(execution_policy), _input); });
        }
        else
        {
            return std::cbrt(input);
        }
    }

    //  sin Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto sin(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return sin(_input); });
        }
        else
        {
            return std::sin(input);
        }
    }

    //  sin Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto sin(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(std::forward<ExecutionPolicy>(execution_policy), input, [&](auto&& _input) {return sin(std::forward<ExecutionPolicy>(execution_policy), _input); });
        }
        else
        {
            return std::sin(input);
        }
    }

    //  cos Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto cos(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return cos(_input); });
        }
        else
        {
            return std::cos(input);
        }
    }

    //  cos Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto cos(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(std::forward<ExecutionPolicy>(execution_policy), input, [&](auto&& _input) {return cos(std::forward<ExecutionPolicy>(execution_policy), _input); });
        }
        else
        {
            return std::cos(input);
        }
    }

    //  tan Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto tan(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return tan(_input); });
        }
        else
        {
            return std::tan(input);
        }
    }

    //  tan Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto tan(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(std::forward<ExecutionPolicy>(execution_policy), input, [&](auto&& _input) {return tan(std::forward<ExecutionPolicy>(execution_policy), _input); });
        }
        else
        {
            return std::tan(input);
        }
    }

    //  cot Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto cot(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return cot(_input); });
        }
        else if constexpr (is_complex<T>::value)
        {
            return static_cast<T>(1) / tan(input);
        }
        else
        {
            return 1 / std::tan(input);
        }
    }

    //  cot Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto cot(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(std::forward<ExecutionPolicy>(execution_policy), input, [&](auto&& _input) {return cot(std::forward<ExecutionPolicy>(execution_policy), _input); });
        }
        else if constexpr (is_complex<T>::value)
        {
            return static_cast<T>(1) / tan(input);
        }
        else
        {
            return 1 / std::tan(input);
        }
    }

    //  sec Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto sec(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return 1 / cos(_input); });
        }
        else if constexpr (is_complex<T>::value)
        {
            return static_cast<T>(1) / cos(input);
        }
        else
        {
            return 1 / std::cos(input);
        }
    }

    //  sec Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto sec(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(std::forward<ExecutionPolicy>(execution_policy), input, [&](auto&& _input) {return 1 / cos(std::forward<ExecutionPolicy>(execution_policy), _input); });
        }
        else if constexpr (is_complex<T>::value)
        {
            return static_cast<T>(1) / cos(input);
        }
        else
        {
            return 1 / std::cos(input);
        }
    }

    //  csc Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto csc(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return 1 / std::sin(_input); });
        }
        else
        {
            return 1 / std::sin(input);
        }
    }

    //  csc Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto csc(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(execution_policy, input, [&](auto&& _input) {return 1 / std::sin(_input); });
        }
        else
        {
            return 1 / std::sin(input);
        }
    }

    //  asin Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto asin(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return asin(_input); });
        }
        else
        {
            return std::asin(input);
        }
    }

    //  asin Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto asin(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(execution_policy, input, [&](auto&& _input) {return std::asin(_input); });
        }
        else
        {
            return std::asin(input);
        }
    }

    //  acos Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto acos(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return std::acos(_input); });
        }
        else
        {
            return std::acos(input);
        }
    }

    //  acos Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto acos(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(execution_policy, input, [&](auto&& _input) {return std::acos(_input); });
        }
        else
        {
            return std::acos(input);
        }
    }

    //  atan Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto atan(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return std::atan(_input); });
        }
        else
        {
            return std::atan(input);
        }
    }

    //  atan Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto atan(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(execution_policy, input, [&](auto&& _input) {return std::atan(_input); });
        }
        else
        {
            return std::atan(input);
        }
    }

    //  sinh Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto sinh(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return std::sinh(_input); });
        }
        else
        {
            return std::sinh(input);
        }
    }

    //  sinh Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto sinh(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(execution_policy, input, [&](auto&& _input) {return std::sinh(_input); });
        }
        else
        {
            return std::sinh(input);
        }
    }

    //  cosh Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto cosh(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return std::cosh(_input); });
        }
        else
        {
            return std::cosh(input);
        }
    }

    //  cosh Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto cosh(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(execution_policy, input, [&](auto&& _input) {return std::cosh(_input); });
        }
        else
        {
            return std::cosh(input);
        }
    }

    //  tanh Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto tanh(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return std::tanh(_input); });
        }
        else
        {
            return std::tanh(input);
        }
    }

    //  tanh Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto tanh(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(execution_policy, input, [&](auto&& _input) {return std::tanh(_input); });
        }
        else
        {
            return std::tanh(input);
        }
    }

    //  asinh Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto asinh(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return std::asinh(_input); });
        }
        else
        {
            return std::asinh(input);
        }
    }

    //  asinh Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto asinh(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(execution_policy, input, [&](auto&& _input) {return std::asinh(_input); });
        }
        else
        {
            return std::asinh(input);
        }
    }

    //  acosh Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto acosh(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return acosh(_input); });
        }
        else
        {
            return std::acosh(input);
        }
    }

    //  acosh Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto acosh(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(execution_policy, input, [&](auto&& _input) {return acosh(_input); });
        }
        else
        {
            return std::acosh(input);
        }
    }

    //  atanh Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto atanh(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return atanh(_input); });
        }
        else
        {
            return std::atanh(input);
        }
    }

    //  atanh Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto atanh(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(execution_policy, input, [&](auto&& _input) {return atanh(_input); });
        }
        else
        {
            return std::atanh(input);
        }
    }

    //  erf Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto erf(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return erf(_input); });
        }
        else
        {
            return std::erf(input);
        }
    }

    //  erf Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto erf(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(execution_policy, input, [&](auto&& _input) {return erf(_input); });
        }
        else
        {
            return std::erf(input);
        }
    }

    //  erfc Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto erfc(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return erfc(_input); });
        }
        else
        {
            return std::erfc(input);
        }
    }

    //  erfc Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto erfc(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(std::forward<ExecutionPolicy>(execution_policy), input, [&](auto&& _input) {return erfc(std::forward<ExecutionPolicy>(execution_policy), _input); });
        }
        else
        {
            return std::erfc(input);
        }
    }

    //  lgamma Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto lgamma(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return lgamma(_input); });
        }
        else
        {
            return std::lgamma(input);
        }
    }

    //  lgamma Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto lgamma(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return lgamma(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::lgamma(input);
        }
    }

    //  tgamma Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto tgamma(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return tgamma(_input); });
        }
        else
        {
            return std::tgamma(input);
        }
    }

    //  tgamma Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto tgamma(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return tgamma(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::tgamma(input);
        }
    }

    //  ceil Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto ceil(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return ceil(_input); });
        }
        else
        {
            return std::ceil(input);
        }
    }

    //  ceil Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto ceil(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return ceil(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::ceil(input);
        }
    }

    //  floor Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto floor(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return floor(_input); });
        }
        else
        {
            return std::floor(input);
        }
    }

    //  floor Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto floor(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return floor(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::floor(input);
        }
    }

    //  trunc Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto trunc(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return trunc(_input); });
        }
        else
        {
            return std::trunc(input);
        }
    }

    //  trunc Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto trunc(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return trunc(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::trunc(input);
        }
    }

    //  nearbyint Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto nearbyint(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return nearbyint(_input); });
        }
        else
        {
            return std::nearbyint(input);
        }
    }

    //  nearbyint Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto nearbyint(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return nearbyint(std::forward<ExecutionPolicy>(execution_policy), _input); });
        }
        else
        {
            return std::nearbyint(input);
        }
    }

    //  rint Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto rint(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return rint(_input); });
        }
        else
        {
            return std::rint(input);
        }
    }

    //  rint Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto rint(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return rint(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::rint(input);
        }
    }

    //  ilogb Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto ilogb(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return ilogb(_input); });
        }
        else
        {
            return std::ilogb(input);
        }
    }

    //  ilogb Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto ilogb(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return ilogb(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::ilogb(input);
        }
    }

    //  logb Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto logb(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return logb(_input); });
        }
        else
        {
            return std::logb(input);
        }
    }

    //  logb Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto logb(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return logb(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::logb(input);
        }
    }

    //  fpclassify Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto fpclassify(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return fpclassify(_input); });
        }
        else
        {
            return std::fpclassify(input);
        }
    }

    //  fpclassify Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto fpclassify(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return fpclassify(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::fpclassify(input);
        }
    }

    //  isfinite Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto isfinite(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return isfinite(_input); });
        }
        else
        {
            return std::isfinite(input);
        }
    }

    //  isfinite Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto isfinite(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return isfinite(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::isfinite(input);
        }
    }

    //  isinf Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto isinf(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return isinf(_input); });
        }
        else
        {
            return std::isinf(input);
        }
    }

    //  isinf Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto isinf(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return isinf(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::isinf(input);
        }
    }

    //  isnan Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto isnan(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return isnan(_input); });
        }
        else
        {
            return std::isnan(input);
        }
    }

    //  isnan Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto isnan(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return isnan(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::isnan(input);
        }
    }

    //  isnormal Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto isnormal(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return isnormal(_input); });
        }
        else
        {
            return std::isnormal(input);
        }
    }

    //  isnormal Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto isnormal(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return isnormal(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::isnormal(input);
        }
    }

    //  signbit Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto signbit(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return signbit(_input); });
        }
        else
        {
            return std::signbit(input);
        }
    }

    //  signbit Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto signbit(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return signbit(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::signbit(input);
        }
    }

    //  exp Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto exp(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return exp(_input); });
        }
        else
        {
            return std::exp(input);
        }
    }

    //  exp Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto exp(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return exp(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::exp(input);
        }
    }

    //  exp2 Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto exp2(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return exp2(_input); });
        }
        else
        {
            return std::exp2(input);
        }
    }

    //  exp2 Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto exp2(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return exp2(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::exp2(input);
        }
    }

    //  expm1 Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto expm1(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return expm1(_input); });
        }
        else
        {
            return std::expm1(input);
        }
    }

    //  expm1 Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto expm1(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return expm1(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::expm1(input);
        }
    }

    //  log Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto log(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return log(_input); });
        }
        else
        {
            return std::log(input);
        }
    }

    //  log Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto log(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return log(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::log(input);
        }
    }

    //  log10 Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto log10(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return log10(_input); });
        }
        else
        {
            return std::log10(input);
        }
    }

    //  log10 Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto log10(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return log10(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::log10(input);
        }
    }

    //  log1p Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto log1p(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return log1p(_input); });
        }
        else
        {
            return std::log1p(input);
        }
    }

    //  log1p Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto log1p(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return log1p(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::log1p(input);
        }
    }

    //  log2 Template Function Implementation
    template<typename T>
    [[nodiscard]] constexpr static auto log2(const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(input, [&](auto&& _input) {return log2(_input); });
        }
        else
        {
            return std::log2(input);
        }
    }

    //  log2 Template Function Implementation (the version with execution policy)
    template<class ExecutionPolicy, typename T>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
    [[nodiscard]] constexpr static auto log2(ExecutionPolicy&& execution_policy, const T& input)
    {
        if constexpr (Multichannel<T>)
        {
            return apply_multichannel(
                std::forward<ExecutionPolicy>(execution_policy),
                input,
                [&](auto&& _input) {return log2(std::forward<ExecutionPolicy>(execution_policy), _input); }
            );
        }
        else
        {
            return std::log2(input);
        }
    }

    // sum_first_element Template Function Implementation
    template <typename FirstT, typename SecondT, class Function = std::plus<FirstT>>
    requires(std::regular_invocable<Function, FirstT, FirstT>)
    constexpr static FirstT sum_first_element(const std::vector<std::pair<FirstT, SecondT>>& pairs, const Function& f = Function{})
    {
        FirstT sum{};
        for (auto const& [first, second] : pairs)
        {
            sum = std::invoke(f, sum, first);
        }
        return sum;
    }

    //  sum_first_element Template Function Implementation (with execution policy)
    template <class ExPo, typename FirstT, typename SecondT, class Function = std::plus<FirstT>>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExPo>> and
             std::regular_invocable<Function, FirstT, FirstT>)
    constexpr static FirstT sum_first_element(ExPo&& execution_policy, const std::vector<std::pair<FirstT, SecondT>>& pairs, const Function& f = Function{})
    {
        const std::size_t size = pairs.size();
        std::vector<FirstT> first_elements(size);
        std::transform(
            std::forward<ExPo>(execution_policy),
            std::ranges::cbegin(pairs),
            std::ranges::cend(pairs),
            std::ranges::begin(first_elements),
            [](auto const& pair) { return pair.first; });
        return std::reduce(std::forward<ExPo>(execution_policy), std::ranges::cbegin(first_elements), std::ranges::cend(first_elements), FirstT{}, f);
    }

    // sum_first_element Template Function Implementation
    template <typename KeyT, typename ValueT, class Function = std::plus<KeyT>>
    requires(std::regular_invocable<Function, KeyT, KeyT>)
    constexpr static KeyT sum_first_element(const std::map<KeyT, ValueT>& map, const Function& f = Function{})
    {
        KeyT sum{};
        for (const auto& [key, value] : map)
        {
            sum = std::invoke(f, sum, key);
        }
        return sum;
    }

    //  sum_second_element Template Function Implementation
    template <typename FirstT, typename SecondT, class Function = std::plus<SecondT>>
    requires(std::regular_invocable<Function, SecondT, SecondT>)
    constexpr static SecondT sum_second_element(const std::vector<std::pair<FirstT, SecondT>>& pairs, const Function& f = Function{})
    {
        SecondT sum{};
        for (auto const& [first, second] : pairs)
        {
            sum = std::invoke(f, sum, second);
        }
        return sum;
    }

    //  sum_second_element Template Function Implementation (with execution policy)
    template <class ExPo, typename FirstT, typename SecondT, class Function = std::plus<SecondT>>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExPo>> and
             std::regular_invocable<Function, SecondT, SecondT>)
    constexpr static SecondT sum_second_element(ExPo&& execution_policy, const std::vector<std::pair<FirstT, SecondT>>& pairs, const Function& f = Function{})
    {
        const std::size_t size = pairs.size();
        std::vector<SecondT> second_elements(size);
        std::transform(
            std::forward<ExPo>(execution_policy),
            std::ranges::cbegin(pairs),
            std::ranges::cend(pairs),
            std::ranges::begin(second_elements),
            [&](auto const& pair) { return pair.second; });
        return std::reduce(std::forward<ExPo>(execution_policy), std::ranges::cbegin(second_elements), std::ranges::cend(second_elements), SecondT{}, f);
    }

    //  sum_second_element Template Function Implementation
    template <typename KeyT, typename ValueT, class Function = std::plus<ValueT>>
    requires(std::regular_invocable<Function, ValueT, ValueT>)
    constexpr static ValueT sum_second_element(const std::map<KeyT, ValueT>& map, const Function& f = Function{})
    {
        ValueT sum{};
        for (const auto& [key, value] : map)
        {
            sum = std::invoke(f, sum, value);
        }
        return sum;
    }

    // sum_n_th_element Template Function Implementation
    template <std::size_t N, class ExPo, typename TupleT, class ElementT = std::tuple_element_t<N, TupleT>, class Function = std::plus<ElementT>>
    requires(std::is_execution_policy_v<std::remove_cvref_t<ExPo>> and
             std::regular_invocable<Function, ElementT, ElementT> and
             (N < std::tuple_size_v<TupleT>))
    constexpr static auto sum_n_th_element(ExPo&& execution_policy, const std::vector<TupleT>& tuples, const ElementT initVal = ElementT{}, const Function& f = Function{})
    {
        const std::size_t size = tuples.size();
        std::vector<ElementT> elements(size);
        std::transform(std::forward<ExPo>(execution_policy), std::ranges::cbegin(tuples), std::ranges::cend(tuples), std::ranges::begin(elements),
                       [&](const auto& tup) { return std::get<N>(tup); });
        return std::reduce(std::forward<ExPo>(execution_policy), std::ranges::cbegin(elements), std::ranges::cend(elements), initVal, f);
    }

    //  sum_n_th_element Template Function Implementation
    template <std::size_t N, typename TupleT, class ElementT = std::tuple_element_t<N, TupleT>, class Function = std::plus<ElementT>>
    requires(std::regular_invocable<Function, ElementT, ElementT> and
             (N < std::tuple_size_v<TupleT>))
    constexpr static auto sum_n_th_element(const std::vector<TupleT>& tuples, const ElementT initVal = ElementT{}, const Function& f = Function{})
    {
        return sum_n_th_element<N>(std::execution::seq, tuples, initVal, f);
    }

    //  Formatter class implementation
    //  Copy from https://stackoverflow.com/a/12262626/6667035
    class Formatter
    {
    public:
        Formatter() {}
        ~Formatter() {}

        template <typename Type>
        Formatter& operator << (const Type& value)
        {
            stream_ << value;
            return *this;
        }

        std::string str() const { return stream_.str(); }
        operator std::string() const { return stream_.str(); }

        enum ConvertToString
        {
            to_str
        };
        std::string operator >> (ConvertToString) { return stream_.str(); }

    private:
        std::stringstream stream_;

        Formatter(const Formatter&);
        Formatter& operator = (Formatter&);
    };

    //  to_map template function implementation (from std::multimap)
    //  Converts a std::multimap to a std::map, preserving the first inserted value
    //  for each key along with the original comparator and allocator.
    template<typename Key, typename T, typename Compare, typename Allocator>
    requires(std::strict_weak_order<Compare, Key, Key>)
    constexpr static auto to_map(
        const std::multimap<Key, T, Compare, Allocator>& multi_map
    )
    {
        return std::map<Key, T, Compare, Allocator>(
            std::ranges::cbegin(multi_map),
            std::ranges::cend(multi_map),
            multi_map.key_comp(),
            multi_map.get_allocator()
        );
    }

    //  to_map template function implementation (from generic key-value range)
    //  Converts any non-associative input_range of pair-like elements into a std::map
    template<
        std::ranges::input_range RangeT,
        typename ElementT = std::remove_cvref_t<std::ranges::range_value_t<RangeT>>,
        typename Key = std::remove_const_t<typename ElementT::first_type>,
        typename T = typename ElementT::second_type,
        typename Compare = std::less<Key>
    >
    requires (
        (not requires { typename std::remove_cvref_t<RangeT>::key_compare; }) and
        requires(const ElementT& e) { e.first; e.second; } and
        std::strict_weak_order<Compare, Key, Key>
    )
    constexpr static auto to_map(
        const RangeT& input_range,
        const Compare comp = Compare{}
    )
    {
        std::map<Key, T, Compare> output(comp);
        for (const auto& element : input_range)
        {
            output.emplace(element.first, element.second);
        }
        return output;
    }
}

#endif