#ifndef Histogram_H
#define Histogram_H

#include <algorithm>
#include <chrono>
#include <concepts>
#include <execution>
#include <functional>
#include <iostream>
#include <map>
#include <numeric>
#ifdef __cpp_lib_print
#include <print>
#endif
#include <ranges>
#include <utility>
#include <type_traits>
#include <variant>
#include <vector>
#include "image.h"

namespace TinyDIP
{
    // Concept checking if a multi-channel pixel struct has totally ordered channel elements
    template<class T>
    concept multi_channel_totally_ordered = requires(const T& a)
    {
        a.channels[0];
        std::ranges::size(a.channels);
        requires std::totally_ordered<std::remove_cvref_t<decltype(a.channels[0])>>;
    };

    template<class T>
    concept histogram_element = std::totally_ordered<T> || multi_channel_totally_ordered<T>;

    // Comparator supporting both scalar totally_ordered types and multi-channel pixel types
    template<class ElementT>
    requires histogram_element<ElementT>
    struct HistogramKeyLess
    {
        constexpr bool operator()(const ElementT& a, const ElementT& b) const noexcept
        {
            if constexpr (std::totally_ordered<ElementT>)
            {
                return a < b;
            }
            else if constexpr (multi_channel_totally_ordered<ElementT>)
            {
                return std::ranges::lexicographical_compare(a.channels, b.channels);
            }
        }
    };

    template<class ElementT, class CountT = std::size_t>
    requires(histogram_element<ElementT>)
    class Histogram
    {
    public:
        using element_type = ElementT;
        using count_type = CountT;
        using map_type = std::map<ElementT, CountT, HistogramKeyLess<ElementT>>;
        static constexpr bool is_dense_v = (std::same_as<ElementT, std::uint8_t>) or
                                           (std::same_as<ElementT, std::uint16_t>);

    private:
        static constexpr bool is_dense = is_dense_v;
        std::variant<std::vector<CountT>, map_type> histogram;

        [[nodiscard]] constexpr auto& active_storage() noexcept
        {
            if constexpr (is_dense) { return std::get<std::vector<CountT>>(histogram); }
            else { return std::get<map_type>(histogram); }
        }

        [[nodiscard]] constexpr const auto& active_storage() const noexcept
        {
            if constexpr (is_dense) { return std::get<std::vector<CountT>>(histogram); }
            else { return std::get<map_type>(histogram); }
        }

    public:
        // Histogram constructor
        // Explicitly initialize based on ElementT type
        Histogram()
        {
            if constexpr (is_dense)
            {
                histogram.template emplace<std::vector<CountT>>(
                    static_cast<std::size_t>(std::numeric_limits<ElementT>::max()) + 1, CountT{0});
            }
            else
            {
                histogram.template emplace<map_type>();
            }
        }

        Histogram(const map_type& input)
        {
            histogram = input;
        }

        Histogram(map_type&& input)
        {
            histogram = std::move(input);
        }

        template<class Comp>
        requires (!std::same_as<Comp, HistogramKeyLess<ElementT>> &&
                  std::strict_weak_order<Comp, ElementT, ElementT>)
        Histogram(const std::map<ElementT, CountT, Comp>& input)
            : histogram(std::in_place_type<map_type>, std::ranges::begin(input), std::ranges::end(input))
        {
        }

        Histogram(const std::vector<CountT>& input) : histogram(input) {}

        Histogram(std::vector<CountT>&& input) : histogram(std::move(input)) {}

        //  Histogram constructor from Image (Delegates initialization to default constructor)
        Histogram(const Image<ElementT>& input) : Histogram()
        {
            for (const auto& elem : input.getImageData())
            {
                addCount(elem);
            }
        }

        //  getCount member function implementation
        constexpr auto getCount(const ElementT& input) const
        {
            if constexpr (is_dense)
            {
                return std::get<std::vector<CountT>>(histogram).at(static_cast<std::size_t>(input));
            }
            else
            {
                const auto& map_ref = std::get<map_type>(histogram);
                if (auto search = map_ref.find(input); search != std::ranges::cend(map_ref))
                {
                    return search->second;
                }
                else
                {
                    return CountT{ 0 };
                }
            }
        }

        //  getCountSum member function with execution policy
        template<class ExecutionPolicy>
        requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
        constexpr auto getCountSum(ExecutionPolicy&& execution_policy) const
        {
            CountT output{};
            if constexpr (is_dense)
            {
                const auto& data = std::get<std::vector<CountT>>(histogram);
                return std::reduce(
                    std::forward<ExecutionPolicy>(execution_policy),
                    std::ranges::cbegin(data),
                    std::ranges::cend(data),
                    output);
            }
            else
            {
                const auto& map_ref = std::get<map_type>(histogram);
                auto values_view = map_ref | std::views::values;
                return std::reduce(
                    std::forward<ExecutionPolicy>(execution_policy),
                    std::ranges::cbegin(values_view),
                    std::ranges::cend(values_view),
                    output);
            }
        }

        //  getCountSum member function without execution policy
        constexpr auto getCountSum() const
        {
            return getCountSum(std::execution::seq);
        }

        //  addCount member function (In-place O(1) update)
        constexpr Histogram& addCount(const ElementT& input)
        {
            if constexpr (is_dense)
            {
                ++active_storage()[static_cast<std::size_t>(input)];
            }
            else
            {
                ++active_storage()[input];
            }
            return *this;
        }

        //  normalize Template Function Implementation with Execution Policy
        template<class ExecutionPolicy, class ProbabilityType = double>
        requires(std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>)
        constexpr auto normalize(ExecutionPolicy&& execution_policy) const
        {
            auto count_sum = static_cast<ProbabilityType>(getCountSum(std::forward<ExecutionPolicy>(execution_policy)));
            if constexpr (is_dense)
            {
                std::vector<ProbabilityType> output(static_cast<std::size_t>(std::numeric_limits<ElementT>::max()) + 1);
                const auto& get_result = std::get<std::vector<CountT>>(histogram);
                for (std::size_t i = 0; i < get_result.size(); ++i)
                {
                    output[i] = (count_sum != ProbabilityType{0})
                        ? static_cast<ProbabilityType>(get_result[i]) / count_sum
                        : ProbabilityType{0};
                }
                return Histogram<ElementT, ProbabilityType>{output};
            }
            else
            {
                typename Histogram<ElementT, ProbabilityType>::map_type output;
                const auto& get_result = std::get<map_type>(histogram);
                for (const auto& [key, value] : get_result)
                {
                    output.emplace(key, (count_sum != ProbabilityType{0})
                        ? static_cast<ProbabilityType>(value) / count_sum
                        : ProbabilityType{0});
                }
                return Histogram<ElementT, ProbabilityType>{output};
            }
        }

        //  normalize Template Function Implementation without Execution Policy
        template<class ProbabilityType = double>
        constexpr auto normalize() const
        {
            return normalize<const std::execution::sequenced_policy&, ProbabilityType>(std::execution::seq);
        }

        constexpr auto size() const
        {
            if constexpr (is_dense)
            {
                const auto& get_result = std::get<std::vector<CountT>>(histogram);
                return get_result.size();
            }
            else
            {
                const auto& get_result = std::get<map_type>(histogram);
                return get_result.size();
            }
        }

        //  to_probabilities_vector member function with execution policy
        template<class ExecutionPolicy, class FloatingType = double>
        requires((std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>>) and
                 (std::floating_point<FloatingType>) and
                 (std::convertible_to<ElementT, std::size_t>))
        constexpr std::vector<FloatingType> to_probabilities_vector(ExecutionPolicy&& execution_policy) const
        {
            std::vector<FloatingType> probabilities;
            if constexpr (is_dense)
            {
                probabilities.resize(static_cast<std::size_t>(std::numeric_limits<ElementT>::max()) + 1);
                auto total_count = getCountSum(std::forward<ExecutionPolicy>(execution_policy));
                for (std::size_t i = 0; i < probabilities.size(); ++i)
                {
                    probabilities[i] = (total_count != CountT{0})
                        ? static_cast<FloatingType>(getCount(static_cast<ElementT>(i))) / static_cast<FloatingType>(total_count)
                        : FloatingType{0};
                }
            }
            else
            {
                std::vector<std::pair<ElementT, FloatingType>> probability_vector;
                probability_vector.reserve(size());
                auto total_count = getCountSum(std::forward<ExecutionPolicy>(execution_policy));
                for (const auto& [key, value] : *this)
                {
                    probability_vector.emplace_back(
                        key,
                        (total_count != CountT{0})
                            ? static_cast<FloatingType>(value) / static_cast<FloatingType>(total_count)
                            : FloatingType{0});
                }
                if (!probability_vector.empty())
                {
                    std::sort(std::forward<ExecutionPolicy>(execution_policy), probability_vector.begin(), probability_vector.end(),
                        [](const auto& a, const auto& b) { return HistogramKeyLess<ElementT>{}(a.first, b.first); });
                    probabilities.resize(static_cast<std::size_t>(probability_vector.back().first) + 1, FloatingType{0});
                    for (const auto& pair : probability_vector)
                    {
                        probabilities[static_cast<std::size_t>(pair.first)] = pair.second;
                    }
                }
            }
            return probabilities;
        }

        //  to_probabilities_vector member function without execution policy
        template<class FloatingType = double>
        requires(std::floating_point<FloatingType> and std::convertible_to<ElementT, std::size_t>)
        constexpr std::vector<FloatingType> to_probabilities_vector() const
        {
            return to_probabilities_vector<const std::execution::sequenced_policy&, FloatingType>(std::execution::seq);
        }

        auto cbegin() const
        {
            if constexpr (is_dense)
            {
                const auto& get_result = std::get<std::vector<CountT>>(histogram);
                return get_result.cbegin();
            }
            else
            {
                const auto& get_result = std::get<map_type>(histogram);
                return get_result.cbegin();
            }
        }

        auto cend() const
        {
            if constexpr (is_dense)
            {
                const auto& get_result = std::get<std::vector<CountT>>(histogram);
                return get_result.cend();
            }
            else
            {
                const auto& get_result = std::get<map_type>(histogram);
                return get_result.cend();
            }
        }

        auto begin() const
        {
            if constexpr (is_dense)
            {
                const auto& get_result = std::get<std::vector<CountT>>(histogram);
                return get_result.cbegin();
            }
            else
            {
                const auto& get_result = std::get<map_type>(histogram);
                return get_result.cbegin();
            }
        }

        auto end() const
        {
            if constexpr (is_dense)
            {
                const auto& get_result = std::get<std::vector<CountT>>(histogram);
                return get_result.cend();
            }
            else
            {
                const auto& get_result = std::get<map_type>(histogram);
                return get_result.cend();
            }
        }

        auto begin()
        {
            if constexpr (is_dense)
            {
                auto& get_result = std::get<std::vector<CountT>>(histogram);
                return get_result.begin();
            }
            else
            {
                auto& get_result = std::get<map_type>(histogram);
                return get_result.begin();
            }
        }

        auto end()
        {
            if constexpr (is_dense)
            {
                auto& get_result = std::get<std::vector<CountT>>(histogram);
                return get_result.end();
            }
            else
            {
                auto& get_result = std::get<map_type>(histogram);
                return get_result.end();
            }
        }

        // += operator to add two Histograms
        Histogram& operator+=(const Histogram& other)
        {
            if constexpr (is_dense)
            {
                auto& get_result = std::get<std::vector<CountT>>(histogram);
                const auto& get_result_other = std::get<std::vector<CountT>>(other.histogram);
                if (get_result.size() != get_result_other.size())
                {
                    throw std::runtime_error("Size mismatched for vector-based histograms!");
                }
                for (std::size_t i = 0; i < get_result.size(); ++i)
                {
                    get_result[i] += get_result_other[i];
                }
            }
            else
            {
                auto& get_result = std::get<map_type>(histogram);
                const auto& get_result_other = std::get<map_type>(other.histogram);
                for (const auto& [key, value] : get_result_other)
                {
                    get_result[key] += value;
                }
            }
            return *this;
        }

        // operator+ (using operator+=)
        Histogram operator+(const Histogram& other) const
        {
            Histogram result = *this;
            result += other;
            return result;
        }

        // -= operator to subtract two Histograms
        Histogram& operator-=(const Histogram& other)
        {
            if constexpr (is_dense)
            {
                auto& get_result = std::get<std::vector<CountT>>(histogram);
                const auto& get_result_other = std::get<std::vector<CountT>>(other.histogram);
                if (get_result.size() != get_result_other.size())
                {
                    throw std::runtime_error("Size mismatched!");
                }
                for (std::size_t i = 0; i < get_result.size(); ++i)
                {
                    if (get_result[i] >= get_result_other[i])
                    {
                        get_result[i] -= get_result_other[i];
                    }
                    else
                    {
                        get_result[i] = 0;
                    }
                }
            }
            else
            {
                auto& get_result = std::get<map_type>(histogram);
                const auto& get_result_other = std::get<map_type>(other.histogram);
                for (const auto& [key, value] : get_result_other)
                {
                    if (get_result.contains(key))
                    {
                        if (get_result.at(key) >= value)
                        {
                            get_result[key] -= value;
                        }
                        else
                        {
                            get_result[key] = 0;
                        }
                    }
                }
            }
            return *this;
        }

        // operator- (using operator-=)
        Histogram operator-(const Histogram& other) const
        {
            Histogram result = *this;
            result -= other;
            return result;
        }

        // operator[] to access and modify counts
        CountT& operator[](const ElementT& key)
        {
            if constexpr (is_dense)
            {
                auto& get_result = std::get<std::vector<CountT>>(histogram);
                if (static_cast<std::size_t>(key) >= get_result.size())
                {
                    std::cerr << "key = " << +key << '\n';
                    throw std::out_of_range("Index out of range");
                }
                return get_result[static_cast<std::size_t>(key)];
            }
            else
            {
                return std::get<map_type>(histogram)[key];
            }
        }

        // const operator[] Implementation
        const CountT& operator[](const ElementT& key) const
        {
            static const CountT zero_count = CountT{0};
            const auto& get_result = active_storage();
            if constexpr (is_dense)
            {
                if (static_cast<std::size_t>(key) >= get_result.size())
                {
                    return zero_count;
                }
                return get_result[static_cast<std::size_t>(key)];
            }
            else
            {
                if (auto it = get_result.find(key); it != std::ranges::cend(get_result))
                {
                    return it->second;
                }
                return zero_count;
            }
        }

        //  abs member function implementation with execution policy
        template<class ExecutionPolicy>
        requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> and
                  requires(const CountT& c) { TinyDIP::abs(c); })
        [[nodiscard]] constexpr auto abs(ExecutionPolicy&& execution_policy) const
        {
            using OutCountT = std::remove_cvref_t<decltype(TinyDIP::abs(std::declval<const CountT&>()))>;
            using PolicyT = std::remove_cvref_t<ExecutionPolicy>;
            constexpr bool run_seq = std::same_as<PolicyT, std::execution::sequenced_policy> ||
                                     std::same_as<PolicyT, std::execution::unsequenced_policy>;
            if constexpr (is_unsigned_data_v<CountT> || std::same_as<CountT, bool>)
            {
                return *this;
            }
            else if constexpr (is_dense)
            {
                const auto& get_result = std::get<std::vector<CountT>>(histogram);
                std::vector<OutCountT> output(get_result.size());
                if (std::is_constant_evaluated() || run_seq || std::same_as<OutCountT, bool>)
                {
                    for (std::size_t i = 0; i < get_result.size(); ++i)
                    {
                        output[i] = TinyDIP::abs(get_result[i]);
                    }
                }
                else
                {
                    std::transform(
                        std::forward<ExecutionPolicy>(execution_policy),
                        std::ranges::cbegin(get_result),
                        std::ranges::cend(get_result),
                        std::ranges::begin(output),
                        [](const auto& val) { return TinyDIP::abs(val); }
                    );
                }
                return Histogram<ElementT, OutCountT>{ std::move(output) };
            }
            else
            {
                const auto& get_result = std::get<map_type>(histogram);
                if constexpr (std::same_as<OutCountT, CountT>)
                {
                    map_type output = get_result;
                    if (std::is_constant_evaluated() || run_seq)
                    {
                        for (auto& [key, value] : output)
                        {
                            value = TinyDIP::abs(value);
                        }
                    }
                    else
                    {
                        std::for_each(
                            std::forward<ExecutionPolicy>(execution_policy),
                            std::ranges::begin(output),
                            std::ranges::end(output),
                            [](auto& kv) { kv.second = TinyDIP::abs(kv.second); }
                        );
                    }
                    return Histogram<ElementT, OutCountT>{ std::move(output) };
                }
                else
                {
                    typename Histogram<ElementT, OutCountT>::map_type output;
                    if (std::is_constant_evaluated() || run_seq)
                    {
                        for (const auto& [key, value] : get_result)
                        {
                            output.emplace_hint(std::ranges::end(output), key, TinyDIP::abs(value));
                        }
                        return Histogram<ElementT, OutCountT>{ std::move(output) };
                    }
                    for (const auto& [key, value] : get_result)
                    {
                        output.emplace_hint(std::ranges::end(output), key, OutCountT{});
                    }
                    std::vector<std::pair<const CountT*, OutCountT*>> ptr_pairs;
                    ptr_pairs.reserve(get_result.size());
                    auto src_it = std::ranges::cbegin(get_result);
                    for (auto dst_it = std::ranges::begin(output); dst_it != std::ranges::end(output); ++dst_it, ++src_it)
                    {
                        ptr_pairs.emplace_back(&(src_it->second), &(dst_it->second));
                    }
                    std::for_each(
                        std::forward<ExecutionPolicy>(execution_policy),
                        std::ranges::begin(ptr_pairs),
                        std::ranges::end(ptr_pairs),
                        [](const auto& p) { *(p.second) = TinyDIP::abs(*(p.first)); }
                    );
                    return Histogram<ElementT, OutCountT>{ std::move(output) };
                }
            }
        }

        //  abs member function implementation without execution policy (delegates to seq)
        [[nodiscard]] constexpr auto abs() const
        requires requires(const CountT& c) { TinyDIP::abs(c); }
        {
            return abs(std::execution::seq);
        }
    };

    template <typename T>
    struct is_Histogram : std::false_type {};

    template <typename ElementT, typename CountT>
    struct is_Histogram<Histogram<ElementT, CountT>> : std::true_type {};

    template <typename T>
    inline constexpr bool is_Histogram_v = is_Histogram<std::remove_cvref_t<T>>::value;

    //  abs template function implementation for Histogram
    template<class ElementT, class CountT>
    requires (histogram_element<ElementT> and requires(const CountT& c) { TinyDIP::abs(c); })
    [[nodiscard]] constexpr auto abs(const Histogram<ElementT, CountT>& input)
    {
        return input.abs();
    }

    //  abs template function implementation for Histogram (with Execution Policy)
    template<class ExecutionPolicy, class ElementT, class CountT>
    requires (std::is_execution_policy_v<std::remove_cvref_t<ExecutionPolicy>> and
              histogram_element<ElementT> and
              requires(const CountT& c) { TinyDIP::abs(c); })
    [[nodiscard]] constexpr auto abs(ExecutionPolicy&& execution_policy, const Histogram<ElementT, CountT>& input)
    {
        return input.abs(std::forward<ExecutionPolicy>(execution_policy));
    }

}

#endif