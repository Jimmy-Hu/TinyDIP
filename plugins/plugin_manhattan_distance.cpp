/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for manhattan_distance command */

#include "plugin_distance_common.h"

namespace handlers
{
    namespace detail_manhattan_distance
    {
        struct ManhattanKernel
        {
            template <typename T, typename OStreamT = std::ostream>
            requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
            static constexpr std::any compute(
                const T& a,
                const T& b,
                const std::string_view policy_str,
                OStreamT& os)
            {
                using DecayedT = std::remove_cvref_t<T>;

                if constexpr (TinyDIP::is_Image<DecayedT>::value)
                {
                    using ElemT = TinyDIP::extract_image_element_t<DecayedT>;

                    TinyDIP::check_size_same(a, b);

                    if constexpr (std::is_arithmetic_v<ElemT>)
                    {
                        auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                            requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                        {
                            return TinyDIP::two_input_map_reduce(
                                std::forward<ExecPolicy>(exec_policy),
                                a.getImageData(),
                                b.getImageData(),
                                0.0,
                                [](const ElemT& e1, const ElemT& e2) -> double
                                {
                                    return std::abs(static_cast<double>(e1) - static_cast<double>(e2));
                                }
                            );
                        };
                        auto exec_default = [&]() -> std::any
                        {
                            if constexpr (requires { TinyDIP::manhattan_distance(a, b); })
                            {
                                return static_cast<double>(TinyDIP::manhattan_distance(a, b));
                            }
                            else
                            {
                                return exec_policy(std::execution::seq);
                            }
                        };
                        return dispatch_policy_string(policy_str, exec_policy, exec_default, os);
                    }
                    else if constexpr (is_std_complex_v<ElemT>)
                    {
                        return detail_distance::reduce_complex_image_distance(
                            a,
                            b,
                            policy_str,
                            os,
                            [](const std::complex<double>& diff) { return std::abs(diff); },
                            [](const double l1_sum) { return l1_sum; }
                        );
                    }
                    else if constexpr (detail_distance::is_three_channel_image<DecayedT>::value)
                    {
                        using ChanT = std::remove_cvref_t<decltype(std::declval<ElemT>().channels[0])>;
                        auto mc_to_vec = [](const TinyDIP::MultiChannel<double, 3>& mc) -> std::vector<double>
                        {
                            return std::vector<double>{ mc.channels[0], mc.channels[1], mc.channels[2] };
                        };

                        if constexpr (std::is_arithmetic_v<ChanT>)
                        {
                            auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                                requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                            {
                                const auto mc_sum = TinyDIP::two_input_map_reduce(
                                    std::forward<ExecPolicy>(exec_policy),
                                    a.getImageData(),
                                    b.getImageData(),
                                    TinyDIP::MultiChannel<double, 3>{},
                                    [](const ElemT& p1, const ElemT& p2) -> TinyDIP::MultiChannel<double, 3>
                                    {
                                        return TinyDIP::MultiChannel<double, 3>{
                                            std::array<double, 3>{
                                                std::abs(static_cast<double>(p1.channels[0]) - static_cast<double>(p2.channels[0])),
                                                std::abs(static_cast<double>(p1.channels[1]) - static_cast<double>(p2.channels[1])),
                                                std::abs(static_cast<double>(p1.channels[2]) - static_cast<double>(p2.channels[2]))
                                            }
                                        };
                                    }
                                );
                                return mc_to_vec(mc_sum);
                            };
                            auto exec_default = [&]() -> std::any
                            {
                                if constexpr (requires { TinyDIP::manhattan_distance(a, b); })
                                {
                                    return TinyDIP::manhattan_distance(a, b);
                                }
                                else
                                {
                                    return exec_policy(std::execution::seq);
                                }
                            };
                            return dispatch_policy_string(policy_str, exec_policy, exec_default, os);
                        }
                        else if constexpr (is_std_complex_v<ChanT>)
                        {
                            return detail_distance::reduce_complex_mc3_image_distance(
                                a,
                                b,
                                policy_str,
                                os,
                                [](const std::complex<double>& diff) { return std::abs(diff); },
                                mc_to_vec
                            );
                        }
                        else
                        {
                            throw std::invalid_argument("Unsupported MultiChannel image type for manhattan_distance.");
                        }
                    }
                    else
                    {
                        throw std::invalid_argument("Unsupported image type for manhattan_distance.");
                    }
                }
                else if constexpr (std::ranges::input_range<DecayedT> && !std::same_as<DecayedT, detail_distance::Point3D>)
                {
                    using ElemT = std::remove_cvref_t<std::ranges::range_value_t<DecayedT>>;

                    if (std::ranges::distance(a) != std::ranges::distance(b))
                    {
                        throw std::runtime_error("Ranges must have the same size for Manhattan distance calculation.");
                    }

                    if constexpr (std::is_arithmetic_v<ElemT>)
                    {
                        auto abs_diff = [](const ElemT& x, const ElemT& y) -> double
                        {
                            return std::abs(static_cast<double>(x) - static_cast<double>(y));
                        };
                        auto exec_default = [&]() -> std::any
                        {
                            return std::transform_reduce(
                                std::ranges::cbegin(a), std::ranges::cend(a),
                                std::ranges::cbegin(b), 0.0, std::plus<>{}, abs_diff
                            );
                        };
                        auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                            requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                        {
                            return std::transform_reduce(
                                std::forward<ExecPolicy>(exec_policy),
                                std::ranges::cbegin(a), std::ranges::cend(a),
                                std::ranges::cbegin(b), 0.0, std::plus<>{}, abs_diff
                            );
                        };
                        return dispatch_policy_string(policy_str, exec_policy, exec_default, os);
                    }
                    else
                    {
                        auto it1 = std::ranges::cbegin(a);
                        const auto end1 = std::ranges::cend(a);
                        auto it2 = std::ranges::cbegin(b);

                        if constexpr (detail_distance::yields_three_channel_distance<ElemT>())
                        {
                            std::vector<double> total(3, 0.0);
                            for (; it1 != end1; ++it1, ++it2)
                            {
                                const std::any sub_any = compute(*it1, *it2, policy_str, os);
                                const auto& sub_vec = std::any_cast<const std::vector<double>&>(sub_any);
                                for (std::size_t c = 0; c < 3 && c < sub_vec.size(); ++c)
                                {
                                    total[c] += sub_vec[c];
                                }
                            }
                            return total;
                        }
                        else
                        {
                            double total = 0.0;
                            for (; it1 != end1; ++it1, ++it2)
                            {
                                const std::any sub_any = compute(*it1, *it2, policy_str, os);
                                total += std::any_cast<double>(sub_any);
                            }
                            return total;
                        }
                    }
                }
                else
                {
                    return detail_distance::compute_scalar_or_point_distance<ManhattanKernel>(
                        a,
                        b,
                        policy_str,
                        os,
                        "manhattan_distance",
                        [](const std::complex<double>& diff) { return std::abs(diff); },
                        [](const double l1_sum) { return l1_sum; }
                    );
                }
            }
        };
    }

    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename ImageLoaderFun = MetaImageIO::Loader,
        typename OStreamT = std::ostream
    >
    requires(std::invocable<ImageLoaderFun, const std::string_view, Workspace&> &&
             std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void manhattan_distance(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{})
    {
        detail_distance::execute_distance_command<detail_manhattan_distance::ManhattanKernel>(
            workspace,
            args,
            "manhattan_distance",
            "Manhattan Distance",
            "Manhattan distance",
            "Ranges must have the same size for Manhattan distance calculation.",
            os,
            std::forward<ImageLoaderFun>(image_loader_fun)
        );
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "manhattan_distance",
        "Calculate the Manhattan distance between two images, containers, or scalars.",
        CombinerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::manhattan_distance(workspace, args, os);
        }
    );
}
