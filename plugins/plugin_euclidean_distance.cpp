/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for euclidean_distance command */

#include "plugin_distance_common.h"

namespace handlers
{
    namespace detail_euclidean_distance
    {
        struct EuclideanKernel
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
                        if constexpr (std::is_unsigned_v<ElemT> || std::same_as<ElemT, bool>)
                        {
                            return compute(a.template cast<double>(), b.template cast<double>(), policy_str, os);
                        }
                        else
                        {
                            auto exec_default = [&]() -> std::any
                            {
                                return static_cast<double>(TinyDIP::euclidean_distance(a, b));
                            };
                            auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                                requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                            {
                                return static_cast<double>(
                                    TinyDIP::euclidean_distance(std::forward<ExecPolicy>(exec_policy), a, b)
                                );
                            };
                            return dispatch_policy_string(policy_str, exec_policy, exec_default, os);
                        }
                    }
                    else if constexpr (is_std_complex_v<ElemT>)
                    {
                        return detail_distance::reduce_complex_image_distance(
                            a,
                            b,
                            policy_str,
                            os,
                            [](const std::complex<double>& diff) { return std::norm(diff); },
                            [](const double sq_sum) { return std::sqrt(sq_sum); }
                        );
                    }
                    else if constexpr (std::same_as<ElemT, TinyDIP::RGB>)
                    {
                        return compute(TinyDIP::im2double(a), TinyDIP::im2double(b), policy_str, os);
                    }
                    else if constexpr (std::same_as<ElemT, TinyDIP::RGB_DOUBLE> ||
                                       std::same_as<ElemT, TinyDIP::HSV> ||
                                       (TinyDIP::is_MultiChannel<ElemT>::value &&
                                        std::same_as<TinyDIP::get_deep_scalar_t<ElemT>, double> &&
                                        !TinyDIP::is_complex_data_v<ElemT>))
                    {
                        return dispatch_callable_with_policy(
                            policy_str,
                            os,
                            "Unsupported image type for euclidean_distance.",
                            [](auto&&... call_args)
                                requires requires { TinyDIP::euclidean_distance(std::forward<decltype(call_args)>(call_args)...); }
                            {
                                return TinyDIP::euclidean_distance(std::forward<decltype(call_args)>(call_args)...);
                            },
                            a,
                            b
                        );
                    }
                    else if constexpr (TinyDIP::is_MultiChannel<ElemT>::value)
                    {
                        using ChanT = std::remove_cvref_t<decltype(std::declval<ElemT>().channels[0])>;
                        if constexpr (std::is_arithmetic_v<ChanT>)
                        {
                            return compute(
                                detail_distance::to_double_multichannel_image(a),
                                detail_distance::to_double_multichannel_image(b),
                                policy_str,
                                os
                            );
                        }
                        else if constexpr (is_std_complex_v<ChanT>)
                        {
                            return detail_distance::reduce_complex_mc3_image_distance(
                                a,
                                b,
                                policy_str,
                                os,
                                [](const std::complex<double>& diff) { return std::norm(diff); },
                                [](const TinyDIP::MultiChannel<double, 3>& sq_mc) { return TinyDIP::sqrt(sq_mc); }
                            );
                        }
                        else
                        {
                            throw std::invalid_argument("Unsupported MultiChannel image type for euclidean_distance.");
                        }
                    }
                    else
                    {
                        throw std::invalid_argument("Unsupported image type for euclidean_distance.");
                    }
                }
                else if constexpr (is_std_array_v<DecayedT>)
                {
                    return dispatch_callable_with_policy(
                        policy_str,
                        os,
                        "Unsupported array type for euclidean_distance.",
                        [](auto&&... call_args)
                            requires requires { TinyDIP::euclidean_distance(std::forward<decltype(call_args)>(call_args)...); }
                        {
                            return TinyDIP::euclidean_distance(std::forward<decltype(call_args)>(call_args)...);
                        },
                        a,
                        b
                    );
                }
                else if constexpr (std::ranges::input_range<DecayedT>)
                {
                    using ElemT = std::remove_cvref_t<std::ranges::range_value_t<DecayedT>>;

                    if constexpr (std::is_arithmetic_v<ElemT>)
                    {
                        if constexpr (std::is_unsigned_v<ElemT> || std::same_as<ElemT, bool>)
                        {
                            std::vector<double> va;
                            std::vector<double> vb;
                            va.reserve(static_cast<std::size_t>(std::ranges::distance(a)));
                            vb.reserve(static_cast<std::size_t>(std::ranges::distance(b)));
                            for (const auto& x : a) va.push_back(static_cast<double>(x));
                            for (const auto& y : b) vb.push_back(static_cast<double>(y));
                            return compute(va, vb, policy_str, os);
                        }
                        else
                        {
                            auto exec_default = [&]() -> std::any
                            {
                                return std::sqrt(static_cast<double>(TinyDIP::squared_euclidean_distance{}(a, b)));
                            };
                            auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                                requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                            {
                                return std::sqrt(static_cast<double>(
                                    TinyDIP::squared_euclidean_distance{}(std::forward<ExecPolicy>(exec_policy), a, b)
                                ));
                            };
                            return dispatch_policy_string(policy_str, exec_policy, exec_default, os);
                        }
                    }
                    else
                    {
                        if (std::ranges::distance(a) != std::ranges::distance(b))
                        {
                            throw std::runtime_error("Ranges must have the same size for Euclidean distance calculation.");
                        }

                        auto it1 = std::ranges::cbegin(a);
                        const auto end1 = std::ranges::cend(a);
                        auto it2 = std::ranges::cbegin(b);

                        if constexpr (detail_distance::yields_three_channel_distance<ElemT>())
                        {
                            TinyDIP::MultiChannel<double, 3> total_sq{};
                            for (; it1 != end1; ++it1, ++it2)
                            {
                                const std::any sub_any = compute(*it1, *it2, policy_str, os);
                                const auto& sub_mc = std::any_cast<const TinyDIP::MultiChannel<double, 3>&>(sub_any);
                                for (std::size_t c = 0; c < 3; ++c)
                                {
                                    total_sq.channels[c] += sub_mc.channels[c] * sub_mc.channels[c];
                                }
                            }
                            return TinyDIP::sqrt(total_sq);
                        }
                        else
                        {
                            double total_sq = 0.0;
                            for (; it1 != end1; ++it1, ++it2)
                            {
                                const std::any sub_any = compute(*it1, *it2, policy_str, os);
                                const double sub_d = std::any_cast<double>(sub_any);
                                total_sq += sub_d * sub_d;
                            }
                            return std::sqrt(total_sq);
                        }
                    }
                }
                else
                {
                    return detail_distance::compute_scalar_or_point_distance<EuclideanKernel>(
                        a,
                        b,
                        policy_str,
                        os,
                        "euclidean_distance",
                        [](const std::complex<double>& diff) { return std::norm(diff); },
                        [](const double sq_sum) { return std::sqrt(sq_sum); }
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
    constexpr void euclidean_distance(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{})
    {
        detail_distance::execute_distance_command<detail_euclidean_distance::EuclideanKernel>(
            workspace,
            args,
            "euclidean_distance",
            "Euclidean Distance",
            "Euclidean distance",
            "Ranges must have the same size for Euclidean distance calculation.",
            os,
            std::forward<ImageLoaderFun>(image_loader_fun)
        );
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "euclidean_distance",
        "Calculate the Euclidean distance between two images, containers, or scalars.",
        CombinerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::euclidean_distance(workspace, args, os);
        }
    );
}
