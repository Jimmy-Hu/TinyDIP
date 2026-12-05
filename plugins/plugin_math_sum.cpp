/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for Mathematical Operations (Sum) */

#include "plugin_api.h"

namespace handlers
{
    namespace detail_sum
    {
        using sum_checking_types = tuple_cat_t<
            master_data_types,
            master_histogram_types
        >;
    }

    //  sum template function implementation
    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename OStreamT = std::ostream
    >
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void sum(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout)
    {
        auto transform_handler = make_meta_scalar_handler<1, detail_sum::sum_checking_types>(
            "sum",
            "sum",
            "Sum",
            []<typename StreamT = std::ostream>(const auto& filtered_args, const std::string_view policy_str, StreamT& os)
            requires(std::derived_from<std::remove_cvref_t<StreamT>, std::ostream>)
            {
                print_policy_banner(
                    os,
                    std::string("Calculating sum of ") + std::string(filtered_args[0]),
                    policy_str
                );

                return [policy_str, &os]<typename DataT>(DataT&& img) -> std::any
                {
                    auto process_sum_impl = [&]<typename T>(T&& actual_data) -> std::any
                    {
                        using DecayedT = std::remove_cvref_t<T>;

                        auto exec_default = [&]() -> std::any
                        {
                            if constexpr (TinyDIP::is_Image<DecayedT>::value || TinyDIP::is_Histogram_v<DecayedT>)
                            {
                                if constexpr (requires { TinyDIP::sum(std::forward<T>(actual_data)); })
                                {
                                    return TinyDIP::sum(std::forward<T>(actual_data));
                                }
                                else
                                {
                                    constexpr std::string_view kind =
                                        TinyDIP::is_Image<DecayedT>::value ? "image" : "histogram";
                                    throw std::invalid_argument(
                                        std::string("Input ") + std::string(kind) + " type does not support sum."
                                    );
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
                            if constexpr (TinyDIP::is_Image<DecayedT>::value || TinyDIP::is_Histogram_v<DecayedT>)
                            {
                                if constexpr (requires { TinyDIP::sum(std::forward<ExecPolicy>(exec_policy), std::forward<T>(actual_data)); })
                                {
                                    return TinyDIP::sum(std::forward<ExecPolicy>(exec_policy), std::forward<T>(actual_data));
                                }
                                else
                                {
                                    if (!std::ranges::empty(policy_str))
                                    {
                                        constexpr std::string_view kind =
                                            TinyDIP::is_Image<DecayedT>::value ? "image" : "histogram";
                                        os << "Warning: Execution policy requested but not supported for this " << kind << " type/operation. Falling back to default.\n";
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
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "sum",
        "Calculate the sum of all elements in an image, histogram, or container.",
        TransformerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::sum(workspace, args, os);
        }
    );
}
