/* Developed by Jimmy Hu */
/* Isolated Header for replace Operation */

#ifndef TINYDIP_PLUGIN_REPLACE_H
#define TINYDIP_PLUGIN_REPLACE_H

#include "plugin_api.h"

namespace handlers
{
    //  replace template function implementation (Optimized for Chain of Responsibility)
    template <
        typename CheckingDataTypes = master_data_types,
        typename CheckingScalarTypes = core_numeric_types,
        string_token_range RangeT = std::span<const std::string_view>,
        typename ImageLoaderFun = MetaImageIO::Loader,
        typename ImageSaverFun = MetaImageIO::Saver,
        typename OStreamT = std::ostream
    >
    requires(
        TinyDIP::is_tuple<CheckingDataTypes>::value and
        TinyDIP::is_tuple<CheckingScalarTypes>::value and
        std::invocable<ImageLoaderFun, const std::string_view, Workspace&> and
        std::invocable<ImageSaverFun, const std::string_view, Workspace&, TinyDIP::Image<TinyDIP::RGB>&&> and
        std::invocable<ImageSaverFun, const std::string_view, Workspace&, TinyDIP::Image<double>&&> and
        std::invocable<ImageSaverFun, const std::string_view, Workspace&, TinyDIP::Image<TinyDIP::HSV>&&> and
        std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>
    )
    constexpr void replace(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{},
        ImageSaverFun&& image_saver_fun = ImageSaverFun{}
    )
    {
        const std::string_view policy_str = extract_policy_string(args);
        const auto filtered_args = args_filter(args);

        if (std::ranges::size(filtered_args) < 4)
        {
            print_command_usage(os, "replace");
            return;
        }

        const std::string_view input_arg = filtered_args[0];
        const std::string_view target_arg = filtered_args[1];
        const std::string_view new_val_arg = filtered_args[2];
        const std::string_view output_arg = filtered_args[3];

        auto process_input = [&]<typename DataT>(DataT&& data)
        {
            using DecayedT = std::remove_cvref_t<DataT>;
            using ActualElementT = TinyDIP::get_element_type_t<DecayedT>;

            if constexpr (not std::equality_comparable<ActualElementT>)
            {
                throw std::invalid_argument(
                    std::string("Element type [") +
                    std::string(get_type_name<ActualElementT>()) +
                    "] is not equality comparable."
                );
            }
            else
            {
                const ActualElementT target_val =
                    resolve_workspace_or_parsed_arg<ActualElementT, CheckingScalarTypes>(target_arg, workspace);
                const ActualElementT new_val =
                    resolve_workspace_or_parsed_arg<ActualElementT, CheckingScalarTypes>(new_val_arg, workspace);

                print_policy_banner(
                    os,
                    std::format("Replacing occurrences of {} with {} in {}", target_arg, new_val_arg, input_arg),
                    policy_str
                );

                auto exec_default = [&]() -> std::any
                {
                    if constexpr (
                        TinyDIP::is_Image<DecayedT>::value and
                        requires { TinyDIP::replace(std::forward<DataT>(data), target_val, new_val); }
                    )
                    {
                        return TinyDIP::replace(std::forward<DataT>(data), target_val, new_val);
                    }
                    else if constexpr (
                        std::ranges::input_range<DecayedT> and
                        requires(DecayedT& r) { std::ranges::replace(r, target_val, new_val); }
                    )
                    {
                        DecayedT result = data;
                        std::ranges::replace(result, target_val, new_val);
                        return result;
                    }
                    else
                    {
                        throw std::invalid_argument("Input type does not support sequential replacement.");
                    }
                };

                auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                    requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                {
                    if constexpr (
                        TinyDIP::is_Image<DecayedT>::value and
                        requires { TinyDIP::replace(std::forward<ExecPolicy>(exec_policy), std::forward<DataT>(data), target_val, new_val); }
                    )
                    {
                        return TinyDIP::replace(
                            std::forward<ExecPolicy>(exec_policy),
                            std::forward<DataT>(data),
                            target_val,
                            new_val
                        );
                    }
                    else if constexpr (std::ranges::forward_range<DecayedT>)
                    {
                        if constexpr (
                            std::is_lvalue_reference_v<std::ranges::range_reference_t<DecayedT>> &&
                            std::indirectly_writable<std::ranges::iterator_t<DecayedT>, const ActualElementT&> &&
                            std::indirect_binary_predicate<std::ranges::equal_to, std::ranges::iterator_t<DecayedT>, const ActualElementT*>
                        )
                        {
                            DecayedT result = data;
                            std::replace(
                                std::forward<ExecPolicy>(exec_policy),
                                std::ranges::begin(result),
                                std::ranges::end(result),
                                target_val,
                                new_val
                            );
                            return result;
                        }
                        else
                        {
                            if (not std::ranges::empty(policy_str))
                            {
                                std::print(os, "Warning: Execution policy requested but not supported for this data type/operation. Falling back to default.\n");
                            }
                            return exec_default();
                        }
                    }
                    else
                    {
                        if (not std::ranges::empty(policy_str))
                        {
                            std::print(os, "Warning: Execution policy requested but not supported for this data type/operation. Falling back to default.\n");
                        }
                        return exec_default();
                    }
                };

                std::any result = dispatch_policy_string(policy_str, exec_policy, exec_default, os);
                if (result.has_value())
                {
                    image_saver_fun(output_arg, workspace, std::move(std::any_cast<DecayedT&>(result)));
                    std::print(os, "Saved to {}\n", output_arg);
                }
            }
        };

        if (not dispatch_data_operation<CheckingDataTypes>(input_arg, workspace, image_loader_fun, process_input))
        {
            throw std::invalid_argument(
                std::string("Input '") + std::string(input_arg) +
                "' is not handled by this type slice."
            );
        }
    }
}

template <typename CheckingDataTypes, typename CheckingScalarTypes>
requires (TinyDIP::is_tuple<CheckingDataTypes>::value && TinyDIP::is_tuple<CheckingScalarTypes>::value)
inline void register_replace_slice(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "replace",
        "Replace occurrences of a target value with a new value in an image or container.",
        IOSchema{0, 3},
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::replace<CheckingDataTypes, CheckingScalarTypes>(workspace, args, os);
        }
    );
}

#endif // TINYDIP_PLUGIN_REPLACE_H
