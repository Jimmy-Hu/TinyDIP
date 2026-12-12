/* Developed by Jimmy Hu */
/* Shared Implementation Header for Binary Elementwise Math CLI Plugins (add, subtract, pixelwise_multiplies, modulus, difference) */

#ifndef TINYDIP_PLUGIN_BINARY_MATH_COMMON_H
#define TINYDIP_PLUGIN_BINARY_MATH_COMMON_H

#include "plugin_api.h"

namespace handlers
{
    namespace detail_binary_math
    {
        template <typename T>
        constexpr bool has_integral_zero_divisor(const T& val)
        {
            using DecayedT = std::remove_cvref_t<T>;
            if constexpr (std::integral<DecayedT> && !std::same_as<DecayedT, bool>)
            {
                return val == DecayedT{ 0 };
            }
            else if constexpr (std::same_as<DecayedT, TinyDIP::RGB> || std::same_as<DecayedT, TinyDIP::YCbCr>)
            {
                return val.channels[0] == 0 || val.channels[1] == 0 || val.channels[2] == 0;
            }
            else if constexpr (TinyDIP::is_MultiChannel<DecayedT>::value)
            {
                using ChanT = std::remove_cvref_t<decltype(val.channels[0])>;
                if constexpr (std::integral<ChanT> && !std::same_as<ChanT, bool>)
                {
                    return std::ranges::any_of(
                        val.channels,
                        [](const ChanT c) { return c == ChanT{ 0 }; }
                    );
                }
                else
                {
                    return false;
                }
            }
            else if constexpr (TinyDIP::is_Image<DecayedT>::value)
            {
                using ElemT = TinyDIP::extract_image_element_t<DecayedT>;
                if constexpr (
                    (std::integral<ElemT> && !std::same_as<ElemT, bool>) ||
                    std::same_as<ElemT, TinyDIP::RGB> ||
                    std::same_as<ElemT, TinyDIP::YCbCr> ||
                    (TinyDIP::is_MultiChannel<ElemT>::value &&
                     std::integral<TinyDIP::get_deep_scalar_t<ElemT>> &&
                     !TinyDIP::is_bool_data_v<ElemT>)
                )
                {
                    return std::ranges::any_of(
                        val.getImageData(),
                        [](const ElemT& px) { return has_integral_zero_divisor(px); }
                    );
                }
                else
                {
                    return false;
                }
            }
            else if constexpr (std::ranges::input_range<DecayedT>)
            {
                using ElemT = std::remove_cvref_t<std::ranges::range_value_t<DecayedT>>;
                if constexpr (
                    std::integral<TinyDIP::get_deep_scalar_t<ElemT>> ||
                    std::same_as<TinyDIP::get_deep_scalar_t<ElemT>, TinyDIP::RGB> ||
                    std::same_as<TinyDIP::get_deep_scalar_t<ElemT>, TinyDIP::YCbCr>
                )
                {
                    return std::ranges::any_of(
                        val,
                        [](const auto& elem) { return has_integral_zero_divisor(elem); }
                    );
                }
                else
                {
                    return false;
                }
            }
            else
            {
                return false;
            }
        }
        template <typename MathOp, typename T>
        consteval bool check_binary_math_op_for_type()
        {
            if constexpr (TinyDIP::is_bool_data_v<T>)
            {
                return false;
            }
            else
            {
                return requires(const T& x)
                {
                    { MathOp::apply_default(x, x) } -> std::copy_constructible;
                };
            }
        }

        template <typename MathOp, typename TupleT>
        inline constexpr bool is_binary_math_op_for_tuple_v = false;

        template <typename MathOp, typename... Ts>
        inline constexpr bool is_binary_math_op_for_tuple_v<MathOp, std::tuple<Ts...>> =
            (sizeof...(Ts) > 0) &&
            (check_binary_math_op_for_type<MathOp, Ts>() || ...);

        template <
            typename MathOp,
            typename CheckingTypes = master_data_types,
            typename OutputCheckingTypes = CheckingTypes,
            string_token_range RangeT = std::span<const std::string_view>,
            typename ImageLoaderFun = MetaImageIO::Loader,
            typename ImageSaverFun = MetaImageIO::Saver,
            typename OStreamT = std::ostream
        >
        requires(TinyDIP::is_tuple<CheckingTypes>::value &&
                 TinyDIP::is_tuple<OutputCheckingTypes>::value &&
                 is_binary_math_op_for_tuple_v<MathOp, CheckingTypes> &&
                 is_loader_for_std_tuple<CheckingTypes, ImageLoaderFun>::value &&
                 is_saver_for_std_tuple<OutputCheckingTypes, ImageSaverFun>::value &&
                 std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
        constexpr void execute_binary_math_command(
            Workspace& workspace,
            const RangeT& args,
            const std::string_view cmd_name,
            const std::string_view op_noun,
            const std::string_view banner_verb,
            const std::string_view banner_prep,
            OStreamT& os = std::cout,
            ImageLoaderFun&& image_loader_fun = ImageLoaderFun{},
            ImageSaverFun&& image_saver_fun = ImageSaverFun{})
        {
            const std::string_view policy_str = extract_policy_string(args);
            const auto filtered_args = args_filter(args);

            if (std::ranges::size(filtered_args) < 3)
            {
                print_command_usage(os, cmd_name);
                return;
            }

            const std::string_view input1_arg = filtered_args[0];
            const std::string_view input2_arg = filtered_args[1];
            const std::string_view output_arg = filtered_args[2];

            print_policy_banner(
                os,
                std::string(banner_verb) + " " + std::string(input2_arg) + " " + std::string(banner_prep) + " " + std::string(input1_arg),
                policy_str
            );

            auto process_input1 = [&]<typename Data1T>(Data1T&& data1)
            {
                auto process_input2 = [&]<typename Data2T>(Data2T&& data2)
                {
                    using Decayed1T = std::remove_cvref_t<Data1T>;
                    using Decayed2T = std::remove_cvref_t<Data2T>;

                    try
                    {
                        if constexpr (TinyDIP::is_bool_data_v<Decayed1T> || TinyDIP::is_bool_data_v<Decayed2T>)
                        {
                            throw std::invalid_argument(
                                std::string("Mathematical ") + std::string(op_noun) +
                                " is explicitly disabled for boolean data types."
                            );
                        }
                        else
                        {
                            auto exec_default = [&]() -> std::any
                            {
                                if constexpr (requires { MathOp::apply_default(std::forward<Data1T>(data1), std::forward<Data2T>(data2)); })
                                {
                                    return MathOp::apply_default(std::forward<Data1T>(data1), std::forward<Data2T>(data2));
                                }
                                else
                                {
                                    throw std::invalid_argument(
                                        std::string("Input types [") + std::string(get_type_name<Decayed1T>()) +
                                        "] and [" + std::string(get_type_name<Decayed2T>()) +
                                        "] do not support " + std::string(op_noun) + "."
                                    );
                                }
                            };

                            auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                                requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                            {
                                if constexpr (requires { MathOp::apply_policy(std::forward<ExecPolicy>(exec_policy), std::forward<Data1T>(data1), std::forward<Data2T>(data2)); })
                                {
                                    return MathOp::apply_policy(
                                        std::forward<ExecPolicy>(exec_policy),
                                        std::forward<Data1T>(data1),
                                        std::forward<Data2T>(data2)
                                    );
                                }
                                else
                                {
                                    if (!std::ranges::empty(policy_str))
                                    {
                                        os << "Warning: Execution policy requested but not supported natively for these data types. Falling back to default.\n";
                                    }
                                    return exec_default();
                                }
                            };

                            std::any result = dispatch_policy_string(policy_str, exec_policy, exec_default, os);
                            if (result.has_value())
                            {
                                save_or_report_data_any<OutputCheckingTypes>(result, output_arg, workspace, os, image_saver_fun);
                            }
                        }
                    }
                    catch (const std::exception& e)
                    {
                        os << "Error calculating " << cmd_name << ": " << e.what() << '\n';
                    }
                };

                using Decayed1T = std::remove_cvref_t<Data1T>;
                bool success2 = false;

                if constexpr (!is_loader_for_std_tuple<master_data_types, ImageLoaderFun>::value)
                {
                    success2 = dispatch_data_operation<CheckingTypes>(input2_arg, workspace, image_loader_fun, process_input2);
                }
                else if constexpr (TinyDIP::is_Image<Decayed1T>::value)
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

            if (!dispatch_data_operation<CheckingTypes>(input1_arg, workspace, image_loader_fun, process_input1))
            {
                os << "Error: Memory variable not found or unsupported type for input1: " << input1_arg << "\n";
            }
        }
    }
}

#endif // TINYDIP_PLUGIN_BINARY_MATH_COMMON_H
