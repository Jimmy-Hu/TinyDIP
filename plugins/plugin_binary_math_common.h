/* Developed by Jimmy Hu */
/* Shared Implementation Header for Binary Elementwise Math CLI Plugins (add, subtract) */

#ifndef TINYDIP_PLUGIN_BINARY_MATH_COMMON_H
#define TINYDIP_PLUGIN_BINARY_MATH_COMMON_H

#include "plugin_api.h"

namespace handlers
{
    namespace detail_binary_math
    {
        template <
            typename MathOp,
            string_token_range RangeT = std::span<const std::string_view>,
            typename ImageLoaderFun = MetaImageIO::Loader,
            typename ImageSaverFun = MetaImageIO::Saver,
            typename OStreamT = std::ostream
        >
        requires(std::invocable<ImageLoaderFun, const std::string_view, Workspace&> &&
                 std::invocable<ImageSaverFun, const std::string_view, Workspace&, TinyDIP::Image<TinyDIP::RGB>&&> &&
                 std::invocable<ImageSaverFun, const std::string_view, Workspace&, TinyDIP::Image<double>&&> &&
                 std::invocable<ImageSaverFun, const std::string_view, Workspace&, TinyDIP::Image<TinyDIP::HSV>&&> &&
                 std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream> &&
                 requires(const TinyDIP::Image<double>& img) { MathOp::apply_default(img, img); })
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
                                save_or_report_data_any<master_data_types>(result, output_arg, workspace, os, image_saver_fun);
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
    }
}

#endif // TINYDIP_PLUGIN_BINARY_MATH_COMMON_H
