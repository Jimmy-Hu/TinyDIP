/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for divides command */

#include "plugin_api.h"

namespace handlers
{
    namespace detail_divides
    {
        //  has_integral_zero_divisor helper function implementation
        //  Detects zero divisors in integral pixels/containers before hardware integer division
        template <typename T>
        constexpr bool has_integral_zero_divisor(const T& val)
        {
            using DecayedT = std::remove_cvref_t<T>;
            if constexpr (std::integral<DecayedT> && !std::same_as<DecayedT, bool>)
            {
                return val == DecayedT{ 0 };
            }
            else if constexpr (std::same_as<DecayedT, TinyDIP::RGB>)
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
                    std::same_as<TinyDIP::get_deep_scalar_t<ElemT>, TinyDIP::RGB>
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
    }

    using divides_checking_types = tuple_unique_t<tuple_cat_t<
        master_data_types,
        master_image_container_types
    >>;

    //  divides template function implementation
    template <
        typename CheckingTypes = divides_checking_types,
        string_token_range RangeT = std::span<const std::string_view>,
        typename ImageLoaderFun = MetaImageIO::Loader,
        typename ImageSaverFun = MetaImageIO::Saver,
        typename OStreamT = std::ostream
    >
    requires(TinyDIP::is_tuple<CheckingTypes>::value &&
             std::invocable<ImageLoaderFun, const std::string_view, Workspace&> &&
             std::invocable<ImageSaverFun, const std::string_view, Workspace&, TinyDIP::Image<TinyDIP::RGB>&&> &&
             std::invocable<ImageSaverFun, const std::string_view, Workspace&, TinyDIP::Image<double>&&> &&
             std::invocable<ImageSaverFun, const std::string_view, Workspace&, TinyDIP::Image<TinyDIP::HSV>&&> &&
             std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void divides(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{},
        ImageSaverFun&& image_saver_fun = ImageSaverFun{})
    {
        const std::string_view policy_str = extract_policy_string(args);
        const auto filtered_args = args_filter(args);

        if (std::ranges::size(filtered_args) < 3)
        {
            print_command_usage(os, "divides");
            return;
        }

        const std::string_view input1_arg = filtered_args[0];
        const std::string_view input2_arg = filtered_args[1];
        const std::string_view output_arg = filtered_args[2];

        print_policy_banner(
            os,
            std::string("Dividing ") + std::string(input1_arg) + " by " + std::string(input2_arg),
            policy_str
        );

        auto process_input1 = [&]<typename Data1T>(Data1T&& data1)
        {
            using Decayed1T = std::remove_cvref_t<Data1T>;

            if constexpr (TinyDIP::is_bool_data_v<Decayed1T>)
            {
                os << "Error calculating divides: Mathematical division is explicitly disabled for boolean data types.\n";
                return;
            }
            else
            {
                using LeafPixelT = TinyDIP::get_element_type_t<TinyDIP::get_element_type_t<Decayed1T>>;

                auto run_division_with_rhs = [&](const auto& rhs)
                {
                    using RhsT = std::remove_cvref_t<decltype(rhs)>;
                    if (detail_divides::has_integral_zero_divisor(rhs))
                    {
                        throw std::domain_error("Division by zero detected in integral divisor.");
                    }

                    auto exec_default = [&]() -> std::any
                    {
                        if constexpr (requires { TinyDIP::divides(data1, rhs); })
                        {
                            return TinyDIP::divides(data1, rhs);
                        }
                        else if constexpr (
                            std::same_as<RhsT, Decayed1T> &&
                            std::ranges::input_range<Decayed1T> &&
                            std::ranges::sized_range<Decayed1T> &&
                            (!TinyDIP::is_Image<Decayed1T>::value) &&
                            std::invocable<std::divides<>, const TinyDIP::get_element_type_t<Decayed1T>&, const TinyDIP::get_element_type_t<Decayed1T>&> &&
                            requires { TinyDIP::recursive_transform<1>(std::divides<TinyDIP::get_element_type_t<Decayed1T>>{}, data1, rhs); }
                        )
                        {
                            using SeqElemT = TinyDIP::get_element_type_t<Decayed1T>;
                            if (std::ranges::size(data1) != std::ranges::size(rhs))
                            {
                                throw std::runtime_error("Size mismatched!");
                            }
                            return TinyDIP::recursive_transform<1>(std::divides<SeqElemT>{}, data1, rhs);
                        }
                        else if constexpr (
                            !std::same_as<RhsT, Decayed1T> &&
                            std::ranges::input_range<Decayed1T> &&
                            !TinyDIP::is_Image<Decayed1T>::value &&
                            std::regular_invocable<std::divides<>, LeafPixelT, RhsT>
                        )
                        {
                            return TinyDIP::recursive_transform<1>(
                                [&rhs](const LeafPixelT& elem) -> LeafPixelT
                                {
                                    return static_cast<LeafPixelT>(elem / rhs);
                                },
                                data1
                            );
                        }
                        else
                        {
                            throw std::invalid_argument(
                                std::string("Input types [") +
                                std::string(get_type_name<Decayed1T>()) +
                                "] do not support division."
                            );
                        }
                    };

                    auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                        requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                    {
                        if constexpr (requires { TinyDIP::divides(std::forward<ExecPolicy>(exec_policy), data1, rhs); })
                        {
                            return TinyDIP::divides(std::forward<ExecPolicy>(exec_policy), data1, rhs);
                        }
                        else if constexpr (
                            std::same_as<RhsT, Decayed1T> &&
                            std::ranges::input_range<Decayed1T> &&
                            std::ranges::sized_range<Decayed1T> &&
                            (!TinyDIP::is_Image<Decayed1T>::value) &&
                            std::invocable<std::divides<>, const TinyDIP::get_element_type_t<Decayed1T>&, const TinyDIP::get_element_type_t<Decayed1T>&>
                        )
                        {
                            using SeqElemT = TinyDIP::get_element_type_t<Decayed1T>;
                            if constexpr (requires { TinyDIP::recursive_transform<1>(std::forward<ExecPolicy>(exec_policy), std::divides<SeqElemT>{}, data1, rhs); })
                            {
                                if (std::ranges::size(data1) != std::ranges::size(rhs))
                                {
                                    throw std::runtime_error("Size mismatched!");
                                }
                                return TinyDIP::recursive_transform<1>(
                                    std::forward<ExecPolicy>(exec_policy),
                                    std::divides<SeqElemT>{},
                                    data1,
                                    rhs
                                );
                            }
                            else
                            {
                                return exec_default();
                            }
                        }
                        else if constexpr (
                            !std::same_as<RhsT, Decayed1T> &&
                            std::ranges::input_range<Decayed1T> &&
                            !TinyDIP::is_Image<Decayed1T>::value &&
                            std::regular_invocable<std::divides<>, LeafPixelT, RhsT>
                        )
                        {
                            return TinyDIP::recursive_transform<1>(
                                std::forward<ExecPolicy>(exec_policy),
                                [&rhs](const LeafPixelT& elem) -> LeafPixelT
                                {
                                    return static_cast<LeafPixelT>(elem / rhs);
                                },
                                data1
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
                        save_or_report_data_any<std::tuple<Decayed1T>>(result, output_arg, workspace, os, image_saver_fun);
                    }
                };

                auto run_numeric_double_division = [&](const double scalar_val)
                {
                    if constexpr (std::same_as<LeafPixelT, TinyDIP::RGB>)
                    {
                        const auto ch = static_cast<std::uint8_t>(scalar_val);
                        run_division_with_rhs(TinyDIP::RGB{ { ch, ch, ch } });
                    }
                    else if constexpr (std::same_as<LeafPixelT, TinyDIP::RGB_DOUBLE>)
                    {
                        run_division_with_rhs(TinyDIP::RGB_DOUBLE{ { scalar_val, scalar_val, scalar_val } });
                    }
                    else if constexpr (std::same_as<LeafPixelT, TinyDIP::HSV>)
                    {
                        run_division_with_rhs(TinyDIP::HSV{ { scalar_val, scalar_val, scalar_val } });
                    }
                    else if constexpr (TinyDIP::is_MultiChannel<LeafPixelT>::value)
                    {
                        using ChanT = std::remove_cvref_t<decltype(std::declval<LeafPixelT>().channels[0])>;
                        using RealChanT = TinyDIP::get_scalar_type_t<ChanT>;
                        LeafPixelT mc{};
                        mc.channels.fill(ChanT{ static_cast<RealChanT>(scalar_val) });
                        run_division_with_rhs(mc);
                    }
                    else if constexpr (TinyDIP::is_complex<LeafPixelT>::value)
                    {
                        using RealT = typename LeafPixelT::value_type;
                        run_division_with_rhs(LeafPixelT{ static_cast<RealT>(scalar_val), RealT{ 0 } });
                    }
                    else if constexpr (std::floating_point<LeafPixelT> || std::integral<LeafPixelT>)
                    {
                        run_division_with_rhs(static_cast<LeafPixelT>(scalar_val));
                    }
                    else
                    {
                        throw std::invalid_argument("Input type does not support numeric scalar division.");
                    }
                };

                try
                {
                    if (input2_arg.starts_with('$'))
                    {
                        const std::string_view var2_name = input2_arg.substr(1);
                        if (const auto* same_ptr = workspace.template retrieve<Decayed1T>(var2_name))
                        {
                            run_division_with_rhs(*same_ptr);
                            return;
                        }

                        if constexpr (!std::is_same_v<LeafPixelT, Decayed1T>)
                        {
                            if (const auto* leaf_ptr = workspace.template retrieve<LeafPixelT>(var2_name))
                            {
                                run_division_with_rhs(*leaf_ptr);
                                return;
                            }
                        }

                        double converted_scalar = 0.0;
                        const bool matched_numeric = match_any_type<core_numeric_types>(
                            [&]<typename NumT>() -> bool
                            {
                                if constexpr (!std::same_as<NumT, bool>)
                                {
                                    if (const auto* num_ptr = workspace.template retrieve<NumT>(var2_name))
                                    {
                                        converted_scalar = static_cast<double>(*num_ptr);
                                        return true;
                                    }
                                }
                                return false;
                            }
                        );

                        if (matched_numeric)
                        {
                            run_numeric_double_division(converted_scalar);
                            return;
                        }

                        os << "Error: Memory variable not found or structurally incompatible type for input2: "
                           << input2_arg << "\n";
                    }
                    else
                    {
                        double parsed_scalar = 0.0;
                        if (try_parse_non_file_scalar(input2_arg, parsed_scalar))
                        {
                            run_numeric_double_division(parsed_scalar);
                            return;
                        }

                        const std::string_view clean_arg2 = sanitize_string_view(input2_arg);
                        if constexpr (TinyDIP::check_tuple_element_type<Decayed1T, saveable_image_types>::value)
                        {
                            Decayed1T loaded_img2 = image_loader_fun.template operator()<Decayed1T>(clean_arg2, workspace);
                            run_division_with_rhs(loaded_img2);
                            return;
                        }

                        os << "Error: Invalid scalar literal or incompatible file input for input2: "
                           << input2_arg << "\n";
                    }
                }
                catch (const std::exception& e)
                {
                    os << "Error calculating divides: " << e.what() << '\n';
                }
            }
        };

        if (!dispatch_data_operation<CheckingTypes>(input1_arg, workspace, image_loader_fun, process_input1))
        {
            os << "Error: Memory variable not found or unsupported type for input1: " << input1_arg << "\n";
        }
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "divides",
        "Divide two images or containers pixel-wise, or divide by a scalar.",
        CombinerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::divides(workspace, args, os);
        }
    );
}
