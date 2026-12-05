/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for multiply command */

#include "plugin_api.h"

namespace handlers
{
    namespace detail_multiply
    {
        struct MultiplyOp
        {
            double scalar_val;

            template <typename ElemT>
            constexpr auto apply_leaf(ElemT&& element) const
                requires (
                    !TinyDIP::is_bool_data_v<std::remove_cvref_t<ElemT>> &&
                    (std::is_integral_v<std::remove_cvref_t<ElemT>> ||
                     std::is_floating_point_v<std::remove_cvref_t<ElemT>> ||
                     TinyDIP::is_complex<std::remove_cvref_t<ElemT>>::value ||
                     TinyDIP::is_MultiChannel<std::remove_cvref_t<ElemT>>::value ||
                     requires { std::forward<ElemT>(element) * scalar_val; })
                )
            {
                using ValT = std::remove_cvref_t<ElemT>;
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
                else if constexpr (TinyDIP::is_complex<ValT>::value)
                {
                    using S = typename ValT::value_type;
                    return static_cast<ValT>(element * static_cast<S>(scalar_val));
                }
                else if constexpr (TinyDIP::is_MultiChannel<ValT>::value)
                {
                    return TinyDIP::apply_multichannel(
                        element,
                        [this](const auto& ch) { return apply_leaf(ch); }
                    );
                }
                else
                {
                    return std::forward<ElemT>(element) * scalar_val;
                }
            }

            template <typename DataT>
            requires (TinyDIP::is_Image<std::remove_cvref_t<DataT>>::value &&
                      !TinyDIP::is_bool_data_v<std::remove_cvref_t<DataT>> &&
                      ((!TinyDIP::is_complex_data_v<std::remove_cvref_t<DataT>> &&
                        (requires { TinyDIP::multiplies(std::declval<DataT>(), scalar_val); } ||
                         requires { std::declval<DataT>() * scalar_val; })) ||
                       requires(const MultiplyOp& self, const TinyDIP::extract_image_element_t<std::remove_cvref_t<DataT>>& e)
                       {
                           self.apply_leaf(e);
                       }))
            constexpr auto apply(DataT&& data) const
            {
                using DecayedT = std::remove_cvref_t<DataT>;
                if constexpr (!TinyDIP::is_complex_data_v<DecayedT> &&
                              requires { TinyDIP::multiplies(std::forward<DataT>(data), scalar_val); })
                {
                    return TinyDIP::multiplies(std::forward<DataT>(data), scalar_val);
                }
                else if constexpr (!TinyDIP::is_complex_data_v<DecayedT> &&
                                   requires { std::forward<DataT>(data) * scalar_val; })
                {
                    return std::forward<DataT>(data) * scalar_val;
                }
                else
                {
                    return TinyDIP::pixelwise_transform(
                        [this](auto&& elem) -> decltype(apply_leaf(std::forward<decltype(elem)>(elem)))
                        {
                            return apply_leaf(std::forward<decltype(elem)>(elem));
                        },
                        std::forward<DataT>(data)
                    );
                }
            }

            template <typename ExecPolicy, typename DataT>
            requires (std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>> &&
                      TinyDIP::is_Image<std::remove_cvref_t<DataT>>::value &&
                      !TinyDIP::is_bool_data_v<std::remove_cvref_t<DataT>> &&
                      ((!TinyDIP::is_complex_data_v<std::remove_cvref_t<DataT>> &&
                        requires { TinyDIP::multiplies(std::declval<ExecPolicy>(), std::declval<DataT>(), scalar_val); }) ||
                       requires(const MultiplyOp& self, const TinyDIP::extract_image_element_t<std::remove_cvref_t<DataT>>& e)
                       {
                           self.apply_leaf(e);
                       }))
            constexpr auto apply(ExecPolicy&& exec_policy, DataT&& data) const
            {
                using DecayedT = std::remove_cvref_t<DataT>;
                if constexpr (!TinyDIP::is_complex_data_v<DecayedT> &&
                              requires { TinyDIP::multiplies(std::forward<ExecPolicy>(exec_policy), std::forward<DataT>(data), scalar_val); })
                {
                    return TinyDIP::multiplies(std::forward<ExecPolicy>(exec_policy), std::forward<DataT>(data), scalar_val);
                }
                else
                {
                    return TinyDIP::pixelwise_transform(
                        std::forward<ExecPolicy>(exec_policy),
                        [this](auto&& elem) -> decltype(apply_leaf(std::forward<decltype(elem)>(elem)))
                        {
                            return apply_leaf(std::forward<decltype(elem)>(elem));
                        },
                        std::forward<DataT>(data)
                    );
                }
            }
        };
    }

    //  multiply template function implementation
    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename OStreamT = std::ostream
    >
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void multiply(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout)
    {
        auto transform_handler = make_meta_transform_handler<3, master_data_types>(
            "multiply",
            []<typename StreamT = std::ostream>(const auto& filtered_args, const std::string_view policy_str, StreamT& os)
            requires(std::derived_from<std::remove_cvref_t<StreamT>, std::ostream>)
            {
                const double scalar_val = parse_arg<double>(filtered_args[2]);

                print_policy_banner(
                    os,
                    std::format("Multiplying {} by {}", filtered_args[0], scalar_val),
                    policy_str
                );

                return [scalar_val, policy_str, &os]<typename DataT>(DataT&& data) -> std::any
                {
                    return execute_unary_data_op_with<true>(
                        detail_multiply::MultiplyOp{ scalar_val },
                        std::forward<DataT>(data),
                        policy_str,
                        os,
                        "scalar multiplication"
                    );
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
        "multiply",
        "Multiply an image or container by a scalar.",
        TransformerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::multiply(workspace, args, os);
        }
    );
}
