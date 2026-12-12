/* Developed by Jimmy Hu */
/* Shared Implementation Header for DCT/IDCT CLI Plugins (dct2, idct2, dct3, idct3) */

#ifndef TINYDIP_PLUGIN_DCT_COMMON_H
#define TINYDIP_PLUGIN_DCT_COMMON_H

#include "plugin_api.h"

namespace handlers
{
    namespace detail_dct
    {
        template <typename DctOp, typename TupleT>
        inline constexpr bool is_dct_op_for_tuple_v = false;

        template <typename DctOp, typename... Ts>
        inline constexpr bool is_dct_op_for_tuple_v<DctOp, std::tuple<Ts...>> =
            (sizeof...(Ts) > 0) &&
            ((requires(const Ts& x) { { DctOp::apply(x) } -> std::copy_constructible; }) || ...);

        template <
            typename CheckingTypes,
            typename DctOp,
            string_token_range RangeT = std::span<const std::string_view>,
            typename OStreamT = std::ostream
        >
        requires (TinyDIP::is_tuple<CheckingTypes>::value &&
                  is_dct_op_for_tuple_v<DctOp, CheckingTypes> &&
                  std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
        constexpr void execute_dct_command(
            Workspace& workspace,
            const RangeT& args,
            const std::string_view cmd_name,
            const std::string_view banner_label,
            const std::string_view unsupported_error_msg,
            OStreamT& os = std::cout)
        {
            auto transform_handler = make_meta_transform_handler<2, CheckingTypes>(
                cmd_name,
                [banner_label, unsupported_error_msg]<typename StreamT = std::ostream>(
                    const auto& filtered_args,
                    const std::string_view policy_str,
                    StreamT& os)
                requires(std::derived_from<std::remove_cvref_t<StreamT>, std::ostream>)
                {
                    os << "Calculating " << banner_label << " for " << filtered_args[0];
                    if (!std::ranges::empty(policy_str))
                    {
                        os << " (Policy: " << policy_str << ")";
                    }
                    os << "...\n";

                    return [policy_str, unsupported_error_msg, &os]<typename InputT>(InputT&& img) -> std::any
                    {
                        return dispatch_callable_with_policy(
                            policy_str,
                            os,
                            unsupported_error_msg,
                            [](auto&&... call_args)
                                requires requires { DctOp::apply(std::forward<decltype(call_args)>(call_args)...); }
                            {
                                return DctOp::apply(std::forward<decltype(call_args)>(call_args)...);
                            },
                            std::forward<InputT>(img)
                        );
                    };
                }
            );

            transform_handler(workspace, args, os);
        }
    }
}

#endif // TINYDIP_PLUGIN_DCT_COMMON_H
