/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for difference command */

#include "plugin_binary_math_common.h"

namespace handlers
{
    namespace detail_difference
    {
        struct DifferenceOp
        {
            template <typename A, typename B>
            requires ((!TinyDIP::is_bool_data_v<std::remove_cvref_t<A>>) &&
                      (!TinyDIP::is_bool_data_v<std::remove_cvref_t<B>>) &&
                      requires { TinyDIP::difference(std::declval<A>(), std::declval<B>()); })
            static constexpr decltype(auto) apply_default(A&& a, B&& b)
            {
                return TinyDIP::difference(std::forward<A>(a), std::forward<B>(b));
            }

            template <typename ExecPolicy, typename A, typename B>
            requires (std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>> &&
                      (!TinyDIP::is_bool_data_v<std::remove_cvref_t<A>>) &&
                      (!TinyDIP::is_bool_data_v<std::remove_cvref_t<B>>) &&
                      requires { TinyDIP::difference(std::declval<ExecPolicy>(), std::declval<A>(), std::declval<B>()); })
            static constexpr decltype(auto) apply_policy(ExecPolicy&& exec_policy, A&& a, B&& b)
            {
                return TinyDIP::difference(
                    std::forward<ExecPolicy>(exec_policy),
                    std::forward<A>(a),
                    std::forward<B>(b)
                );
            }
        };
    }

    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename ImageLoaderFun = MetaImageIO::Loader,
        typename ImageSaverFun = MetaImageIO::Saver,
        typename OStreamT = std::ostream,
        typename CheckingTypes = master_data_types,
        typename OutputCheckingTypes = CheckingTypes
    >
    requires(TinyDIP::is_tuple<CheckingTypes>::value &&
             TinyDIP::is_tuple<OutputCheckingTypes>::value &&
             detail_binary_math::is_binary_math_op_for_tuple_v<detail_difference::DifferenceOp, CheckingTypes> &&
             is_loader_for_std_tuple<CheckingTypes, ImageLoaderFun>::value &&
             is_saver_for_std_tuple<OutputCheckingTypes, ImageSaverFun>::value &&
             std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void difference(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{},
        ImageSaverFun&& image_saver_fun = ImageSaverFun{})
    {
        detail_binary_math::execute_binary_math_command<detail_difference::DifferenceOp, CheckingTypes, OutputCheckingTypes>(
            workspace,
            args,
            "difference",
            "absolute difference",
            "Calculating absolute difference between",
            "and",
            os,
            std::forward<ImageLoaderFun>(image_loader_fun),
            std::forward<ImageSaverFun>(image_saver_fun)
        );
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "difference",
        "Calculate the element-wise absolute difference |a - b| of two images or containers.",
        CombinerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::difference(workspace, args, os);
        }
    );
}
