/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for Mathematical Operations (Subtract) */

#include "plugin_binary_math_common.h"

namespace handlers
{
    namespace detail_subtract
    {
        struct SubtractOp
        {
            template <typename A, typename B>
            requires requires { std::declval<A>() - std::declval<B>(); }
            static constexpr decltype(auto) apply_default(A&& a, B&& b)
            {
                return std::forward<A>(a) - std::forward<B>(b);
            }

            template <typename ExecPolicy, typename A, typename B>
            requires requires { TinyDIP::subtract(std::declval<ExecPolicy>(), std::declval<A>(), std::declval<B>()); }
            static constexpr decltype(auto) apply_policy(ExecPolicy&& exec_policy, A&& a, B&& b)
            {
                return TinyDIP::subtract(std::forward<ExecPolicy>(exec_policy), std::forward<A>(a), std::forward<B>(b));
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
             std::invocable<ImageLoaderFun, const std::string_view, Workspace&> &&
             is_saver_for_std_tuple<OutputCheckingTypes, ImageSaverFun>::value &&
             std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void subtract(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{},
        ImageSaverFun&& image_saver_fun = ImageSaverFun{})
    {
        detail_binary_math::execute_binary_math_command<detail_subtract::SubtractOp, CheckingTypes, OutputCheckingTypes>(
            workspace,
            args,
            "subtract",
            "subtraction",
            "Subtracting",
            "from",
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
        "subtract",
        "Subtract two images or containers pixel-wise.",
        CombinerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::subtract(workspace, args, os);
        }
    );
}
