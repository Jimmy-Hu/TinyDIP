/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for normalize command */

#include "plugin_api.h"

namespace handlers
{
    namespace detail_normalize
    {
        struct NormalizeOp
        {
            template <typename... Args>
            requires requires { TinyDIP::normalize(std::declval<Args>()...); }
            static constexpr decltype(auto) apply(Args&&... call_args)
            {
                return TinyDIP::normalize(std::forward<Args>(call_args)...);
            }
        };
    }

    //  normalize template function implementation
    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename OStreamT = std::ostream
    >
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void normalize(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout)
    {
        execute_unary_transform_command<detail_normalize::NormalizeOp, true>(
            workspace,
            args,
            os,
            "normalize",
            "normalize operation",
            "Normalizing "
        );
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "normalize",
        "Normalize an image or container.",
        TransformerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::normalize(workspace, args, os);
        }
    );
}
