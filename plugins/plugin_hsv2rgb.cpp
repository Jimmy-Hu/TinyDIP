/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for hsv2rgb command */

#include "plugin_api.h"

namespace handlers
{
    namespace detail_hsv2rgb
    {
        struct Hsv2RgbOp
        {
            template <typename... Args>
            requires requires { TinyDIP::hsv2rgb(std::declval<Args>()...); }
            static constexpr decltype(auto) apply(Args&&... call_args)
            {
                return TinyDIP::hsv2rgb(std::forward<Args>(call_args)...);
            }
        };
    }

    //  hsv2rgb template function implementation
    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename OStreamT = std::ostream
    >
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void hsv2rgb(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout)
    {
        execute_unary_transform_command<detail_hsv2rgb::Hsv2RgbOp, false>(
            workspace,
            args,
            os,
            "hsv2rgb",
            "hsv2rgb conversion",
            "Converting ",
            " to RGB"
        );
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "hsv2rgb",
        "Convert an HSV image or container to RGB color space.",
        TransformerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::hsv2rgb(workspace, args, os);
        }
    );
}
