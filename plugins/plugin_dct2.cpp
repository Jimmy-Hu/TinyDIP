/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for dct2 command */

#include "plugin_dct_common.h"

namespace handlers
{
    namespace detail_dct2
    {
        struct Dct2Op
        {
            template <typename... Args>
            requires requires { TinyDIP::dct2(std::declval<Args>()...); }
            static constexpr decltype(auto) apply(Args&&... call_args)
            {
                return TinyDIP::dct2(std::forward<Args>(call_args)...);
            }
        };
    }

    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename OStreamT = std::ostream
    >
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void dct2(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout)
    {
        detail_dct::execute_dct_command<master_image_types, detail_dct2::Dct2Op>(
            workspace,
            args,
            "dct2",
            "DCT-2",
            "Input image type does not support dct2 operation.",
            os
        );
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "dct2",
        "Calculate Discrete Cosine Transformation for an image.",
        TransformerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::dct2(workspace, args, os);
        }
    );
}
