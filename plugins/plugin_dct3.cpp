/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for dct3 command */

#include "plugin_dct_common.h"

namespace handlers
{
    namespace detail_dct3
    {
        struct Dct3Op
        {
            template <typename... Args>
            requires requires { TinyDIP::dct3(std::declval<Args>()...); }
            static constexpr decltype(auto) apply(Args&&... call_args)
            {
                return TinyDIP::dct3(std::forward<Args>(call_args)...);
            }
        };
    }

    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename OStreamT = std::ostream
    >
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void dct3(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout)
    {
        detail_dct::execute_dct_command<master_image_container_types, detail_dct3::Dct3Op>(
            workspace,
            args,
            "dct3",
            "DCT-3",
            "Input image container type does not support dct3 operation.",
            os
        );
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "dct3",
        "Calculate three-dimensional Discrete Cosine Transformation for an image.",
        TransformerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::dct3(workspace, args, os);
        }
    );
}
