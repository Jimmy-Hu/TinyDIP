/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for idct3 command */

#include "plugin_dct_common.h"

namespace handlers
{
    namespace detail_idct3
    {
        struct Idct3Op
        {
            template <typename... Args>
            requires requires { TinyDIP::idct3(std::declval<Args>()...); }
            static constexpr decltype(auto) apply(Args&&... call_args)
            {
                return TinyDIP::idct3(std::forward<Args>(call_args)...);
            }
        };
    }

    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename OStreamT = std::ostream
    >
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void idct3(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout)
    {
        detail_dct::execute_dct_command<master_image_container_types, detail_idct3::Idct3Op>(
            workspace,
            args,
            "idct3",
            "Inverse DCT-3",
            "Input image container type does not support idct3 operation.",
            os
        );
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "idct3",
        "Calculate three-dimensional Inverse Discrete Cosine Transformation for an image container.",
        TransformerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::idct3(workspace, args, os);
        }
    );
}
