/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for Mathematical Operations (Max) */

#include "plugin_extremum_common.h"

namespace handlers
{
    namespace detail_max
    {
        struct MaxOp
        {
            template <typename ImgT>
            requires requires { TinyDIP::max(std::declval<ImgT>()); }
            static constexpr decltype(auto) apply_image(ImgT&& img)
            {
                return TinyDIP::max(std::forward<ImgT>(img));
            }

            template <typename RangeDataT>
            requires requires { std::ranges::max(std::declval<RangeDataT>()); }
            static constexpr decltype(auto) apply_range(RangeDataT&& r)
            {
                return std::ranges::max(std::forward<RangeDataT>(r));
            }
        };
    }

    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename OStreamT = std::ostream
    >
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void max(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout)
    {
        detail_extremum::execute_extremum_command<detail_max::MaxOp>(workspace, args, "max", "Max", os);
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "max",
        "Calculate the maximum value of an image, histogram, or container.",
        TransformerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::max(workspace, args, os);
        }
    );
}
