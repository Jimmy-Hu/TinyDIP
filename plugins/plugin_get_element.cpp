/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for get_element command */

#include "plugin_container_index_common.h"

namespace handlers
{
    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename ImageLoaderFun = MetaImageIO::Loader,
        typename OStreamT = std::ostream
    >
    requires(std::invocable<ImageLoaderFun, const std::string_view, Workspace&> &&
             std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void get_element(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{})
    {
        detail_container_index::execute_indexed_container_command<true>(
            workspace,
            args,
            "get_element",
            "Extracting",
            "",
            [](Workspace& ws, const std::string_view output_arg, const auto& candidate, const std::size_t index, auto& stream)
            {
                auto it = std::ranges::begin(candidate);
                std::ranges::advance(it, index);

                ws.store(output_arg.substr(1), *it);
                stream << "Saved element to " << output_arg << ".\n";
            },
            os,
            std::forward<ImageLoaderFun>(image_loader_fun)
        );
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "get_element",
        "Extract an element from a container (e.g., an octave vector) by index.",
        TransformerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::get_element(workspace, args, os);
        }
    );
}
