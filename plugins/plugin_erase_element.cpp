/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for erase_element command */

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
    constexpr void erase_element(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{})
    {
        detail_container_index::execute_indexed_container_command<false>(
            workspace,
            args,
            "erase_element",
            "Erasing",
            " that supports erasing",
            [](Workspace& ws, const std::string_view output_arg, const auto& candidate, const std::size_t index, auto& stream)
            {
                using DecayedT = std::remove_cvref_t<decltype(candidate)>;
                DecayedT new_container = candidate;
                auto it = std::ranges::begin(new_container);
                std::ranges::advance(it, index);
                new_container.erase(it);

                ws.store(output_arg.substr(1), std::move(new_container));
                stream << "Saved updated container to " << output_arg << ".\n";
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
        "erase_element",
        "Erase an element from a container by index.",
        TransformerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::erase_element(workspace, args, os);
        }
    );
}
