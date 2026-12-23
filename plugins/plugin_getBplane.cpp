/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for getBplane command */

#include "plugin_api.h"

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "getBplane",
        "Extract the Blue plane (channel 2) from a multi-channel image.",
        TransformerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::getPlane(workspace, args, os, 2);
        }
    );
}
