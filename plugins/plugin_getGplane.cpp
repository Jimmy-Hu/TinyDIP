/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for getGplane command */

#include "plugin_api.h"

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "getGplane",
        "Extract the Green plane (channel 1) from a multi-channel image.",
        TransformerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::getPlane(workspace, args, os, 1);
        }
    );
}
