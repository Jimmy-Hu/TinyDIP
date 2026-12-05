/* Developed by Jimmy Hu */
/* Standalone Plugin Module 4 for replace: Standard Sequence Containers */

#include "plugin_replace.h"

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_replace_slice<sequence_container_types, core_numeric_types>(registry);
}
