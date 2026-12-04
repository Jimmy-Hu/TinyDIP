/* Developed by Jimmy Hu */
/* Standalone Plugin Module 4 for abs: Standard Sequence Containers */

#include "plugin_abs.h"

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_abs_slice<sequence_container_types>(registry);
}
