/* Developed by Jimmy Hu */
/* Standalone Plugin Module 1 for replace: Fundamental Numeric Images */

#include "plugin_replace.h"

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_replace_slice<image_types, core_numeric_types>(registry);
}
