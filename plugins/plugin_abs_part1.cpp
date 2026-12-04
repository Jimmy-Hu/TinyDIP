/* Developed by Jimmy Hu */
/* Standalone Plugin Module 1 for abs: Fundamental Numeric Images */

#include "plugin_abs.h"

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_abs_slice<image_types>(registry);
}
