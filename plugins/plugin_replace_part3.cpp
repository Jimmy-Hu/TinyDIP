/* Developed by Jimmy Hu */
/* Standalone Plugin Module 3 for replace: Complex Images */

#include "plugin_replace.h"

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_replace_slice<complex_image_types, all_complex_types>(registry);
}
