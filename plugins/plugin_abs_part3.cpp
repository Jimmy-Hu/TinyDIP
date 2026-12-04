/* Developed by Jimmy Hu */
/* Standalone Plugin Module 3 for abs: Complex Images */

#include "plugin_abs.h"

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_abs_slice<complex_image_types, complex_abs_output_types>(registry);
}
