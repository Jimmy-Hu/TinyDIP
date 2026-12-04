/* Developed by Jimmy Hu */
/* Standalone Plugin Module 2 for abs: Custom Scalar and MultiChannel Images */

#include "plugin_abs.h"

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_abs_slice<custom_and_multichannel_image_types>(registry);
}
