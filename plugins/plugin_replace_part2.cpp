/* Developed by Jimmy Hu */
/* Standalone Plugin Module 2 for replace: Custom Scalar and MultiChannel Images */

#include "plugin_replace.h"

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_replace_slice<custom_and_multichannel_image_types, all_custom_scalar_types>(registry);
}
