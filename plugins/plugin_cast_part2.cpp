/* Developed by Jimmy Hu */
/* Standalone Plugin Module 2 for cast: Color, MultiChannel, and Complex Images */

#include "plugin_cast.h"

using non_numeric_cast_image_types = tuple_cat_t<
    custom_and_multichannel_image_types,
    complex_image_types
>;

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_cast_slice<non_numeric_cast_image_types>(registry);
}
