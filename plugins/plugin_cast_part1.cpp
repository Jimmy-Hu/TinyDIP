/* Developed by Jimmy Hu */
/* Standalone Plugin Module 1 for cast: Fundamental Numeric Images and Disk Image Loading */

#include "plugin_cast.h"

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_cast_slice<image_types, std::tuple<>, std::tuple<>, std::tuple<>, true>(registry);
}
