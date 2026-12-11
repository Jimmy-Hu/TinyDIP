/* Developed by Jimmy Hu */
/* Standalone Plugin Module 3 for cast: 1-Level Image Containers */

#include "plugin_cast.h"

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_cast_slice<std::tuple<>, master_image_container_types>(registry);
}
