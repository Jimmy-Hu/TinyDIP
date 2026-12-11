/* Developed by Jimmy Hu */
/* Standalone Plugin Module 4 for cast: 2-Level Nested Image Containers */

#include "plugin_cast.h"

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_cast_slice<std::tuple<>, master_nested_image_container_types>(registry);
}
