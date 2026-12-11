/* Developed by Jimmy Hu */
/* Standalone Plugin Module 5 for cast: 1D Sequence Containers and Scalar Workspace Variables */

#include "plugin_cast.h"

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_cast_slice<
        std::tuple<>,
        std::tuple<>,
        sequence_container_types,
        cast_detail::castable_scalar_types
    >(registry);
}
