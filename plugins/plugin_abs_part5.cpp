/* Developed by Jimmy Hu */
/* Standalone Plugin Module 5 for abs: Histograms */

#include "plugin_abs.h"

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_abs_slice<histogram_types>(registry);
}
