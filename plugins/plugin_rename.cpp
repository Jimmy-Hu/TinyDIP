/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for rename command */

#include "plugin_api.h"

namespace handlers
{
    //  rename template function implementation
    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename OStreamT = std::ostream
    >
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void rename(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout)
    {
        const auto var_pair = extract_two_workspace_var_names(os, args, "rename");
        if (!var_pair)
        {
            return;
        }
        const auto [old_name, new_name] = *var_pair;

        const bool exists_and_renamed = (old_name == new_name)
            ? workspace.retrieve_any(old_name).has_value()
            : workspace.rename(old_name, new_name);

        if (exists_and_renamed)
        {
            os << "Renamed variable $" << old_name << " to $" << new_name << ".\n";
        }
        else
        {
            os << "Error: Memory variable $" << old_name << " not found.\n";
        }
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "rename",
        "Rename a memory variable in the workspace.",
        IndependentSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::rename(workspace, args, os);
        }
    );
}
