/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for copy command */

#include "plugin_api.h"

namespace handlers
{
    //  copy template function implementation
    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename OStreamT = std::ostream
    >
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void copy(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout)
    {
        const auto var_pair = extract_two_workspace_var_names(os, args, "copy");
        if (!var_pair)
        {
            return;
        }
        const auto [src_name, dst_name] = *var_pair;

        auto val_opt = workspace.retrieve_any(src_name);
        if (val_opt.has_value())
        {
            workspace.store(dst_name, std::move(*val_opt));
            os << "Copied variable $" << src_name << " to $" << dst_name << ".\n";
        }
        else
        {
            os << "Error: Memory variable $" << src_name << " not found.\n";
        }
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "copy",
        "Copy a memory variable in the workspace to a new variable.",
        IndependentSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::copy(workspace, args, os);
        }
    );
}
