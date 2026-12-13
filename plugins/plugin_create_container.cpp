/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for create_container command */

#include "plugin_api.h"

namespace handlers
{
    //  create_container template function implementation
    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename ImageLoaderFun = MetaImageIO::Loader,
        typename OStreamT = std::ostream
    >
    requires(std::invocable<ImageLoaderFun, const std::string_view, Workspace&> &&
             std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void create_container(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{})
    {
        auto it = std::ranges::begin(args);
        const auto end = std::ranges::end(args);
        if (it == end)
        {
            print_command_usage(os, "create_container");
            return;
        }
        const std::string_view input_arg(*it);
        ++it;
        if (it == end)
        {
            print_command_usage(os, "create_container");
            return;
        }
        const std::string_view output_arg(*it);
        const auto out_var = require_workspace_var_name(os, output_arg);
        if (!out_var)
        {
            return;
        }

        os << "Creating container based on type of " << input_arg << "...\n";

        auto process_create = [&]<typename CandidateType, typename DecayedT = std::remove_cvref_t<CandidateType>>(CandidateType&& candidate)
        {
            std::vector<DecayedT> new_vec;
            new_vec.emplace_back(std::forward<CandidateType>(candidate));

            workspace.store(*out_var, std::move(new_vec));
            os << "Created container and added initial element. Saved [std::vector<" << get_type_name<DecayedT>() << ">] to " << output_arg << ".\n";
        };

        int parsed_int = 0;
        if (try_parse_non_file_scalar(input_arg, parsed_int))
        {
            process_create(parsed_int);
            return;
        }

        double parsed_double = 0.0;
        if (try_parse_non_file_scalar(input_arg, parsed_double))
        {
            process_create(parsed_double);
            return;
        }

        using AllElementTypes = tuple_unique_t<tuple_cat_t<
            master_scalar_types,
            master_image_types,
            master_image_container_types,
            master_histogram_types
        >>;

        if (!dispatch_data_operation<AllElementTypes>(input_arg, workspace, image_loader_fun, process_create))
        {
            os << "Error: Memory variable not found or unsupported type.\n";
        }
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "create_container",
        "Create a std::vector container initialized with the provided prototype element.",
        TransformerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::create_container(workspace, args, os);
        }
    );
}
