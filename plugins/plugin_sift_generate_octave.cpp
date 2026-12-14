/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for sift_generate_octave command */

#include "plugin_sift_common.h"

namespace handlers
{
    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename ImageLoaderFun = MetaImageIO::Loader,
        typename OStreamT = std::ostream
    >
    requires(std::invocable<ImageLoaderFun, const std::string_view, Workspace&> &&
             std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void sift_generate_octave(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{})
    {
        auto it = std::ranges::begin(args);
        const auto end = std::ranges::end(args);
        if (it == end)
        {
            print_command_usage(os, "sift_generate_octave");
            return;
        }
        const std::string_view input_arg(*it);
        ++it;
        if (it == end)
        {
            print_command_usage(os, "sift_generate_octave");
            return;
        }
        const std::string_view output_arg(*it);
        ++it;
        const auto out_var = require_workspace_var_name(os, output_arg);
        if (!out_var)
        {
            return;
        }

        std::size_t levels = 5;
        if (it != end)
        {
            levels = parse_arg<std::size_t>(std::string_view(*it));
            ++it;
        }
        double initial_sigma = 1.6;
        if (it != end)
        {
            initial_sigma = parse_arg<double>(std::string_view(*it));
            ++it;
        }
        double k = std::numbers::sqrt2_v<double>;
        if (it != end)
        {
            k = parse_arg<double>(std::string_view(*it));
        }

        os << "Generating SIFT octave from " << input_arg << " with " << levels << " levels...\n";

        detail_sift::dispatch_double_elevated_sift_image(
            input_arg,
            workspace,
            "SIFT octave generation",
            [&]<typename T>(T&& double_img)
            {
                using ImplDecayedT = std::remove_cvref_t<T>;
                if constexpr (requires { TinyDIP::SIFT_impl::generate_octave(std::forward<T>(double_img), levels, initial_sigma, k); })
                {
                    auto result = TinyDIP::SIFT_impl::generate_octave(std::forward<T>(double_img), levels, initial_sigma, k);
                    workspace.store(*out_var, std::move(result));
                    os << "Saved SIFT octave to " << output_arg << ".\n";
                }
                else
                {
                    os << "Error: Elevated input image type [" << get_type_name<ImplDecayedT>() << "] does not support generate_octave.\n";
                }
            },
            os,
            std::forward<ImageLoaderFun>(image_loader_fun)
        );
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "sift_generate_octave",
        "Generate a SIFT octave (Difference of Gaussian images).",
        TransformerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::sift_generate_octave(workspace, args, os);
        }
    );
}
