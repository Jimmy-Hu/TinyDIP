/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for gaussian_figure_2d command */

#include "plugin_api.h"

namespace handlers
{
    //  gaussian_figure_2d template function implementation
    template <
        string_token_range RangeT = std::span<const std::string_view>,
        std::invocable<const std::string_view, Workspace&, TinyDIP::Image<double>&&> ImageSaverFun = MetaImageIO::Saver,
        typename OStreamT = std::ostream
    >
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void gaussian_figure_2d(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout,
        ImageSaverFun&& image_saver_fun = ImageSaverFun{})
    {
        auto it = std::ranges::begin(args);
        const auto end = std::ranges::end(args);
        std::array<std::string_view, 6> parsed_tokens{};
        for (std::size_t idx = 0; idx < parsed_tokens.size(); ++idx)
        {
            if (it == end)
            {
                print_command_usage(os, "gaussian_figure_2d");
                return;
            }
            parsed_tokens[idx] = std::string_view(*it);
            ++it;
        }

        const std::string_view output_arg = parsed_tokens[0];
        const std::size_t width = parse_arg<std::size_t>(parsed_tokens[1]);
        const std::size_t height = parse_arg<std::size_t>(parsed_tokens[2]);
        const std::size_t center_x = parse_arg<std::size_t>(parsed_tokens[3]);
        const std::size_t center_y = parse_arg<std::size_t>(parsed_tokens[4]);
        const double sigma = parse_arg<double>(parsed_tokens[5]);

        os << "Generating Gaussian Figure 2D with dimensions: " << width << " x " << height
           << ", center: (" << center_x << ", " << center_y << "), sigma: " << sigma << "...\n";

        auto output_img = TinyDIP::gaussianFigure2D(width, height, center_x, center_y, sigma);

        image_saver_fun(output_arg, workspace, std::move(output_img));
        os << "Saved to " << output_arg << "\n";
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "gaussian_figure_2d",
        "Generate a 2D Gaussian figure image.",
        DirectGeneratorSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::gaussian_figure_2d(workspace, args, os);
        }
    );
}
