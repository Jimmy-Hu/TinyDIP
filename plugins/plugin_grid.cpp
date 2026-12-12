/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for grid (grid_generator) command */

#include "plugin_api.h"

namespace handlers
{
    //  grid_generator template function implementation
    template <
        string_token_range RangeT = std::span<const std::string_view>,
        std::invocable<const std::string_view, Workspace&, TinyDIP::Image<TinyDIP::RGB>&&> ImageSaverFun = MetaImageIO::Saver,
        typename OStreamT = std::ostream
    >
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void grid_generator(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout,
        ImageSaverFun&& image_saver_fun = ImageSaverFun{})
    {
        const std::string_view policy_str = extract_policy_string(args);
        const auto filtered_args = args_filter(args);

        if (std::ranges::size(filtered_args) < 3)
        {
            print_command_usage(os, "grid");
            return;
        }

        const std::string_view output_arg = filtered_args[0];
        const std::size_t width = parse_arg<std::size_t>(filtered_args[1]);
        const std::size_t height = parse_arg<std::size_t>(filtered_args[2]);
        const std::size_t grid_size = (std::ranges::size(filtered_args) > 3)
            ? parse_arg<std::size_t>(filtered_args[3])
            : std::size_t{10};

        print_policy_banner(
            os,
            std::string("Generating grid image (") + std::to_string(width) + "x" + std::to_string(height) +
                ") with cell size " + std::to_string(grid_size),
            policy_str
        );

        auto make_grid_pixel = [grid_size](const std::size_t x, const std::size_t y) constexpr -> TinyDIP::RGB
        {
            const std::uint8_t ch = (x % grid_size == 0 || y % grid_size == 0) ? 0 : 255;
            return TinyDIP::RGB{ { ch, ch, ch } };
        };

        auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
            requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
        {
            TinyDIP::Image<TinyDIP::RGB> output_img(width, height);
            if (std::is_constant_evaluated())
            {
                for (std::size_t y = 0; y < height; ++y)
                {
                    for (std::size_t x = 0; x < width; ++x)
                    {
                        output_img.at(x, y) = make_grid_pixel(x, y);
                    }
                }
                return output_img;
            }
            auto indices = std::views::iota(std::size_t{0}, width * height);
            std::for_each(
                std::forward<ExecPolicy>(exec_policy),
                std::ranges::begin(indices),
                std::ranges::end(indices),
                [&](const std::size_t idx)
                {
                    output_img.at(idx % width, idx / width) = make_grid_pixel(idx % width, idx / width);
                }
            );
            return output_img;
        };

        std::any final_result = dispatch_policy_string(
            policy_str,
            exec_policy,
            [&]() -> std::any { return exec_policy(std::execution::seq); },
            os
        );
        image_saver_fun(output_arg, workspace, std::move(std::any_cast<TinyDIP::Image<TinyDIP::RGB>&>(final_result)));
        os << "Saved to " << output_arg << "\n";
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "grid",
        "Generate a grid image.",
        DirectGeneratorSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::grid_generator(workspace, args, os);
        }
    );
}
