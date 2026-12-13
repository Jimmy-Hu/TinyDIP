/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for constructRGB */

#include "plugin_api.h"

namespace handlers
{
    //  construct_rgb template function implementation
    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename ImageLoaderFun = MetaImageIO::Loader,
        typename ImageSaverFun = MetaImageIO::Saver,
        typename ArgsContainer = std::vector<std::string_view>,
        typename OStreamT = std::ostream
    >
    requires(string_token_range<ArgsContainer> &&
             std::ranges::random_access_range<ArgsContainer> &&
             std::ranges::sized_range<ArgsContainer> &&
             std::default_initializable<ArgsContainer> &&
             std::invocable<ImageLoaderFun, const std::string_view, Workspace&> &&
             std::invocable<ImageSaverFun, const std::string_view, Workspace&, TinyDIP::Image<TinyDIP::RGB>&&> &&
             std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void construct_rgb(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{},
        ImageSaverFun&& image_saver_fun = ImageSaverFun{})
    {
        const std::string_view policy_str = extract_policy_string(args);
        const ArgsContainer filtered_args = args_filter<ArgsContainer>(args);

        if (std::ranges::size(filtered_args) < 4)
        {
            print_command_usage(os, "constructRGB");
            return;
        }

        const std::string_view r_arg = filtered_args[0];
        const std::string_view g_arg = filtered_args[1];
        const std::string_view b_arg = filtered_args[2];
        const std::string_view output_arg = filtered_args[3];

        print_policy_banner(
            os,
            std::string("Constructing RGB image from ") + std::string(r_arg) + ", " + std::string(g_arg) + ", " + std::string(b_arg),
            policy_str
        );

        using AllowedTypes = tuple_unique_t<std::tuple<TinyDIP::Image<std::uint8_t>, TinyDIP::Image<unsigned char>>>;

        auto load_gray_plane = [&](const std::string_view plane_arg, const char plane_label, TinyDIP::Image<TinyDIP::GrayScale>& out_plane) -> bool
        {
            bool ok = false;
            dispatch_data_operation<AllowedTypes>(
                plane_arg,
                workspace,
                image_loader_fun,
                [&]<typename ImgT>(ImgT&& img)
                {
                    if constexpr (std::same_as<std::remove_cvref_t<ImgT>, TinyDIP::Image<TinyDIP::GrayScale>>)
                    {
                        out_plane = std::forward<ImgT>(img);
                        ok = true;
                    }
                }
            );
            if (!ok)
            {
                os << "Error: Memory variable for " << plane_label << " plane not found or not an 8-bit unsigned integer type. Use 'im2uint8' first.\n";
            }
            return ok;
        };

        TinyDIP::Image<TinyDIP::GrayScale> img_r;
        TinyDIP::Image<TinyDIP::GrayScale> img_g;
        TinyDIP::Image<TinyDIP::GrayScale> img_b;
        if (!load_gray_plane(r_arg, 'R', img_r) ||
            !load_gray_plane(g_arg, 'G', img_g) ||
            !load_gray_plane(b_arg, 'B', img_b))
        {
            return;
        }

        if (!TinyDIP::is_size_same(img_r, img_g, img_b))
        {
            throw std::invalid_argument("Dimension mismatch among R, G, B plane images.");
        }

        auto exec_default = [&]() -> std::any
        {
            return TinyDIP::constructRGB(img_r, img_g, img_b);
        };

        auto exec_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
            requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
        {
            return TinyDIP::pixelwise_transform(
                std::forward<ExecPolicy>(exec_policy),
                [](const TinyDIP::GrayScale r, const TinyDIP::GrayScale g, const TinyDIP::GrayScale b) constexpr -> TinyDIP::RGB
                {
                    return TinyDIP::RGB{ { r, g, b } };
                },
                img_r,
                img_g,
                img_b
            );
        };

        std::any final_result = dispatch_policy_string(policy_str, exec_policy, exec_default, os);
        image_saver_fun(output_arg, workspace, std::move(std::any_cast<TinyDIP::Image<TinyDIP::RGB>&>(final_result)));
        os << "Saved to " << output_arg << "\n";
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "constructRGB",
        "Merge separate R, G, and B planes into an RGB image.",
        IndependentSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::construct_rgb(workspace, args, os);
        }
    );
}
