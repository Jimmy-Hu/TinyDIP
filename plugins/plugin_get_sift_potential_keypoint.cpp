/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for get_sift_potential_keypoint command */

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
    constexpr void get_sift_potential_keypoint(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout,
        ImageLoaderFun&& image_loader_fun = ImageLoaderFun{})
    {
        const std::string_view policy_str = extract_policy_string(args);
        const auto filtered_args = args_filter(args);

        if (std::ranges::size(filtered_args) < 2)
        {
            print_command_usage(os, "get_sift_potential_keypoint");
            return;
        }

        const std::string_view input_arg = filtered_args[0];
        const std::string_view output_arg = filtered_args[1];
        const auto out_var = require_workspace_var_name(os, output_arg);
        if (!out_var)
        {
            return;
        }

        const std::size_t octaves = (std::ranges::size(filtered_args) > 2) ? parse_arg<std::size_t>(filtered_args[2]) : 4;
        const std::size_t levels = (std::ranges::size(filtered_args) > 3) ? parse_arg<std::size_t>(filtered_args[3]) : 5;
        const double sigma = (std::ranges::size(filtered_args) > 4) ? parse_arg<double>(filtered_args[4]) : 1.6;
        const double k = (std::ranges::size(filtered_args) > 5) ? parse_arg<double>(filtered_args[5]) : std::numbers::sqrt2_v<double>;
        const double contrast = (std::ranges::size(filtered_args) > 6) ? parse_arg<double>(filtered_args[6]) : 8.0;
        const double edge = (std::ranges::size(filtered_args) > 7) ? parse_arg<double>(filtered_args[7]) : 12.1;
        const std::string_view resample_str = (std::ranges::size(filtered_args) > 8) ? filtered_args[8] : "bicubic";

        print_policy_banner(os, std::string("Extracting SIFT potential keypoints from ") + std::string(input_arg), policy_str);

        detail_sift::dispatch_double_elevated_sift_image(
            input_arg,
            workspace,
            "SIFT keypoint extraction",
            [&]<typename T>(T&& double_img)
            {
                using ImplDecayedT = std::remove_cvref_t<T>;
                using ImplElementT = std::remove_cvref_t<decltype(double_img.at(0, 0))>;

                auto resample_fn = [resample_str](const auto& img, const std::size_t w, const std::size_t h)
                {
                    if (resample_str == "lanczos")
                    {
                        return TinyDIP::lanczos_resample(img, w, h);
                    }
                    else if (resample_str == "bicubic")
                    {
                        return TinyDIP::copyResizeBicubic(img, w, h);
                    }
                    else
                    {
                        throw std::invalid_argument("Unknown resampling method. Use 'lanczos' or 'bicubic'.");
                    }
                };

                const std::string unsupported_msg =
                    std::string("Input image type [") + std::string(get_type_name<ImplDecayedT>()) +
                    "] does not support SIFT keypoint extraction.";

                if constexpr (std::floating_point<ImplElementT> || std::integral<ImplElementT>)
                {
                    std::any result = dispatch_callable_with_policy(
                        policy_str,
                        os,
                        unsupported_msg,
                        [octaves, levels, sigma, k, contrast, edge, &resample_fn](auto&&... call_args)
                        {
                            return TinyDIP::SIFT_impl::get_potential_keypoint(
                                std::forward<decltype(call_args)>(call_args)...,
                                octaves,
                                levels,
                                sigma,
                                k,
                                static_cast<ImplElementT>(contrast),
                                static_cast<ImplElementT>(edge),
                                resample_fn
                            );
                        },
                        std::forward<T>(double_img)
                    );

                    workspace.store(*out_var, std::move(result));
                    os << "Saved keypoints to " << output_arg << ".\n";
                }
                else
                {
                    throw std::invalid_argument(unsupported_msg);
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
        "get_sift_potential_keypoint",
        "Extract SIFT potential keypoints from an image.",
        TransformerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::get_sift_potential_keypoint(workspace, args, os);
        }
    );
}
