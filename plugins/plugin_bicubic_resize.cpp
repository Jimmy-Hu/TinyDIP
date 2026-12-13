/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for bicubic_resize */

#include "plugin_api.h"

namespace handlers
{
    //  bicubic_resize template function implementation
    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename OStreamT = std::ostream
    >
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr auto bicubic_resize(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout)
    {
        auto transform_handler = make_meta_transform_handler<4>(
            "bicubic_resize",
            []<typename StreamT = std::ostream>(const auto& filtered_args, const std::string_view policy_str, StreamT& os)
            requires(std::derived_from<std::remove_cvref_t<StreamT>, std::ostream>)
            {
                const std::size_t width = parse_arg<std::size_t>(filtered_args[2]);
                const std::size_t height = parse_arg<std::size_t>(filtered_args[3]);

                os << "Resizing " << filtered_args[0] << " to " << width << "x" << height;
                if (!std::ranges::empty(policy_str))
                {
                    os << " (Policy: " << policy_str << ")";
                }
                os << "...\n";

                return [width, height, policy_str, &os]<typename ImageType>(ImageType&& img) -> std::any
                {
                    return dispatch_callable_with_policy(
                        policy_str,
                        os,
                        "Input image type does not support copyResizeBicubic.",
                        [width, height](auto&&... call_args)
                            requires requires { TinyDIP::copyResizeBicubic(std::forward<decltype(call_args)>(call_args)..., width, height); }
                        {
                            return TinyDIP::copyResizeBicubic(std::forward<decltype(call_args)>(call_args)..., width, height);
                        },
                        std::forward<ImageType>(img)
                    );
                };
            }
        );

        transform_handler(workspace, args, os);
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "bicubic_resize",
        "Resize an image using Bicubic interpolation.",
        TransformerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::bicubic_resize(workspace, args, os);
        }
    );
}
