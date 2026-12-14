/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for rotate command */

#include "plugin_api.h"

namespace handlers
{
    //  rotate template function implementation
    template <
        string_token_range RangeT = std::span<const std::string_view>,
        typename OStreamT = std::ostream
    >
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void rotate(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout)
    {
        auto transform_handler = make_meta_transform_handler<3>(
            "rotate",
            []<typename StreamT = std::ostream>(const auto& filtered_args, const std::string_view policy_str, StreamT& os)
            requires(std::derived_from<std::remove_cvref_t<StreamT>, std::ostream>)
            {
                const double angle = parse_arg<double>(filtered_args[2]);

                os << "Rotating " << filtered_args[0] << " by " << angle;
                if (!std::ranges::empty(policy_str))
                {
                    os << " (Policy: " << policy_str << ")";
                }
                os << "...\n";

                return [angle, policy_str, &os]<typename ImageType>(ImageType&& img) -> std::any
                {
                    return dispatch_callable_with_policy(
                        policy_str,
                        os,
                        "Input image type does not support rotate_detail_shear_transformation.",
                        [angle](auto&&... call_args)
                            requires requires { TinyDIP::rotate_detail_shear_transformation(std::forward<decltype(call_args)>(call_args)..., angle); }
                        {
                            return TinyDIP::rotate_detail_shear_transformation(
                                std::forward<decltype(call_args)>(call_args)...,
                                angle
                            );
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
        "rotate",
        "Rotate an image using shear transformations.",
        TransformerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::rotate(workspace, args, os);
        }
    );
}
