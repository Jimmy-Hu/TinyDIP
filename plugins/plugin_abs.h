/* Developed by Jimmy Hu */
/* Isolated Header for abs Operation */

#ifndef TINYDIP_PLUGIN_ABS_H
#define TINYDIP_PLUGIN_ABS_H

#include "plugin_api.h"

namespace handlers
{
    namespace detail_abs
    {
        struct AbsOp
        {
            template <typename... Args>
            requires requires { TinyDIP::abs(std::declval<Args>()...); }
            static constexpr decltype(auto) apply(Args&&... call_args)
            {
                return TinyDIP::abs(std::forward<Args>(call_args)...);
            }

            template <typename Arg>
            requires requires { TinyDIP::generic_abs(std::declval<Arg>()); }
            static constexpr decltype(auto) apply_leaf(Arg&& arg)
            {
                return TinyDIP::generic_abs(std::forward<Arg>(arg));
            }
        };
    }

    //  abs template function implementation
    template <
        typename CheckingTypes = tuple_cat_t<master_data_types, master_histogram_types>,
        typename OutputCheckingTypes = CheckingTypes,
        string_token_range RangeT = std::span<const std::string_view>,
        typename OStreamT = std::ostream
    >
    requires (TinyDIP::is_tuple<CheckingTypes>::value &&
              TinyDIP::is_tuple<OutputCheckingTypes>::value &&
              std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr auto abs(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout
    )
    {
        execute_unary_transform_command<detail_abs::AbsOp, true, CheckingTypes, OutputCheckingTypes>(
            workspace,
            args,
            os,
            "abs",
            "abs operation",
            "Calculating abs of "
        );
    }
}

// abs(Image<complex<T>>) produces Image<T> or Image<MultiChannel<T, 3>>
using complex_abs_output_types = tuple_cat_t<
    tuple_map_t<image_t, core_floating_point_types>,
    tuple_map_t<image_t, tuple_map_t<multichannel_t, core_floating_point_types>>
>;

using histogram_types = master_histogram_types;

template <typename CheckingTypes, typename OutputCheckingTypes = CheckingTypes>
requires (TinyDIP::is_tuple<CheckingTypes>::value && TinyDIP::is_tuple<OutputCheckingTypes>::value)
inline void register_abs_slice(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "abs",
        "Calculate the absolute value of an image, histogram, or container.",
        TransformerSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::abs<CheckingTypes, OutputCheckingTypes>(workspace, args, os);
        }
    );
}

#endif // TINYDIP_PLUGIN_ABS_H
