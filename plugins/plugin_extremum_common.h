/* Developed by Jimmy Hu */
/* Shared Implementation Header for Extremum CLI Plugins (max, min) */

#ifndef TINYDIP_PLUGIN_EXTREMUM_COMMON_H
#define TINYDIP_PLUGIN_EXTREMUM_COMMON_H

#include "plugin_api.h"

namespace handlers
{
    namespace detail_extremum
    {
        using extremum_checking_types = tuple_cat_t<
            master_data_types,
            master_histogram_types
        >;

        template <
            typename ExtremumOp,
            string_token_range RangeT = std::span<const std::string_view>,
            typename OStreamT = std::ostream
        >
        requires (std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream> &&
                  requires(const TinyDIP::Image<double>& img, const std::vector<double>& vec) {
                      ExtremumOp::apply_image(img);
                      ExtremumOp::apply_range(vec);
                  })
        constexpr void execute_extremum_command(
            Workspace& workspace,
            const RangeT& args,
            const std::string_view cmd_name,
            const std::string_view capitalized_name,
            OStreamT& os = std::cout)
        {
            auto transform_handler = make_meta_scalar_handler<1, extremum_checking_types>(
                cmd_name,
                cmd_name,
                capitalized_name,
                [cmd_name]<typename StreamT = std::ostream>(
                    const auto& filtered_args,
                    const std::string_view policy_str,
                    StreamT& os)
                requires(std::derived_from<std::remove_cvref_t<StreamT>, std::ostream>)
                {
                    if (!std::ranges::empty(policy_str))
                    {
                        os << "Warning: Execution policy '" << policy_str << "' is ignored for '" << cmd_name << "'.\n";
                    }
                    os << "Calculating " << cmd_name << " of " << filtered_args[0] << "...\n";

                    return [cmd_name]<typename DataT>(DataT&& data) -> std::any
                    {
                        using DecayedDataT = std::remove_cvref_t<DataT>;

                        if constexpr (TinyDIP::is_complex_data_v<DecayedDataT>)
                        {
                            throw std::invalid_argument(
                                std::string("Input data type (complex) does not support ") +
                                std::string(cmd_name) + " (elements are not comparable)."
                            );
                            return std::any{};
                        }
                        else if constexpr (TinyDIP::is_Image<DecayedDataT>::value || TinyDIP::is_Histogram_v<DecayedDataT>)
                        {
                            if constexpr (requires { ExtremumOp::apply_image(std::forward<DataT>(data)); })
                            {
                                return ExtremumOp::apply_image(std::forward<DataT>(data));
                            }
                            else
                            {
                                constexpr std::string_view kind =
                                    TinyDIP::is_Image<DecayedDataT>::value ? "image" : "histogram";
                                throw std::invalid_argument(
                                    std::string("Input ") + std::string(kind) + " type does not support " + std::string(cmd_name) + "."
                                );
                                return std::any{};
                            }
                        }
                        else
                        {
                            if constexpr (requires { ExtremumOp::apply_range(std::forward<DataT>(data)); })
                            {
                                return ExtremumOp::apply_range(std::forward<DataT>(data));
                            }
                            else
                            {
                                throw std::invalid_argument(
                                    std::string("Input container type does not support ") +
                                    std::string(cmd_name) + " (elements are not comparable)."
                                );
                                return std::any{};
                            }
                        }
                    };
                }
            );

            transform_handler(workspace, args, os);
        }
    }
}

#endif // TINYDIP_PLUGIN_EXTREMUM_COMMON_H
