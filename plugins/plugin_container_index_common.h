/* Developed by Jimmy Hu */
/* Shared Implementation Header for Indexed Container Plugins (get_element, erase_element) */

#ifndef TINYDIP_PLUGIN_CONTAINER_INDEX_COMMON_H
#define TINYDIP_PLUGIN_CONTAINER_INDEX_COMMON_H

#include "plugin_api.h"

namespace handlers
{
    namespace detail_container_index
    {
        template <
            bool AllowStdArray,
            typename ContainerAction,
            typename ImageLoaderFun = MetaImageIO::Loader,
            typename OStreamT = std::ostream
        >
        requires(std::invocable<ImageLoaderFun, const std::string_view, Workspace&> &&
                 std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream> &&
                 std::invocable<ContainerAction&, std::vector<double>&>)
        constexpr void dispatch_container_mutation_command(
            Workspace& workspace,
            const std::string_view input_arg,
            const std::string_view unsupported_container_suffix,
            ContainerAction&& container_action,
            OStreamT& os = std::cout,
            ImageLoaderFun&& image_loader_fun = ImageLoaderFun{})
        {
            auto process_candidate = [&]<typename CandidateType>(CandidateType&& candidate)
            {
                using DecayedT = std::remove_cvref_t<CandidateType>;
                if constexpr (is_vector_v<DecayedT> || is_deque_v<DecayedT> || is_list_v<DecayedT> ||
                              (AllowStdArray && is_std_array_v<DecayedT>))
                {
                    container_action(std::forward<CandidateType>(candidate));
                }
                else
                {
                    os << "Error: Input type [" << get_type_name<DecayedT>() << "] is not a supported container type" << unsupported_container_suffix << ".\n";
                }
            };

            if (!dispatch_data_operation<all_container_dispatch_types>(input_arg, workspace, image_loader_fun, process_candidate))
            {
                os << "Error: Memory variable not found or unsupported type.\n";
            }
        }

        template <
            bool AllowStdArray,
            typename IndexedAction,
            string_token_range RangeT = std::span<const std::string_view>,
            typename ImageLoaderFun = MetaImageIO::Loader,
            typename OStreamT = std::ostream
        >
        requires(std::invocable<ImageLoaderFun, const std::string_view, Workspace&> &&
                 std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream> &&
                 std::invocable<IndexedAction&, Workspace&, std::string_view, std::vector<double>&, std::size_t, OStreamT&>)
        constexpr void execute_indexed_container_command(
            Workspace& workspace,
            const RangeT& args,
            const std::string_view cmd_name,
            const std::string_view action_verb,
            const std::string_view unsupported_container_suffix,
            IndexedAction&& indexed_action,
            OStreamT& os = std::cout,
            ImageLoaderFun&& image_loader_fun = ImageLoaderFun{})
        {
            auto it = std::ranges::begin(args);
            const auto end = std::ranges::end(args);
            if (it == end)
            {
                print_command_usage(os, cmd_name);
                return;
            }
            const std::string_view input_arg(*it);
            ++it;
            if (it == end)
            {
                print_command_usage(os, cmd_name);
                return;
            }
            const std::string_view output_arg(*it);
            ++it;
            if (it == end)
            {
                print_command_usage(os, cmd_name);
                return;
            }
            const std::string_view index_arg(*it);
            if (!require_workspace_var_name(os, output_arg))
            {
                return;
            }

            const std::size_t index = parse_arg<std::size_t>(index_arg);
            os << action_verb << " element at index " << index << " from " << input_arg << "...\n";

            dispatch_container_mutation_command<AllowStdArray>(
                workspace,
                input_arg,
                unsupported_container_suffix,
                [&]<typename CandidateType>(CandidateType&& candidate)
                {
                    if (index >= std::ranges::size(candidate))
                    {
                        os << "Error: Index " << index << " is out of bounds for container of size " << std::ranges::size(candidate) << ".\n";
                        return;
                    }
                    indexed_action(workspace, output_arg, std::forward<CandidateType>(candidate), index, os);
                },
                os,
                std::forward<ImageLoaderFun>(image_loader_fun)
            );
        }
    }
}

#endif // TINYDIP_PLUGIN_CONTAINER_INDEX_COMMON_H
