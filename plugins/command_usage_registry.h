/* Developed by Jimmy Hu */
/* Standalone Header for Command Usage Description Management */

#ifndef TINYDIP_COMMAND_USAGE_REGISTRY_H
#define TINYDIP_COMMAND_USAGE_REGISTRY_H

#include <algorithm>
#include <array>
#include <concepts>
#include <functional>
#include <iostream>
#include <map>
#include <print>
#include <ranges>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

//  Centralized registry class managing command usage descriptions with zero-allocation static defaults
//  and optional runtime overrides for dynamically registered commands.
class CommandUsageRegistry
{
private:
    static constexpr auto builtin_descriptions_ = std::to_array<std::pair<std::string_view, std::string_view>>({
        {"abs", "abs [execution_policy] <input_data | $var> <output_var | $var>"},
        {"add", "add [execution_policy] <input1_data | $var> <input2_data | $var> <output_var | $var>"},
        {"append_element", "append_element <input_container | $var> <element_val | $var> <$output_var>"},
        {"argmax", "argmax [execution_policy] <input_data | $var> [output_var | $var] [comparator]"},
        {"argmin", "argmin [execution_policy] <input_data | $var> [output_var | $var] [comparator]"},
        {"batch_add_zeros", "batch_add_zeros <input_dir> <output_dir>"},
        {"bicubic_resize", "bicubic_resize [execution_policy] <input_image | $var> <output_image | $var> <new_width> <new_height>"},
        {"cast", "cast [execution_policy] <input_data | $var> <output_var | $var> <target_type>"},
        {"clear", "clear"},
        {"constructRGB", "constructRGB [execution_policy] <R_img | $var> <G_img | $var> <B_img | $var> <output_img | $var>"},
        {"copy", "copy <$src_var> <$dst_var>"},
        {"cos", "cos [execution_policy] <input_data | $var> <output_var | $var>"},
        {"count", "count [execution_policy] <input_data | $var> <target_value | $var> [output_var | $var]"},
        {"create_container", "create_container <prototype_element | $var> <output_container | $var>"},
        {"dct2", "dct2 [execution_policy] <input_image | $var> <output_image | $var>"},
        {"dct3", "dct3 [execution_policy] <input_container | $var> <output_container | $var>"},
        {"divides", "divides [execution_policy] <input1_data | $var> <input2_data | $var> <output_var | $var>"},
        {"erase_element", "erase_element <input_container | $var> <output_var | $var> <index>"},
        {"estimate_gaussian_params_2d", "estimate_gaussian_params_2d [execution_policy] <input_img | $var> <output_var | $var> [max_iterations=1000] [tolerance=1e-7]"},
        {"euclidean_distance", "euclidean_distance [execution_policy] <input1_data | $var> <input2_data | $var> [output_var | $var]"},
        {"find", "find [execution_policy] <input_container | $var> <target_value | $var> [output_var | $var]"},
        {"gaussian_figure_2d", "gaussian_figure_2d <output_img | $var> <width> <height> <center_x> <center_y> <sigma>"},
        {"get_element", "get_element <input_container | $var> <output_var | $var> <index>"},
        {"get_sift_potential_keypoint", "get_sift_potential_keypoint [execution_policy] <input_img | $var> <output_var | $var> [octaves=4] [levels=5] [sigma=1.6] [k=1.414] [contrast_thresh=8.0] [edge_thresh=12.1] [resampling=bicubic]"},
        {"getBplane", "getBplane [execution_policy] <input_image | $var> <output_image | $var>"},
        {"getGplane", "getGplane [execution_policy] <input_image | $var> <output_image | $var>"},
        {"getRplane", "getRplane [execution_policy] <input_image | $var> <output_image | $var>"},
        {"grid", "grid [execution_policy] <output_bmp | $var> <width> <height> [grid_size=10]"},
        {"help", "help [command_name]"},
        {"histogram", "histogram [execution_policy] <input_image | $var> [output_var | $var] [count_type]"},
        {"hsv2rgb", "hsv2rgb [execution_policy] <input_data | $var> <output_var | $var>"},
        {"idct2", "idct2 [execution_policy] <input_image | $var> <output_image | $var>"},
        {"idct3", "idct3 [execution_policy] <input_container | $var> <output_container | $var>"},
        {"im2double", "im2double [execution_policy] <input_data | $var> <output_var | $var>"},
        {"im2uint8", "im2uint8 [execution_policy] <input_data | $var> <output_var | $var>"},
        {"info", "info <input_image | $var>"},
        {"lanczos_resample", "lanczos_resample [execution_policy] <input_image | $var> <output_image | $var> <new_width> <new_height> [a=3]"},
        {"load_plugins", "load_plugins [directory_path]"},
        {"load_workspace", "load_workspace <directory_bundle_path>"},
        {"manhattan_distance", "manhattan_distance [execution_policy] <input1_data | $var> <input2_data | $var> [output_var | $var]"},
        {"max", "max <input_data | $var> [output_var | $var]"},
        {"min", "min <input_data | $var> [output_var | $var]"},
        {"multiply", "multiply [execution_policy] <input_data | $var> <output_var | $var> <scalar>"},
        {"normalize", "normalize [execution_policy] <input_data | $var> <output_var | $var>"},
        {"ones", "ones <output_img | $var> <dim1> [dim2] [dim3] ..."},
        {"otsu_threshold", "otsu_threshold [execution_policy] <input_data | $var> [output_var | $var]"},
        {"print", "print <input_data | $var>"},
        {"rand", "rand <urbg_type> <output_bmp | $var> <dim1> [dim2] [dim3] ..."},
        {"read", "read <filepath> [$output_var]"},
        {"remove", "remove <$var1> [$var2] ... | remove all"},
        {"rename", "rename <$old_var> <$new_var>"},
        {"replace", "replace [execution_policy] <input_data | $var> <target_value | $var> <new_value | $var> <output_var | $var>"},
        {"rotate", "rotate [execution_policy] <input_image | $var> <output_image | $var> <angle>"},
        {"save_workspace", "save_workspace <directory_bundle_path>"},
        {"sift_generate_octave", "sift_generate_octave <input_image | $var> <output_var | $var> [levels=5] [initial_sigma=1.6] [k=1.414]"},
        {"sin", "sin [execution_policy] <input_data | $var> <output_var | $var>"},
        {"size", "size <input_container | $var> [output_var | $var]"},
        {"split", "split [execution_policy] <input_image | $var> <output_var | $var> <xsegments> <ysegments>"},
        {"subimage", "subimage [execution_policy] <input_image | $var> <output_image | $var> <x_offset> <y_offset> <width> <height>"},
        {"subtract", "subtract [execution_policy] <input1_data | $var> <input2_data | $var> <output_var | $var>"},
        {"sum", "sum [execution_policy] <input_data | $var> [output_var | $var]"},
        {"tan", "tan [execution_policy] <input_data | $var> <output_var | $var>"},
        {"test", "test"},
        {"to_complex", "to_complex [execution_policy] <input_data | $var> <output_var | $var>"},
        {"transform_container", "transform_container [execution_policy] <input_container | $var> <output_container | $var> <command_name> [command_args...]"},
        {"vars", "vars"},
        {"version", "version"},
        {"write", "write [execution_policy] <$input_var> <filepath> [jpeg_quality=95] [444|420|gray]"},
        {"zeros", "zeros <output_img | $var> <dim1> [dim2] [dim3] ..."}
    });

    std::map<std::string, std::string, std::less<>> dynamic_overrides_;

    [[nodiscard]] static constexpr std::string_view find_builtin(const std::string_view name) noexcept
    {
        const auto it = std::ranges::find_if(
            builtin_descriptions_,
            [name](const auto& entry) constexpr noexcept { return entry.first == name; }
        );
        return (it != std::ranges::cend(builtin_descriptions_)) ? it->second : std::string_view{};
    }

public:
    CommandUsageRegistry() = default;

    //  Register or update a command's usage string dynamically (e.g., from plugins)
    void register_usage(const std::string_view command_name, const std::string_view usage_string)
    {
        dynamic_overrides_.insert_or_assign(std::string(command_name), std::string(usage_string));
    }

    //  Check whether a command name exists in the registry
    [[nodiscard]] bool has_usage(const std::string_view command_name) const noexcept
    {
        return dynamic_overrides_.find(command_name) != std::ranges::end(dynamic_overrides_) ||
               !find_builtin(command_name).empty();
    }

    //  Retrieve usage description by command name (falls back to returning the input view if not registered)
    [[nodiscard]] std::string_view get_usage(const std::string_view command_name_or_usage) const noexcept
    {
        if (auto it = dynamic_overrides_.find(command_name_or_usage); it != std::ranges::end(dynamic_overrides_))
        {
            return it->second;
        }
        const std::string_view builtin = find_builtin(command_name_or_usage);
        return builtin.empty() ? command_name_or_usage : builtin;
    }

    //  Read-only subscript operator for convenient lookup (e.g., registry["count"])
    std::string_view operator[](const std::string_view command_name_or_usage) const noexcept
    {
        return get_usage(command_name_or_usage);
    }

    //  Format and print the usage string along with execution policy hints when applicable
    template <typename OStreamT = std::ostream>
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    void print_usage(OStreamT& os, const std::string_view command_name_or_usage) const
    {
        const std::string_view usage_string = get_usage(command_name_or_usage);
        std::print(os, "Usage: {}\n", usage_string);
        if (usage_string.find("[execution_policy]") != std::string_view::npos)
        {
            std::print(os, "       Optional Execution policies: seq, par, par_unseq, unseq\n");
        }
    }
};

//  Global singleton accessor for the CommandUsageRegistry
inline CommandUsageRegistry& get_command_usage_registry()
{
    static CommandUsageRegistry instance;
    return instance;
}

//  Helper to structurally format and output command usage descriptions by command name
template <typename OStreamT = std::ostream>
requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
inline void print_command_usage(
    OStreamT& os,
    const std::string_view command_name_or_usage)
{
    get_command_usage_registry().print_usage(os, command_name_or_usage);
}

#endif // TINYDIP_COMMAND_USAGE_REGISTRY_H