/* Developed by Jimmy Hu */
/* Shared Implementation Header for Distance CLI Plugins (manhattan_distance, euclidean_distance) */

#ifndef TINYDIP_PLUGIN_DISTANCE_COMMON_H
#define TINYDIP_PLUGIN_DISTANCE_COMMON_H

#include <variant>
#include "plugin_api.h"

namespace handlers
{
    namespace detail_distance
    {
        using distance_scalar_types = tuple_unique_t<leaf_scalar_types>;

        using distance_workspace_types = tuple_unique_t<tuple_cat_t<
            master_data_types,
            master_image_container_types,
            master_nested_container_types,
            distance_scalar_types
        >>;

        struct Point3D
        {
            std::array<double, 3> coords{};
        };

        using CanonicalOperand = std::variant<
            double,
            std::complex<double>,
            Point3D,
            std::vector<double>,
            TinyDIP::Image<double>,
            TinyDIP::Image<std::complex<double>>,
            TinyDIP::Image<TinyDIP::RGB_DOUBLE>,
            TinyDIP::Image<TinyDIP::HSV>,
            TinyDIP::Image<TinyDIP::MultiChannel<double, 3>>,
            TinyDIP::Image<TinyDIP::MultiChannel<std::complex<double>, 3>>
        >;

        template <typename T>
        struct is_three_channel_image : std::false_type {};

        template <typename ElemT>
        struct is_three_channel_image<TinyDIP::Image<ElemT>>
            : std::bool_constant<TinyDIP::multichannel_channel_count<ElemT>::value == 3> {};

        template <typename T>
        constexpr bool yields_three_channel_distance()
        {
            using DecayedT = std::remove_cvref_t<T>;
            if constexpr (is_three_channel_image<DecayedT>::value)
            {
                return true;
            }
            else if constexpr (std::ranges::input_range<DecayedT> && !TinyDIP::is_Image<DecayedT>::value)
            {
                using ElemT = std::remove_cvref_t<std::ranges::range_value_t<DecayedT>>;
                return yields_three_channel_distance<ElemT>();
            }
            else
            {
                return false;
            }
        }

        template <typename Z1, typename Z2>
        requires (is_std_complex_v<std::remove_cvref_t<Z1>> &&
                  is_std_complex_v<std::remove_cvref_t<Z2>> &&
                  std::convertible_to<typename std::remove_cvref_t<Z1>::value_type, double> &&
                  std::convertible_to<typename std::remove_cvref_t<Z2>::value_type, double>)
        [[nodiscard]] constexpr std::complex<double> complex_double_diff(const Z1& z1, const Z2& z2) noexcept
        {
            return std::complex<double>(
                static_cast<double>(z1.real()) - static_cast<double>(z2.real()),
                static_cast<double>(z1.imag()) - static_cast<double>(z2.imag())
            );
        }

        template <typename PixelT>
        requires (TinyDIP::Multichannel<PixelT> &&
                  (TinyDIP::multichannel_channel_count<PixelT>::value >= 3) &&
                  std::constructible_from<double, decltype((std::declval<const PixelT&>().channels[0]))>)
        [[nodiscard]] constexpr std::array<double, 3> channels_to_double_array3(const PixelT& px) noexcept
        {
            return std::array<double, 3>{
                static_cast<double>(px.channels[0]),
                static_cast<double>(px.channels[1]),
                static_cast<double>(px.channels[2])
            };
        }

        template <typename ElemT>
        requires std::constructible_from<double, const ElemT&>
        constexpr TinyDIP::Image<TinyDIP::MultiChannel<double, 3>> to_double_multichannel_image(
            const TinyDIP::Image<TinyDIP::MultiChannel<ElemT, 3>>& src)
        {
            return TinyDIP::pixelwise_transform(
                [](const TinyDIP::MultiChannel<ElemT, 3>& px) -> TinyDIP::MultiChannel<double, 3>
                {
                    return TinyDIP::MultiChannel<double, 3>{ channels_to_double_array3(px) };
                },
                src
            );
        }

        template <std::floating_point FloatT>
        constexpr TinyDIP::Image<TinyDIP::MultiChannel<std::complex<double>, 3>> to_complex_double_multichannel_image(
            const TinyDIP::Image<TinyDIP::MultiChannel<std::complex<FloatT>, 3>>& src)
        {
            return TinyDIP::pixelwise_transform(
                [](const TinyDIP::MultiChannel<std::complex<FloatT>, 3>& px) -> TinyDIP::MultiChannel<std::complex<double>, 3>
                {
                    return TinyDIP::MultiChannel<std::complex<double>, 3>{
                        std::array<std::complex<double>, 3>{
                            std::complex<double>(static_cast<double>(px.channels[0].real()), static_cast<double>(px.channels[0].imag())),
                            std::complex<double>(static_cast<double>(px.channels[1].real()), static_cast<double>(px.channels[1].imag())),
                            std::complex<double>(static_cast<double>(px.channels[2].real()), static_cast<double>(px.channels[2].imag()))
                        }
                    };
                },
                src
            );
        }

        template <std::floating_point FloatT>
        constexpr TinyDIP::Image<std::complex<double>> to_complex_double_image(
            const TinyDIP::Image<std::complex<FloatT>>& src)
        {
            return TinyDIP::pixelwise_transform(
                [](const std::complex<FloatT>& px) -> std::complex<double>
                {
                    return std::complex<double>(static_cast<double>(px.real()), static_cast<double>(px.imag()));
                },
                src
            );
        }

        template <typename ImgT, typename TermFn, typename FinalizeFn, typename OStreamT>
        requires (TinyDIP::is_Image<ImgT>::value &&
                  is_std_complex_v<TinyDIP::extract_image_element_t<ImgT>> &&
                  std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream> &&
                  std::invocable<const TermFn&, std::complex<double>> &&
                  std::convertible_to<std::invoke_result_t<const TermFn&, std::complex<double>>, double> &&
                  std::invocable<const FinalizeFn&, double>)
        constexpr std::any reduce_complex_image_distance(
            const ImgT& a,
            const ImgT& b,
            const std::string_view policy_str,
            OStreamT& os,
            const TermFn term_fn,
            const FinalizeFn finalize_fn)
        {
            using ElemT = TinyDIP::extract_image_element_t<ImgT>;
            auto compute_with_policy = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
            {
                const double sum = TinyDIP::two_input_map_reduce(
                    std::forward<ExecPolicy>(exec_policy),
                    a.getImageData(),
                    b.getImageData(),
                    0.0,
                    [&term_fn](const ElemT& z1, const ElemT& z2) -> double
                    {
                        return term_fn(complex_double_diff(z1, z2));
                    }
                );
                return finalize_fn(sum);
            };
            return dispatch_policy_string(
                policy_str,
                compute_with_policy,
                [&]() -> std::any { return compute_with_policy(std::execution::seq); },
                os
            );
        }

        template <typename ImgT, typename TermFn, typename FinalizeFn, typename OStreamT>
        requires (TinyDIP::is_Image<ImgT>::value &&
                  TinyDIP::is_MultiChannel<TinyDIP::extract_image_element_t<ImgT>>::value &&
                  (TinyDIP::multichannel_channel_count<TinyDIP::extract_image_element_t<ImgT>>::value == 3) &&
                  TinyDIP::is_complex_data_v<ImgT> &&
                  std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream> &&
                  std::invocable<const TermFn&, std::complex<double>> &&
                  std::convertible_to<std::invoke_result_t<const TermFn&, std::complex<double>>, double> &&
                  std::invocable<const FinalizeFn&, const TinyDIP::MultiChannel<double, 3>&>)
        constexpr std::any reduce_complex_mc3_image_distance(
            const ImgT& a,
            const ImgT& b,
            const std::string_view policy_str,
            OStreamT& os,
            const TermFn term_fn,
            const FinalizeFn finalize_fn)
        {
            using ElemT = TinyDIP::extract_image_element_t<ImgT>;
            auto compute_mc = [&]<typename ExecPolicy>(ExecPolicy&& exec_policy) -> std::any
                requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
            {
                const auto mc_sum = TinyDIP::two_input_map_reduce(
                    std::forward<ExecPolicy>(exec_policy),
                    a.getImageData(),
                    b.getImageData(),
                    TinyDIP::MultiChannel<double, 3>{},
                    [&term_fn](const ElemT& p1, const ElemT& p2) -> TinyDIP::MultiChannel<double, 3>
                    {
                        std::array<double, 3> vals{};
                        for (std::size_t c = 0; c < 3; ++c)
                        {
                            vals[c] = term_fn(complex_double_diff(p1.channels[c], p2.channels[c]));
                        }
                        return TinyDIP::MultiChannel<double, 3>{ vals };
                    }
                );
                return finalize_fn(mc_sum);
            };
            return dispatch_policy_string(
                policy_str,
                compute_mc,
                [&]() -> std::any { return compute_mc(std::execution::seq); },
                os
            );
        }

        template <typename T>
        constexpr std::optional<CanonicalOperand> to_canonical_operand(const T& val)
        {
            using DecayedT = std::remove_cvref_t<T>;

            if constexpr (TinyDIP::is_Image<DecayedT>::value)
            {
                using ElemT = TinyDIP::extract_image_element_t<DecayedT>;
                if constexpr (std::same_as<ElemT, double>)
                {
                    return CanonicalOperand{ val };
                }
                else if constexpr (std::is_arithmetic_v<ElemT>)
                {
                    return CanonicalOperand{ val.template cast<double>() };
                }
                else if constexpr (std::same_as<ElemT, std::complex<double>>)
                {
                    return CanonicalOperand{ val };
                }
                else if constexpr (is_std_complex_v<ElemT>)
                {
                    return CanonicalOperand{ to_complex_double_image(val) };
                }
                else if constexpr (std::same_as<ElemT, TinyDIP::RGB>)
                {
                    return CanonicalOperand{ TinyDIP::im2double(val) };
                }
                else if constexpr (std::same_as<ElemT, TinyDIP::RGB_DOUBLE> || std::same_as<ElemT, TinyDIP::HSV>)
                {
                    return CanonicalOperand{ val };
                }
                else if constexpr (TinyDIP::is_MultiChannel<ElemT>::value)
                {
                    using ChanT = std::remove_cvref_t<decltype(std::declval<ElemT>().channels[0])>;
                    if constexpr (std::same_as<ChanT, double>)
                    {
                        return CanonicalOperand{ val };
                    }
                    else if constexpr (std::is_arithmetic_v<ChanT>)
                    {
                        return CanonicalOperand{ to_double_multichannel_image(val) };
                    }
                    else if constexpr (std::same_as<ChanT, std::complex<double>>)
                    {
                        return CanonicalOperand{ val };
                    }
                    else if constexpr (is_std_complex_v<ChanT>)
                    {
                        return CanonicalOperand{ to_complex_double_multichannel_image(val) };
                    }
                }
                return std::nullopt;
            }
            else if constexpr (std::ranges::input_range<DecayedT>)
            {
                using ElemT = std::remove_cvref_t<std::ranges::range_value_t<DecayedT>>;
                if constexpr (std::is_arithmetic_v<ElemT>)
                {
                    std::vector<double> out;
                    out.reserve(static_cast<std::size_t>(std::ranges::distance(val)));
                    for (const auto& x : val)
                    {
                        out.push_back(static_cast<double>(x));
                    }
                    return CanonicalOperand{ std::move(out) };
                }
                return std::nullopt;
            }
            else if constexpr (std::is_arithmetic_v<DecayedT>)
            {
                return CanonicalOperand{ static_cast<double>(val) };
            }
            else if constexpr (is_std_complex_v<DecayedT>)
            {
                return CanonicalOperand{
                    std::complex<double>(static_cast<double>(val.real()), static_cast<double>(val.imag()))
                };
            }
            else if constexpr (requires { val.channels[0]; val.channels[1]; val.channels[2]; })
            {
                using ChanT = std::remove_cvref_t<decltype(val.channels[0])>;
                if constexpr (std::is_arithmetic_v<ChanT>)
                {
                    return CanonicalOperand{
                        Point3D{
                            std::array<double, 3>{
                                static_cast<double>(val.channels[0]),
                                static_cast<double>(val.channels[1]),
                                static_cast<double>(val.channels[2])
                            }
                        }
                    };
                }
                return std::nullopt;
            }
            else
            {
                return std::nullopt;
            }
        }

        template <std::invocable<const std::string_view, Workspace&> ImageLoaderFun>
        std::optional<CanonicalOperand> resolve_argument_to_canonical(
            const std::string_view raw_arg,
            Workspace& workspace,
            ImageLoaderFun&& image_loader_fun,
            std::string& type_desc_out)
        {
            const std::string_view clean_arg = sanitize_string_view(raw_arg);
            if (clean_arg.starts_with('$'))
            {
                const std::string_view var_name = sanitize_string_view(clean_arg.substr(1));
                std::optional<CanonicalOperand> found{};
                const bool matched_workspace = match_any_type<distance_workspace_types>(
                    [&]<typename T>() -> bool
                    {
                        if (const auto* ptr = workspace.retrieve<T>(var_name))
                        {
                            type_desc_out = std::string(get_type_name<T>());
                            found = to_canonical_operand(*ptr);
                            return true;
                        }
                        return false;
                    }
                );

                if (!matched_workspace)
                {
                    return std::nullopt;
                }
                return found;
            }

            if (clean_arg.starts_with('{') && clean_arg.ends_with('}'))
            {
                const std::string_view inner = sanitize_string_view(clean_arg.substr(1, clean_arg.size() - 2));
                std::vector<double> values;
                for (const auto part : std::views::split(inner, ','))
                {
                    const std::string_view tok = sanitize_string_view(
                        std::string_view(std::ranges::begin(part), std::ranges::end(part))
                    );
                    if (std::ranges::empty(tok))
                    {
                        return std::nullopt;
                    }
                    values.push_back(parse_arg<double>(tok));
                }
                type_desc_out = "braced_vector_literal";
                return CanonicalOperand{ std::move(values) };
            }

            double scalar_val = 0.0;
            if (try_parse_non_file_scalar(clean_arg, scalar_val))
            {
                type_desc_out = "double";
                return CanonicalOperand{ scalar_val };
            }

            std::optional<CanonicalOperand> disk_operand{};
            dispatch_data_operation<saveable_image_types>(
                clean_arg,
                workspace,
                image_loader_fun,
                [&]<typename DiskImgT>(DiskImgT&& img)
                {
                    using DecayedImgT = std::remove_cvref_t<DiskImgT>;
                    type_desc_out = std::string(get_type_name<DecayedImgT>());
                    disk_operand = to_canonical_operand(img);
                }
            );
            return disk_operand;
        }

        // Validate optional execution policy warning on scalar operands
        template <typename OStreamT>
        requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
        constexpr void validate_scalar_policy_string(const std::string_view policy_str, OStreamT& os)
        {
            if (!std::ranges::empty(policy_str))
            {
                dispatch_policy_string(
                    policy_str,
                    []<typename ExecPolicy>(ExecPolicy&&) -> std::any
                        requires std::is_execution_policy_v<std::remove_cvref_t<ExecPolicy>>
                    {
                        return std::any{};
                    },
                    []() -> std::any { return std::any{}; },
                    os
                );
            }
        }

        template <
            typename DistanceKernel,
            typename T,
            typename Complex3TermFn,
            typename Complex3FinalizeFn,
            typename OStreamT
        >
        requires (std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream> &&
                  std::is_object_v<std::remove_cvref_t<T>> &&
                  std::invocable<const Complex3TermFn&, std::complex<double>> &&
                  std::convertible_to<std::invoke_result_t<const Complex3TermFn&, std::complex<double>>, double> &&
                  std::invocable<const Complex3FinalizeFn&, double> &&
                  requires(const decltype(Point3D{}.coords)& arr, std::string_view p, OStreamT& os) {
                      { DistanceKernel::compute(arr, arr, p, os) } -> std::same_as<std::any>;
                  })
        constexpr std::any compute_scalar_or_point_distance(
            const T& a,
            const T& b,
            const std::string_view policy_str,
            OStreamT& os,
            const std::string_view cmd_name,
            const Complex3TermFn complex3_term_fn,
            const Complex3FinalizeFn complex3_finalize_fn)
        {
            using DecayedT = std::remove_cvref_t<T>;
            if constexpr (std::same_as<DecayedT, Point3D>)
            {
                return DistanceKernel::compute(a.coords, b.coords, policy_str, os);
            }
            else if constexpr (std::is_arithmetic_v<DecayedT>)
            {
                validate_scalar_policy_string(policy_str, os);
                return std::abs(static_cast<double>(a) - static_cast<double>(b));
            }
            else if constexpr (is_std_complex_v<DecayedT>)
            {
                return std::abs(complex_double_diff(a, b));
            }
            else if constexpr (requires { a.channels[0]; a.channels[1]; a.channels[2]; })
            {
                using ChanT = std::remove_cvref_t<decltype(a.channels[0])>;
                if constexpr (std::is_arithmetic_v<ChanT>)
                {
                    return DistanceKernel::compute(
                        channels_to_double_array3(a),
                        channels_to_double_array3(b),
                        policy_str,
                        os
                    );
                }
                else if constexpr (is_std_complex_v<ChanT>)
                {
                    double acc = 0.0;
                    for (std::size_t c = 0; c < 3; ++c)
                    {
                        acc += complex3_term_fn(complex_double_diff(a.channels[c], b.channels[c]));
                    }
                    return complex3_finalize_fn(acc);
                }
                else
                {
                    throw std::invalid_argument(
                        std::string("Unsupported channel scalar type for ") + std::string(cmd_name) + "."
                    );
                }
            }
            else
            {
                throw std::invalid_argument(
                    std::string("Input type [") + std::string(get_type_name<DecayedT>()) +
                    "] does not support " + std::string(cmd_name) + "."
                );
            }
        }

        template <typename DistanceKernel, typename OStreamT, typename TupleT>
        inline constexpr bool is_distance_kernel_for_tuple_v = false;

        template <typename DistanceKernel, typename OStreamT, typename... Ts>
        inline constexpr bool is_distance_kernel_for_tuple_v<DistanceKernel, OStreamT, std::tuple<Ts...>> =
            (sizeof...(Ts) > 0) &&
            ((requires(const Ts& v, std::string_view p, OStreamT& os) {
                { DistanceKernel::compute(v, v, p, os) } -> std::same_as<std::any>;
            }) && ...);

        template <typename DistanceKernel, typename OStreamT, typename VariantT>
        inline constexpr bool is_distance_kernel_for_variant_v = false;

        template <typename DistanceKernel, typename OStreamT, typename... AltTs>
        inline constexpr bool is_distance_kernel_for_variant_v<DistanceKernel, OStreamT, std::variant<AltTs...>> =
            (sizeof...(AltTs) > 0) &&
            ((requires(const AltTs& v, std::string_view p, OStreamT& os) {
                { DistanceKernel::compute(v, v, p, os) } -> std::same_as<std::any>;
            }) && ...);

        template <
            typename DistanceKernel,
            typename WorkspaceTypes = distance_workspace_types,
            string_token_range RangeT = std::span<const std::string_view>,
            typename ImageLoaderFun = MetaImageIO::Loader,
            typename OStreamT = std::ostream
        >
        requires(TinyDIP::is_tuple<WorkspaceTypes>::value &&
                 std::invocable<ImageLoaderFun, const std::string_view, Workspace&> &&
                 std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream> &&
                 is_distance_kernel_for_tuple_v<DistanceKernel, OStreamT, WorkspaceTypes> &&
                 is_distance_kernel_for_variant_v<DistanceKernel, OStreamT, CanonicalOperand>)
        constexpr void execute_distance_command(
            Workspace& workspace,
            const RangeT& args,
            const std::string_view cmd_name,
            const std::string_view display_title,
            const std::string_view banner_noun,
            const std::string_view range_mismatch_msg,
            OStreamT& os = std::cout,
            ImageLoaderFun&& image_loader_fun = ImageLoaderFun{})
        {
            const std::string_view policy_str = extract_policy_string(args);
            const auto filtered_args = merge_braced_args(args);

            if (std::ranges::size(filtered_args) < 2)
            {
                print_command_usage(os, cmd_name);
                return;
            }

            const std::string_view input1_arg = filtered_args[0];
            const std::string_view input2_arg = filtered_args[1];
            const std::string_view output_arg =
                std::ranges::size(filtered_args) > 2 ? std::string_view(filtered_args[2]) : std::string_view{};

            print_policy_banner(
                os,
                std::string("Calculating ") + std::string(banner_noun) + " between " + std::string(input1_arg) + " and " + std::string(input2_arg),
                policy_str
            );

            try
            {
                if (input1_arg.starts_with('$') && input2_arg.starts_with('$'))
                {
                    const std::string_view var1 = sanitize_string_view(input1_arg.substr(1));
                    const std::string_view var2 = sanitize_string_view(input2_arg.substr(1));

                    if (!workspace.retrieve_any(var1).has_value())
                    {
                        os << "Error: Memory variable not found or unsupported type for input1: " << input1_arg << "\n";
                        return;
                    }
                    if (!workspace.retrieve_any(var2).has_value())
                    {
                        os << "Error: Memory variable not found or unsupported type for input2: " << input2_arg << "\n";
                        return;
                    }

                    bool same_type_handled = false;
                    std::any same_type_result{};

                    match_any_type<WorkspaceTypes>(
                        [&]<typename T>() -> bool
                        {
                            if (const auto* p1 = workspace.retrieve<T>(var1))
                            {
                                if (const auto* p2 = workspace.retrieve<T>(var2))
                                {
                                    same_type_result = DistanceKernel::compute(*p1, *p2, policy_str, os);
                                    same_type_handled = true;
                                }
                                return true;
                            }
                            return false;
                        }
                    );

                    if (same_type_handled)
                    {
                        store_or_print_scalar_any(same_type_result, output_arg, display_title, display_title, workspace, os);
                        return;
                    }
                }

                std::string type1_desc;
                std::string type2_desc;

                auto canon1_opt = resolve_argument_to_canonical(input1_arg, workspace, image_loader_fun, type1_desc);
                if (!canon1_opt.has_value())
                {
                    os << "Error: Memory variable not found or unsupported type for input1: " << input1_arg << "\n";
                    return;
                }

                auto canon2_opt = resolve_argument_to_canonical(input2_arg, workspace, image_loader_fun, type2_desc);
                if (!canon2_opt.has_value())
                {
                    os << "Error: Memory variable not found or unsupported type for input2: " << input2_arg << "\n";
                    return;
                }

                std::any result = std::visit(
                    [&]<typename A, typename B>(const A& op1, const B& op2) -> std::any
                    {
                        if constexpr (std::same_as<A, B>)
                        {
                            return DistanceKernel::compute(op1, op2, policy_str, os);
                        }
                        else if constexpr ((std::same_as<A, Point3D> && std::same_as<B, std::vector<double>>) ||
                                           (std::same_as<A, std::vector<double>> && std::same_as<B, Point3D>))
                        {
                            const auto& pt = [&]() -> const Point3D& { if constexpr (std::same_as<A, Point3D>) return op1; else return op2; }();
                            const auto& vec = [&]() -> const std::vector<double>& { if constexpr (std::same_as<A, std::vector<double>>) return op1; else return op2; }();
                            if (vec.size() == 3)
                            {
                                const std::array<double, 3> vec_arr{ vec[0], vec[1], vec[2] };
                                return DistanceKernel::compute(pt.coords, vec_arr, policy_str, os);
                            }
                            throw std::runtime_error(std::string(range_mismatch_msg));
                        }
                        else if constexpr ((std::same_as<A, double> && std::same_as<B, std::complex<double>>) ||
                                           (std::same_as<A, std::complex<double>> && std::same_as<B, double>))
                        {
                            const auto c1 = std::complex<double>(op1);
                            const auto c2 = std::complex<double>(op2);
                            return DistanceKernel::compute(c1, c2, policy_str, os);
                        }
                        else if constexpr ((std::same_as<A, TinyDIP::Image<double>> && std::same_as<B, TinyDIP::Image<std::complex<double>>>) ||
                                           (std::same_as<A, TinyDIP::Image<std::complex<double>>> && std::same_as<B, TinyDIP::Image<double>>))
                        {
                            if constexpr (std::same_as<A, TinyDIP::Image<double>>)
                            {
                                return DistanceKernel::compute(TinyDIP::to_complex(op1), op2, policy_str, os);
                            }
                            else
                            {
                                return DistanceKernel::compute(op1, TinyDIP::to_complex(op2), policy_str, os);
                            }
                        }
                        else
                        {
                            throw std::invalid_argument(
                                std::string("Input types [") + type1_desc + "] and [" + type2_desc +
                                "] do not support " + std::string(cmd_name) + "."
                            );
                        }
                    },
                    *canon1_opt,
                    *canon2_opt
                );

                store_or_print_scalar_any(result, output_arg, display_title, display_title, workspace, os);
            }
            catch (const std::exception& e)
            {
                os << "Error calculating " << cmd_name << ": " << e.what() << '\n';
            }
        }
    }
}

#endif // TINYDIP_PLUGIN_DISTANCE_COMMON_H
