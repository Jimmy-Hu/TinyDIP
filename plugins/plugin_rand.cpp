/* Developed by Jimmy Hu */
/* Isolated Compilation Unit for rand command */

#include "plugin_api.h"

namespace handlers
{
    //  RandomGenerator template struct implementation
    template <typename Urbg, typename Dist>
    requires (std::uniform_random_bit_generator<std::remove_reference_t<Urbg>> &&
              std::invocable<Dist&, Urbg&>)
    struct RandomGenerator
    {
        Urbg& urbg_;
        Dist& dist_;

        constexpr auto operator()()
        {
            return dist_(urbg_);
        }
    };

    //  rand_generator template function implementation
    template <
        string_token_range RangeT = std::span<const std::string_view>,
        std::invocable<const std::string_view, Workspace&, TinyDIP::Image<double>&&> ImageSaverFun = MetaImageIO::Saver,
        typename OStreamT = std::ostream
    >
    requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
    constexpr void rand_generator(
        Workspace& workspace,
        const RangeT& args,
        OStreamT& os = std::cout,
        ImageSaverFun&& image_saver_fun = ImageSaverFun{})
    {
        auto dispatch_generation = [&]
        (std::uniform_random_bit_generator auto&& urbg, const std::string_view out_path, std::span<const std::size_t> sz)
        {
            std::uniform_real_distribution<double> dist{};
            using UrbgType = std::remove_cvref_t<decltype(urbg)>;
            using DistType = decltype(dist);

            RandomGenerator<UrbgType, DistType> gen{urbg, dist};
            auto output_img = TinyDIP::generate(gen, sz);

            image_saver_fun(out_path, workspace, std::move(output_img));
            os << "Saved to " << out_path << "\n";
        };

        auto make_urbg_entry = [&]<typename UrbgT>(std::type_identity<UrbgT>)
        {
            return [&](const std::string_view out_path, std::span<const std::size_t> sz)
            {
                dispatch_generation(UrbgT{std::random_device{}()}, out_path, sz);
            };
        };

        std::map<std::string_view, std::function<void(const std::string_view, std::span<const std::size_t>)>> urbg_mapping = {
            {"knuth_b",       make_urbg_entry(std::type_identity<std::knuth_b>{})},
            {"minstd_rand",   make_urbg_entry(std::type_identity<std::minstd_rand>{})},
            {"minstd_rand0",  make_urbg_entry(std::type_identity<std::minstd_rand0>{})},
            {"mt19937",       make_urbg_entry(std::type_identity<std::mt19937>{})},
            {"mt19937_64",    make_urbg_entry(std::type_identity<std::mt19937_64>{})},
            {"ranlux24",      make_urbg_entry(std::type_identity<std::ranlux24>{})},
            {"ranlux24_base", make_urbg_entry(std::type_identity<std::ranlux24_base>{})},
            {"ranlux48",      make_urbg_entry(std::type_identity<std::ranlux48>{})},
            {"ranlux48_base", make_urbg_entry(std::type_identity<std::ranlux48_base>{})}
        };

        auto print_available_urbgs = [&]()
        {
            os << "Available URBGs: ";
            for (auto it = std::ranges::begin(urbg_mapping); it != std::ranges::end(urbg_mapping); ++it)
            {
                os << it->first;
                if (std::next(it) != std::ranges::end(urbg_mapping))
                {
                    os << ", ";
                }
            }
            os << '\n';
        };

        auto it_arg = std::ranges::begin(args);
        const auto end_arg = std::ranges::end(args);
        if (it_arg == end_arg)
        {
            print_command_usage(os, "rand");
            print_available_urbgs();
            return;
        }
        const std::string_view urbg_type(*it_arg);
        ++it_arg;
        if (it_arg == end_arg)
        {
            print_command_usage(os, "rand");
            print_available_urbgs();
            return;
        }
        const std::string_view output_arg(*it_arg);
        ++it_arg;
        if (it_arg == end_arg)
        {
            print_command_usage(os, "rand");
            print_available_urbgs();
            return;
        }

        std::vector<std::size_t> sizes;
        if constexpr (std::ranges::sized_range<RangeT>)
        {
            sizes.reserve(std::ranges::size(args) - 2);
        }
        for (; it_arg != end_arg; ++it_arg)
        {
            sizes.emplace_back(parse_arg<std::size_t>(std::string_view(*it_arg)));
        }

        os << "Generating random image with dimensions: ";
        for (const auto& size : sizes)
        {
            os << size << " ";
        }
        os << "using URBG '" << urbg_type << "'...\n";

        if (auto it = urbg_mapping.find(urbg_type); it != std::ranges::end(urbg_mapping))
        {
            it->second(output_arg, sizes);
        }
        else
        {
            os << "Error: Unknown URBG type '" << urbg_type << "'.\n";
            print_available_urbgs();
        }
    }
}

extern "C" TINYDIP_PLUGIN_EXPORT void register_plugin_commands(CommandRegistry& registry)
{
    register_plugin_command(
        registry,
        "rand",
        "Generate random multi-dimensional image with specified URBG.",
        GeneratorSchema,
        [](Workspace& workspace, std::span<const std::string_view> args, std::ostream& os)
        {
            handlers::rand_generator(workspace, args, os);
        }
    );
}
