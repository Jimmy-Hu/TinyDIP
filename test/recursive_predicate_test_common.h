/* Developed by Jimmy Hu */

#ifndef TINYDIP_RECURSIVE_PREDICATE_TEST_COMMON_H
#define TINYDIP_RECURSIVE_PREDICATE_TEST_COMMON_H

#include <array>
#include <cstddef>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <memory_resource>
#include <string>
#include <vector>
#include "../basic_functions.h"
#include "test_assert.h"

namespace TinyDIP::test_predicate
{
    template <std::size_t dim, bool ExpectMatchTrue, template <std::size_t> class Invoker>
    inline void run_uniform_string_predicate_suite()
    {
        constexpr bool expect_hit = ExpectMatchTrue;
        constexpr bool expect_miss = !ExpectMatchTrue;

        const auto test_vector_string = TinyDIP::n_dim_container_generator<dim, std::string, std::vector>("1", 3);
        M_Assert(Invoker<dim>::eval(test_vector_string, [](const auto& i) { return i == "1"; }) == expect_hit,
                 "Uniform n-dim string hit check failed.");
        M_Assert(Invoker<dim>::eval(test_vector_string, [](const auto& i) { return i == "2"; }) == expect_miss,
                 "Uniform n-dim string miss check failed.");

        const auto plus_one_proj = [](const auto& element) { return std::to_string(std::stoi(element) + 1); };
        M_Assert(Invoker<dim>::eval(test_vector_string, [](const auto& i) { return i == "1"; }, plus_one_proj) == expect_miss,
                 "Projected string miss check failed.");
        M_Assert(Invoker<dim>::eval(test_vector_string, [](const auto& i) { return i == "2"; }, plus_one_proj) == expect_hit,
                 "Projected string hit check failed.");

        const std::array<std::string, 3> word_array1 = { "foo", "foo", "foo" };
        M_Assert(Invoker<1>::eval(word_array1, [](const auto& i) { return i == "foo"; }) == expect_hit,
                 "std::array<std::string> hit check failed.");
        M_Assert(Invoker<1>::eval(word_array1, [](const auto& i) { return i == "bar"; }) == expect_miss,
                 "std::array<std::string> miss check failed.");

        const std::vector<std::wstring> wstring_vector1(4, std::to_wstring(1));
        M_Assert(Invoker<1>::eval(wstring_vector1, [](const auto& i) { return i == std::to_wstring(1); }) == expect_hit,
                 "std::wstring hit check failed.");
        M_Assert(Invoker<1>::eval(wstring_vector1, [](const auto& i) { return i == std::to_wstring(2); }) == expect_miss,
                 "std::wstring miss check failed.");

        const std::vector<std::u8string> u8string_vector1(4, u8"\u20AC2.00");
        M_Assert(Invoker<1>::eval(u8string_vector1, [](const auto& i) { return i == u8"\u20AC2.00"; }) == expect_hit,
                 "std::u8string hit check failed.");
        M_Assert(Invoker<1>::eval(u8string_vector1, [](const auto& i) { return i == u8"\u20AC1.00"; }) == expect_miss,
                 "std::u8string miss check failed.");

        const std::vector<std::pmr::string> pmr_string_vector1(3, std::pmr::string("123"));
        M_Assert(Invoker<1>::eval(pmr_string_vector1, [](const auto& i) { return i == "123"; }) == expect_hit,
                 "std::pmr::string hit check failed.");
        M_Assert(Invoker<1>::eval(pmr_string_vector1, [](const auto& i) { return i == "456"; }) == expect_miss,
                 "std::pmr::string miss check failed.");
    }
} // namespace TinyDIP::test_predicate

#endif // TINYDIP_RECURSIVE_PREDICATE_TEST_COMMON_H
