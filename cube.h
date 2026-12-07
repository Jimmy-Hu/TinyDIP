/* Developed by Jimmy Hu */

#ifndef VolumetricImage_H
#define VolumetricImage_H

#include <concepts>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#include "basic_functions.h"
#include "image.h"

namespace TinyDIP
{
    //  VolumetricImage class implementation (Reusing 3D Image<ElementT> storage & operations)
    template <typename ElementT>
    class VolumetricImage
    {
    public:
        constexpr VolumetricImage() : volume_(std::size_t{ 0 }, std::size_t{ 0 }, std::size_t{ 0 }) {}

        constexpr explicit VolumetricImage(Image<ElementT>&& img) : volume_(std::move(img))
        {
            if (volume_.getDimensionality() != 3)
            {
                throw std::runtime_error("VolumetricImage requires a 3D Image!");
            }
        }

        constexpr VolumetricImage(const std::size_t newWidth, const std::size_t newHeight, const std::size_t newDepth)
            : volume_(newWidth, newHeight, newDepth)
        {
        }

        constexpr VolumetricImage(const std::size_t newWidth, const std::size_t newHeight, const std::size_t newDepth, const ElementT& initVal)
            : volume_(newWidth, newHeight, newDepth)
        {
            volume_.setAllValue(initVal);
        }

        constexpr VolumetricImage(const int newWidth, const int newHeight, const int newDepth, const ElementT initVal)
            : VolumetricImage(
                  static_cast<std::size_t>(newWidth),
                  static_cast<std::size_t>(newHeight),
                  static_cast<std::size_t>(newDepth),
                  initVal)
        {
        }

        constexpr VolumetricImage(const std::vector<ElementT>& input, const std::size_t newWidth, const std::size_t newHeight, const std::size_t newDepth)
            : volume_(input, newWidth, newHeight, newDepth)
        {
        }

        constexpr VolumetricImage(std::vector<ElementT>&& input, const std::size_t newWidth, const std::size_t newHeight, const std::size_t newDepth)
            : volume_(std::move(input), newWidth, newHeight, newDepth)
        {
        }

        constexpr VolumetricImage(const std::vector<Image<ElementT>>& input)
        {
            if (input.empty())
            {
                volume_ = Image<ElementT>(std::size_t{ 0 }, std::size_t{ 0 }, std::size_t{ 0 });
                return;
            }
            const std::size_t w = input[0].getWidth();
            const std::size_t h = input[0].getHeight();
            const std::size_t d = input.size();
            volume_ = Image<ElementT>(w, h, d);
            auto& dst = volume_.getImageData();
            const std::size_t plane_size = w * h;
            for (std::size_t z = 0; z < d; ++z)
            {
                const auto& slice_data = input[z].getImageData();
                std::copy_n(
                    std::ranges::cbegin(slice_data),
                    plane_size,
                    std::ranges::begin(dst) + static_cast<std::ptrdiff_t>(z * plane_size)
                );
            }
        }

        constexpr decltype(auto) at(const std::size_t x, const std::size_t y, const std::size_t z)
        {
            return volume_.at(x, y, z);
        }

        constexpr decltype(auto) at(const std::size_t x, const std::size_t y, const std::size_t z) const
        {
            return volume_.at(x, y, z);
        }

        [[nodiscard]] constexpr std::size_t getWidth() const noexcept { return volume_.getSize(0); }
        [[nodiscard]] constexpr std::size_t getHeight() const noexcept { return volume_.getSize(1); }
        [[nodiscard]] constexpr std::size_t getDepth() const noexcept { return volume_.getSize(2); }

        [[nodiscard]] constexpr std::size_t getSizeX() const noexcept { return getWidth(); }
        [[nodiscard]] constexpr std::size_t getSizeY() const noexcept { return getHeight(); }
        [[nodiscard]] constexpr std::size_t getSizeZ() const noexcept { return getDepth(); }

        [[nodiscard]] constexpr std::vector<ElementT> const& getData() const noexcept { return volume_.getImageData(); }
        [[nodiscard]] constexpr std::vector<ElementT>& getData() noexcept { return volume_.getImageData(); }
        [[nodiscard]] constexpr const Image<ElementT>& asImage() const noexcept { return volume_; }

        template<typename OStreamT = std::ostream>
        requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
        void print(std::string_view separator = "\t", OStreamT& os = std::cout) const
        {
            volume_.print(separator, os);
        }

        template<typename OStreamT = std::ostream>
        requires(std::derived_from<std::remove_cvref_t<OStreamT>, std::ostream>)
        friend std::ostream& operator<<(OStreamT& os, const VolumetricImage<ElementT>& rhs)
        {
            rhs.print("\t", os);
            return os;
        }

        constexpr VolumetricImage<ElementT>& operator+=(const VolumetricImage<ElementT>& rhs)
        {
            check_size_same(rhs, *this);
            volume_ += rhs.volume_;
            return *this;
        }

        constexpr VolumetricImage<ElementT>& operator-=(const VolumetricImage<ElementT>& rhs)
        {
            check_size_same(rhs, *this);
            volume_ -= rhs.volume_;
            return *this;
        }

        constexpr VolumetricImage<ElementT>& operator*=(const VolumetricImage<ElementT>& rhs)
        {
            check_size_same(rhs, *this);
            volume_ *= rhs.volume_;
            return *this;
        }

        constexpr VolumetricImage<ElementT>& operator/=(const VolumetricImage<ElementT>& rhs)
        {
            check_size_same(rhs, *this);
            volume_ /= rhs.volume_;
            return *this;
        }

        friend constexpr bool operator==(VolumetricImage<ElementT> const&, VolumetricImage<ElementT> const&) = default;
        friend constexpr bool operator!=(VolumetricImage<ElementT> const&, VolumetricImage<ElementT> const&) = default;

        friend constexpr VolumetricImage<ElementT> operator+(VolumetricImage<ElementT> input1, const VolumetricImage<ElementT>& input2)
        {
            return input1 += input2;
        }

        friend constexpr VolumetricImage<ElementT> operator-(VolumetricImage<ElementT> input1, const VolumetricImage<ElementT>& input2)
        {
            return input1 -= input2;
        }

        friend constexpr VolumetricImage<ElementT> operator*(VolumetricImage<ElementT> input1, const ElementT input2)
        {
            return multiplies(input1, input2);
        }

        friend constexpr VolumetricImage<ElementT> operator*(const ElementT input1, VolumetricImage<ElementT> input2)
        {
            return multiplies(input2, input1);
        }

    private:
        Image<ElementT> volume_;
    };
    template <typename T>
    struct is_VolumetricImage : std::false_type {};

    template <typename ElementT>
    struct is_VolumetricImage<VolumetricImage<ElementT>> : std::true_type {};

    template <typename T>
    inline constexpr bool is_VolumetricImage_v = is_VolumetricImage<std::remove_cvref_t<T>>::value;
}

#endif
