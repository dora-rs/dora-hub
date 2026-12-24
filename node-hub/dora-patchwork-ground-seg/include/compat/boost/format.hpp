// Boost 兼容层：boost::format 的最小实现（只支持核心用到的 %[flags][width][.prec] 转换）。
//
// Patchwork++ 核心只在启动/调参打印里用 boost::format（printf 风格占位符 + % 链式追加），
// 本机没有 Boost 二进制包，这里按同样的调用形式实现，输出与 boost::format 一致。
// 不是 Boost 的替代品：真实 Boost 可以从 include 路径里移除本目录后使用。
#pragma once

#include <cctype>
#include <cstdio>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace boost {

class format {
public:
    explicit format(const std::string& text) : text_(text) {}
    explicit format(const char* text) : text_(text) {}

    template <typename T>
    format& operator%(const T& value) {
        args_.push_back(Arg::from(value));
        return *this;
    }

    std::string str() const {
        std::string output;
        std::size_t arg_index = 0;
        for (std::size_t i = 0; i < text_.size();) {
            if (text_[i] != '%') {
                output.push_back(text_[i]);
                ++i;
                continue;
            }
            if (i + 1 < text_.size() && text_[i + 1] == '%') {
                output.push_back('%');
                i += 2;
                continue;
            }

            // 收集 "%[flags][width][.precision]"
            std::string spec = "%";
            std::size_t j = i + 1;
            while (j < text_.size() && !std::isalpha(static_cast<unsigned char>(text_[j]))) {
                spec.push_back(text_[j]);
                ++j;
            }
            if (j >= text_.size()) {
                output += spec;
                break;
            }
            const char conversion = text_[j];

            if (arg_index >= args_.size()) {
                output += spec + conversion;
                i = j + 1;
                continue;
            }
            output += render(spec, conversion, args_[arg_index]);
            ++arg_index;
            i = j + 1;
        }
        return output;
    }

    friend std::ostream& operator<<(std::ostream& stream, const format& value) {
        return stream << value.str();
    }

private:
    struct Arg {
        enum class Kind { kInteger, kFloating, kText };
        Kind kind = Kind::kInteger;
        long long integer = 0;
        double floating = 0.0;
        std::string text;

        static Arg from(bool value) {
            Arg arg;
            arg.integer = value ? 1 : 0;
            return arg;
        }
        static Arg from(char value) {
            Arg arg;
            arg.integer = value;
            return arg;
        }
        template <typename T,
                  typename std::enable_if<std::is_integral<T>::value && !std::is_same<T, bool>::value,
                                          int>::type = 0>
        static Arg from(T value) {
            Arg arg;
            arg.integer = static_cast<long long>(value);
            return arg;
        }
        template <typename T, typename std::enable_if<std::is_floating_point<T>::value, int>::type = 0>
        static Arg from(T value) {
            Arg arg;
            arg.kind = Kind::kFloating;
            arg.floating = static_cast<double>(value);
            return arg;
        }
        static Arg from(const std::string& value) {
            Arg arg;
            arg.kind = Kind::kText;
            arg.text = value;
            return arg;
        }
        static Arg from(const char* value) {
            Arg arg;
            arg.kind = Kind::kText;
            arg.text = value == nullptr ? std::string() : std::string(value);
            return arg;
        }
    };

    static std::string replaceConversion(const std::string& spec, const char* conversion) {
        return spec + conversion;
    }

    static std::string render(const std::string& spec, char conversion, const Arg& arg) {
        char buffer[256] = {0};
        switch (arg.kind) {
            case Arg::Kind::kInteger: {
                // 整数统一走 long long，宽度/标志沿用原 spec。
                const std::string integer_spec = replaceConversion(spec, "lld");
                std::snprintf(buffer, sizeof(buffer), integer_spec.c_str(), arg.integer);
                return std::string(buffer);
            }
            case Arg::Kind::kFloating: {
                const std::string floating_spec =
                    replaceConversion(spec, conversion == 'e' || conversion == 'E' ||
                                                     conversion == 'g' || conversion == 'G'
                                                 ? std::string(1, conversion).c_str()
                                                 : "f");
                std::snprintf(buffer, sizeof(buffer), floating_spec.c_str(), arg.floating);
                return std::string(buffer);
            }
            case Arg::Kind::kText: {
                const std::string text_spec = replaceConversion(spec, "s");
                std::snprintf(buffer, sizeof(buffer), text_spec.c_str(), arg.text.c_str());
                return std::string(buffer);
            }
        }
        return std::string();
    }

    std::string text_;
    std::vector<Arg> args_;
};

}  // namespace boost
