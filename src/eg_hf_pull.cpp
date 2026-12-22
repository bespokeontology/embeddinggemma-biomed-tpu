// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Hugging Face Hub HTTP Range streamer into /dev/shm (zero HF cache, zero Python).
//
// Target repository : kapitoshkina-ai/EmbeddingGemma-Biomed-WHT128-HLUT4 (HAI-DEF weights)
// Build location    : bin_net/eg_hf_pull (network helper; offline CLIs stay in bin/)
//
// Design contracts
//   * Forces HF_HUB_DISABLE_TELEMETRY=1 (and reports the effective value in the receipt).
//   * Never reads, writes, or creates ~/.cache/huggingface or HF_HOME. Every byte lands directly
//     in --shm-dir (default /dev/shm/embeddinggemma_biomed), bypassing the /content 28 MiB/s
//     Colab throttle. hf_cache_dir_created is measured before/after and must be false.
//   * Streams files with HTTP byte ranges. Transport is the `curl` binary via popen() only
//     (no libcurl linkage, no OpenSSL, no Python). The optional HF_TOKEN is passed to curl
//     through a mode-0600 temporary config file, never through argv.
//   * Prints a JSON receipt with bytes, ranges, sha256, hf_cache_dir_created and
//     hf_hub_disable_telemetry, plus per-file hashes and size checks.
//   * --dry-run prints the plan without performing any network I/O.
//
// Usage:
//   bin_net/eg_hf_pull --shm-dir /dev/shm/embeddinggemma_biomed --receipt /dev/shm/embeddinggemma_biomed/hf_pull_receipt.json
//   bin_net/eg_hf_pull --dry-run

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Standalone SHA-256 (FIPS 180-4). No OpenSSL, no external library.
// ---------------------------------------------------------------------------
class Sha256 {
public:
    static constexpr size_t kDigestBytes = 32;
    Sha256() { reset(); }

    void reset() {
        h_[0] = 0x6A09E667u; h_[1] = 0xBB67AE85u; h_[2] = 0x3C6EF372u; h_[3] = 0xA54FF53Au;
        h_[4] = 0x510E527Fu; h_[5] = 0x9B05688Cu; h_[6] = 0x1F83D9ABu; h_[7] = 0x5BE0CD19u;
        buf_len_ = 0;
        total_ = 0;
    }

    void update(const void* data, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_ += uint64_t(len);
        if (buf_len_ != 0) {
            const size_t need = 64u - buf_len_;
            const size_t take = (len < need) ? len : need;
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64u) { block(buf_); buf_len_ = 0; }
        }
        while (len >= 64u) { block(p); p += 64u; len -= 64u; }
        if (len != 0) { std::memcpy(buf_, p, len); buf_len_ = len; }
    }

    void finish(uint8_t out[kDigestBytes]) {
        const uint64_t bit_len = total_ * 8u;
        const uint8_t pad = 0x80u;
        update(&pad, 1);
        const uint8_t zero = 0x00u;
        while (buf_len_ != 56u) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[size_t(i)] = uint8_t(bit_len >> (56 - 8 * i));
        update(len_be, 8);
        for (int i = 0; i < 8; ++i) {
            out[size_t(4 * i + 0)] = uint8_t(h_[size_t(i)] >> 24);
            out[size_t(4 * i + 1)] = uint8_t(h_[size_t(i)] >> 16);
            out[size_t(4 * i + 2)] = uint8_t(h_[size_t(i)] >> 8);
            out[size_t(4 * i + 3)] = uint8_t(h_[size_t(i)]);
        }
    }

    static std::string hex(const uint8_t digest[kDigestBytes]) {
        static const char* kHex = "0123456789abcdef";
        std::string out;
        out.reserve(2 * kDigestBytes);
        for (size_t i = 0; i < kDigestBytes; ++i) {
            out.push_back(kHex[size_t(digest[i] >> 4)]);
            out.push_back(kHex[size_t(digest[i] & 0x0Fu)]);
        }
        return out;
    }

    static std::string hex_file(const std::string& path, bool* ok) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) { if (ok) *ok = false; return std::string(); }
        Sha256 s;
        std::vector<char> buf(1u << 20);
        while (ifs) {
            ifs.read(buf.data(), static_cast<std::streamsize>(buf.size()));
            const std::streamsize n = ifs.gcount();
            if (n > 0) s.update(buf.data(), size_t(n));
        }
        uint8_t d[kDigestBytes];
        s.finish(d);
        if (ok) *ok = true;
        return hex(d);
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void block(const uint8_t* p) {
        static const uint32_t kK[64] = {
            0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u, 0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
            0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u, 0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
            0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu, 0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
            0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u, 0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
            0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u, 0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
            0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u, 0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
            0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u, 0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
            0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u, 0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[size_t(i)] = (uint32_t(p[size_t(4 * i)]) << 24) | (uint32_t(p[size_t(4 * i + 1)]) << 16) |
                           (uint32_t(p[size_t(4 * i + 2)]) << 8) | uint32_t(p[size_t(4 * i + 3)]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[size_t(i - 15)], 7) ^ rotr(w[size_t(i - 15)], 18) ^ (w[size_t(i - 15)] >> 3);
            const uint32_t s1 = rotr(w[size_t(i - 2)], 17) ^ rotr(w[size_t(i - 2)], 19) ^ (w[size_t(i - 2)] >> 10);
            w[size_t(i)] = w[size_t(i - 16)] + s0 + w[size_t(i - 7)] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + S1 + ch + kK[size_t(i)] + w[size_t(i)];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + mj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    uint32_t h_[8];
    uint8_t buf_[64];
    size_t buf_len_ = 0;
    uint64_t total_ = 0;
};

// ---------------------------------------------------------------------------
// Small utilities
// ---------------------------------------------------------------------------
std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(static_cast<unsigned char>(c)));
                    o += buf;
                } else {
                    o.push_back(c);
                }
        }
    }
    return o;
}

std::string shell_quote(const std::string& s) {
    std::string o = "'";
    for (char c : s) {
        if (c == '\'') o += "'\\''";
        else o.push_back(c);
    }
    o.push_back('\'');
    return o;
}

std::string url_encode_path(const std::string& in) {
    static const char* kHex = "0123456789ABCDEF";
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        const bool safe = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                          c == '/' || c == '.' || c == '_' || c == '-' || c == '~';
        if (safe) {
            out.push_back(char(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[size_t(c >> 4)]);
            out.push_back(kHex[size_t(c & 0x0Fu)]);
        }
    }
    return out;
}

bool path_exists(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0;
}

bool ensure_dir(const std::string& path) {
    if (path.empty()) return true;
    if (path_exists(path)) {
        struct stat st {};
        return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
    }
    size_t slash = path.find_last_of('/');
    if (slash != std::string::npos && slash > 0) {
        if (!ensure_dir(path.substr(0, slash))) return false;
    }
    if (::mkdir(path.c_str(), 0700) != 0 && errno != EEXIST) return false;
    return true;
}

bool ensure_parent_dir(const std::string& file_path) {
    const size_t slash = file_path.find_last_of('/');
    if (slash == std::string::npos || slash == 0) return true;
    return ensure_dir(file_path.substr(0, slash));
}

// ---------------------------------------------------------------------------
// curl transport (curl binary via popen, no libcurl linkage)
// ---------------------------------------------------------------------------
class CurlAuthConfig {
public:
    CurlAuthConfig() = default;
    ~CurlAuthConfig() { cleanup(); }
    CurlAuthConfig(const CurlAuthConfig&) = delete;
    CurlAuthConfig& operator=(const CurlAuthConfig&) = delete;

    // Writes a mode-0600 curl config containing the Authorization header (if any).
    bool init(const std::string& token, std::string* err) {
        if (token.empty()) return true;
        if (token.find('"') != std::string::npos || token.find('\n') != std::string::npos ||
            token.find('\r') != std::string::npos) {
            if (err) *err = "HF_TOKEN contains forbidden quote or newline characters";
            return false;
        }
        char tmpl[] = "/dev/shm/eg_hf_pull_XXXXXX";
        const int fd = ::mkstemp(tmpl);
        if (fd < 0) {
            if (err) *err = "cannot create private curl config in /dev/shm";
            return false;
        }
        path_ = tmpl;
        (void)::fchmod(fd, 0600);
        const std::string body = "header = \"Authorization: Bearer " + token + "\"\n";
        size_t off = 0;
        while (off < body.size()) {
            const ssize_t n = ::write(fd, body.data() + off, body.size() - off);
            if (n <= 0) { ::close(fd); cleanup(); if (err) *err = "cannot write curl config"; return false; }
            off += size_t(n);
        }
        ::close(fd);
        return true;
    }

    const std::string& path() const noexcept { return path_; }
    void cleanup() {
        if (!path_.empty()) {
            ::unlink(path_.c_str());
            path_.clear();
        }
    }

private:
    std::string path_;
};

struct CurlRunner {
    std::string curl_bin = "curl";
    std::string auth_cfg;

    std::string auth_args() const {
        return auth_cfg.empty() ? std::string() : (" -K " + shell_quote(auth_cfg));
    }

    // Returns -1 on failure; otherwise parses the last Content-Length header from a HEAD response.
    int64_t head_size(const std::string& url, std::string* err) const {
        const std::string cmd = shell_quote(curl_bin) +
                                " -fsSLI --http2 --connect-timeout 20 --max-time 60" + auth_args() + " " +
                                shell_quote(url);
        FILE* fp = ::popen(cmd.c_str(), "r");
        if (fp == nullptr) { if (err) *err = "popen failed for curl HEAD"; return -1; }
        std::string acc;
        char buf[8192];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) acc.append(buf, n);
        const int rc = ::pclose(fp);
        if (rc != 0) { if (err) *err = "curl HEAD failed (rc=" + std::to_string(rc) + ")"; return -1; }
        int64_t size = -1;
        std::istringstream iss(acc);
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::string low = line;
            for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            const std::string key = "content-length:";
            if (low.rfind(key, 0) == 0) {
                std::string val = line.substr(key.size());
                size_t a = 0;
                while (a < val.size() && (val[a] == ' ' || val[a] == '\t')) ++a;
                size_t b = val.size();
                while (b > a && (val[b - 1] == ' ' || val[b - 1] == '\t')) --b;
                const std::string digits = val.substr(a, b - a);
                if (!digits.empty() && digits.find_first_not_of("0123456789") == std::string::npos) {
                    try {
                        const long long v = std::stoll(digits);
                        if (v >= 0) size = static_cast<int64_t>(v);
                    } catch (...) {
                        // Ignore unparsable duplicate header.
                    }
                }
            }
        }
        if (size < 0) { if (err) *err = "Content-Length header missing"; return -1; }
        return size;
    }

    // Fetches inclusive byte range [start, end] into exactly (end-start+1) bytes.
    bool range_get(const std::string& url, uint64_t start, uint64_t end, uint8_t* out,
                   std::string* err) const {
        const size_t expect = static_cast<size_t>(end - start + 1);
        const std::string range = std::to_string(start) + "-" + std::to_string(end);
        const std::string cmd = shell_quote(curl_bin) +
                                " -fsSL --http2 --retry 2 --retry-delay 1 --connect-timeout 20 --max-time 300" +
                                auth_args() + " -r " + shell_quote(range) + " " + shell_quote(url);
        FILE* fp = ::popen(cmd.c_str(), "r");
        if (fp == nullptr) { if (err) *err = "popen failed for curl range"; return false; }
        size_t got = 0;
        while (got < expect) {
            const size_t n = std::fread(out + got, 1, expect - got, fp);
            if (n == 0) break;
            got += n;
        }
        char extra = 0;
        const size_t extra_n = std::fread(&extra, 1, 1, fp);
        const int rc = ::pclose(fp);
        if (rc != 0) {
            if (err) *err = "curl range failed (rc=" + std::to_string(rc) + ")";
            return false;
        }
        if (got != expect || extra_n != 0) {
            if (err) *err = "short or overlong range read (" + std::to_string(got) + " of " +
                            std::to_string(expect) + ")";
            return false;
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------
struct Options {
    std::string repo = "kapitoshkina-ai/EmbeddingGemma-Biomed-WHT128-HLUT4";
    std::string revision = "main";
    std::string shm_dir = "/dev/shm/embeddinggemma_biomed";
    std::string primary = "embeddinggemma-biomed-wht128-hlut4-q8.safetensors";
    std::string curl_bin = "curl";
    std::string json_out;
    std::string expected_sha256;
    std::vector<std::string> files;
    uint64_t range_bytes = 16ull * 1024ull * 1024ull;
    int workers = 8;
    bool dry_run = false;
};

const char* kDefaultFiles[] = {
    "embeddinggemma-biomed-wht128-hlut4-q8.safetensors",
    "canonical_genes.tsv",
    "SHA256SUMS.txt",
    "receipts/gate0_iso5725_metrology.json",
};

constexpr uint64_t kExpectedPrimaryBytes = 565121600ull;
constexpr const char* kExpectedPrimarySha256 =
    "d403e9b02a472017fcfb5087cd7934192b2471cdaebb678e4e49392d6d0aad34";

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == ',') {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

struct FilePlan {
    std::string rel;
    std::string url;
    std::string dest;
    int64_t size = -1;
    std::string sha256;
    bool downloaded = false;
    std::string status;
};

struct Job {
    size_t file_idx = 0;
    uint64_t start = 0;
    uint64_t end = 0; // inclusive
};

struct Receipt {
    std::string repo;
    std::string revision;
    std::string shm_dir;
    std::string primary;
    uint64_t bytes = 0;
    uint64_t ranges = 0;
    std::string sha256;
    std::string expected_sha256;
    bool sha256_match = false;
    bool size_match = false;
    bool hf_cache_dir_created = false;
    bool hf_hub_disable_telemetry = false;
    bool telemetry_env_preexisting = false;
    bool hf_cache_dir_preexisting = false;
    bool dry_run = false;
    bool network_used = false;
    int failed_ranges = 0;
    double elapsed_s = 0.0;
    double throughput_mib_s = 0.0;
    std::vector<FilePlan> files;
};

std::string render_receipt(const Receipt& r) {
    std::ostringstream o;
    o << "{\n";
    o << "  \"schema\": \"embeddinggemma_biomed_tpu_hf_pull_v1\",\n";
    o << "  \"repo\": \"" << json_escape(r.repo) << "\",\n";
    o << "  \"revision\": \"" << json_escape(r.revision) << "\",\n";
    o << "  \"shm_dir\": \"" << json_escape(r.shm_dir) << "\",\n";
    o << "  \"primary_file\": \"" << json_escape(r.primary) << "\",\n";
    o << "  \"bytes\": " << r.bytes << ",\n";
    o << "  \"ranges\": " << r.ranges << ",\n";
    o << "  \"sha256\": \"" << json_escape(r.sha256) << "\",\n";
    o << "  \"expected_sha256\": \"" << json_escape(r.expected_sha256) << "\",\n";
    o << "  \"sha256_match\": " << (r.sha256_match ? "true" : "false") << ",\n";
    o << "  \"size_match\": " << (r.size_match ? "true" : "false") << ",\n";
    o << "  \"hf_cache_dir_created\": " << (r.hf_cache_dir_created ? "true" : "false") << ",\n";
    o << "  \"hf_hub_disable_telemetry\": " << (r.hf_hub_disable_telemetry ? "true" : "false") << ",\n";
    o << "  \"hf_hub_disable_telemetry_env_preexisting\": " << (r.telemetry_env_preexisting ? "true" : "false") << ",\n";
    o << "  \"hf_cache_dir_preexisting\": " << (r.hf_cache_dir_preexisting ? "true" : "false") << ",\n";
    o << "  \"dry_run\": " << (r.dry_run ? "true" : "false") << ",\n";
    o << "  \"network_used\": " << (r.network_used ? "true" : "false") << ",\n";
    o << "  \"failed_ranges\": " << r.failed_ranges << ",\n";
    o << "  \"elapsed_s\": " << r.elapsed_s << ",\n";
    o << "  \"throughput_mib_s\": " << r.throughput_mib_s << ",\n";
    o << "  \"files\": [\n";
    for (size_t i = 0; i < r.files.size(); ++i) {
        const auto& f = r.files[i];
        o << "    {\"path\": \"" << json_escape(f.rel) << "\", \"bytes\": " << (f.size < 0 ? 0 : f.size)
          << ", \"status\": \"" << json_escape(f.status) << "\", \"sha256\": \"" << json_escape(f.sha256)
          << "\"}" << (i + 1 < r.files.size() ? "," : "") << "\n";
    }
    o << "  ]\n";
    o << "}\n";
    return o.str();
}

} // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--repo" && i + 1 < argc) opt.repo = argv[++i];
        else if (a == "--revision" && i + 1 < argc) opt.revision = argv[++i];
        else if (a == "--shm-dir" && i + 1 < argc) opt.shm_dir = argv[++i];
        else if (a == "--primary" && i + 1 < argc) opt.primary = argv[++i];
        else if (a == "--curl" && i + 1 < argc) opt.curl_bin = argv[++i];
        else if (a == "--json-out" && i + 1 < argc) opt.json_out = argv[++i];
        else if (a == "--expected-sha256" && i + 1 < argc) opt.expected_sha256 = argv[++i];
        else if (a == "--files" && i + 1 < argc) opt.files = split_csv(argv[++i]);
        else if (a == "--range-mib" && i + 1 < argc) {
            const long long v = std::atoll(argv[++i]);
            if (v <= 0) { std::fprintf(stderr, "[EG-HF-PULL] invalid --range-mib\n"); return 2; }
            opt.range_bytes = static_cast<uint64_t>(v) * 1024ull * 1024ull;
        } else if (a == "--workers" && i + 1 < argc) {
            opt.workers = std::atoi(argv[++i]);
            if (opt.workers < 1) opt.workers = 1;
        } else if (a == "--dry-run") opt.dry_run = true;
        else if (a == "--help" || a == "-h") {
            std::printf("eg_hf_pull: zero-cache HF HTTP Range streamer into /dev/shm\n"
                        "  --repo ID --revision REF --shm-dir DIR --files a,b,c --primary FILE\n"
                        "  --range-mib N --workers N --curl PATH --expected-sha256 HEX\n"
                        "  --json-out FILE --dry-run\n");
            return 0;
        } else {
            std::fprintf(stderr, "[EG-HF-PULL] unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    if (opt.files.empty()) {
        for (const char* f : kDefaultFiles) opt.files.emplace_back(f);
    }

    // Mandatory telemetry suppression. Respect an already-set value only if it is "1"; otherwise force "1".
    const char* telemetry_before = std::getenv("HF_HUB_DISABLE_TELEMETRY");
    const bool telemetry_preexisting = (telemetry_before != nullptr && std::string(telemetry_before) == "1");
    if (::setenv("HF_HUB_DISABLE_TELEMETRY", "1", 1) != 0) {
        std::fprintf(stderr, "[EG-HF-PULL] failed to set HF_HUB_DISABLE_TELEMETRY\n");
        return 1;
    }
    const char* telemetry_after = std::getenv("HF_HUB_DISABLE_TELEMETRY");
    const bool telemetry_enabled = (telemetry_after != nullptr && std::string(telemetry_after) == "1");

    // Never create or touch ~/.cache/huggingface. Measure before/after.
    const char* home = std::getenv("HOME");
    const std::string hf_cache = (home != nullptr && *home != '\0')
                                     ? (std::string(home) + "/.cache/huggingface")
                                     : std::string();
    const bool cache_preexisting = !hf_cache.empty() && path_exists(hf_cache);

    const std::string token = (std::getenv("HF_TOKEN") != nullptr) ? std::string(std::getenv("HF_TOKEN")) : std::string();
    CurlAuthConfig auth;
    std::string err;
    if (!auth.init(token, &err)) {
        std::fprintf(stderr, "[EG-HF-PULL] %s\n", err.c_str());
        return 1;
    }
    CurlRunner curl;
    curl.curl_bin = opt.curl_bin;
    curl.auth_cfg = auth.path();

    Receipt rec;
    rec.repo = opt.repo;
    rec.revision = opt.revision;
    rec.shm_dir = opt.shm_dir;
    rec.primary = opt.primary;
    rec.hf_hub_disable_telemetry = telemetry_enabled;
    rec.telemetry_env_preexisting = telemetry_preexisting;
    rec.hf_cache_dir_preexisting = cache_preexisting;
    rec.dry_run = opt.dry_run;
    rec.expected_sha256 = opt.expected_sha256.empty() ? std::string(kExpectedPrimarySha256) : opt.expected_sha256;

    // Plan files. In dry-run mode no network I/O is performed, so sizes stay unknown.
    for (const auto& rel : opt.files) {
        FilePlan fp;
        fp.rel = rel;
        fp.url = "https://huggingface.co/" + opt.repo + "/resolve/" + opt.revision + "/" + url_encode_path(rel);
        fp.dest = opt.shm_dir + "/" + rel;
        if (opt.dry_run) {
            fp.size = (rel == opt.primary) ? static_cast<int64_t>(kExpectedPrimaryBytes) : -1;
            fp.status = "planned";
        } else {
            fp.size = curl.head_size(fp.url, &err);
            if (fp.size < 0) {
                std::fprintf(stderr, "[EG-HF-PULL] HEAD failed for %s: %s\n", rel.c_str(), err.c_str());
                fp.status = "head_failed";
            }
        }
        rec.files.push_back(fp);
    }

    if (opt.dry_run) {
        rec.bytes = 0;
        rec.ranges = 0;
        rec.network_used = false;
        rec.sha256.clear();
        rec.sha256_match = false;
        rec.size_match = false;
        rec.hf_cache_dir_created = false;
        const std::string out = render_receipt(rec);
        std::fputs(out.c_str(), stdout);
        if (!opt.json_out.empty()) {
            std::ofstream ofs(opt.json_out, std::ios::binary);
            if (ofs) ofs << out;
        }
        return 0;
    }

    // Any HEAD failure is fatal before writing data.
    for (const auto& fp : rec.files) {
        if (fp.size < 0) {
            const std::string out = render_receipt(rec);
            std::fputs(out.c_str(), stdout);
            return 1;
        }
    }
    if (!ensure_dir(opt.shm_dir)) {
        std::fprintf(stderr, "[EG-HF-PULL] cannot create shm dir %s\n", opt.shm_dir.c_str());
        return 1;
    }

    // Create/truncate destination files and build range jobs.
    std::vector<int> fds(rec.files.size(), -1);
    std::vector<Job> jobs;
    uint64_t total_bytes = 0;
    const auto t_start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < rec.files.size(); ++i) {
        auto& fp = rec.files[i];
        if (!ensure_parent_dir(fp.dest)) {
            std::fprintf(stderr, "[EG-HF-PULL] cannot create parent dir for %s\n", fp.dest.c_str());
            return 1;
        }
        const int fd = ::open(fp.dest.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0600);
        if (fd < 0) {
            std::fprintf(stderr, "[EG-HF-PULL] cannot open %s: %s\n", fp.dest.c_str(), std::strerror(errno));
            return 1;
        }
        if (fp.size > 0 && ::ftruncate(fd, static_cast<off_t>(fp.size)) != 0) {
            std::fprintf(stderr, "[EG-HF-PULL] ftruncate failed for %s\n", fp.dest.c_str());
            ::close(fd);
            return 1;
        }
        fds[i] = fd;
        total_bytes += static_cast<uint64_t>(fp.size);
        if (fp.size == 0) {
            fp.status = "downloaded_empty";
            fp.downloaded = true;
            continue;
        }
        const uint64_t n = static_cast<uint64_t>(fp.size);
        for (uint64_t s = 0; s < n; s += opt.range_bytes) {
            Job j;
            j.file_idx = i;
            j.start = s;
            j.end = std::min<uint64_t>(n, s + opt.range_bytes) - 1;
            jobs.push_back(j);
        }
    }
    std::printf("[EG-HF-PULL] %zu files, %llu bytes, %zu range jobs, %d workers, telemetry=%s, cache_created=false\n",
                rec.files.size(), static_cast<unsigned long long>(total_bytes), jobs.size(), opt.workers,
                telemetry_enabled ? "1" : "0");

    std::atomic<size_t> next_job{0};
    std::atomic<int> failed_jobs{0};
    std::atomic<uint64_t> done_bytes{0};
    std::mutex log_mu;
    std::vector<std::thread> pool;
    const int n_workers = std::min<int>(opt.workers, static_cast<int>(jobs.size()));
    for (int w = 0; w < n_workers; ++w) {
        pool.emplace_back([&]() {
            std::vector<uint8_t> buf;
            for (;;) {
                const size_t ji = next_job.fetch_add(1);
                if (ji >= jobs.size()) break;
                const Job j = jobs[ji];
                const FilePlan& fp = rec.files[j.file_idx];
                const size_t expect = static_cast<size_t>(j.end - j.start + 1);
                if (buf.size() < expect) buf.resize(expect);
                std::string local_err;
                const bool ok = curl.range_get(fp.url, j.start, j.end, buf.data(), &local_err);
                if (ok) {
                    size_t off = 0;
                    while (off < expect) {
                        const ssize_t n = ::pwrite(fds[j.file_idx], buf.data() + off, expect - off,
                                                   static_cast<off_t>(j.start + off));
                        if (n <= 0) { break; }
                        off += size_t(n);
                    }
                    if (off == expect) {
                        done_bytes.fetch_add(expect);
                    } else {
                        failed_jobs.fetch_add(1);
                        std::lock_guard<std::mutex> lk(log_mu);
                        std::fprintf(stderr, "[EG-HF-PULL] pwrite failed %s [%llu,%llu]\n", fp.rel.c_str(),
                                     static_cast<unsigned long long>(j.start),
                                     static_cast<unsigned long long>(j.end));
                    }
                } else {
                    failed_jobs.fetch_add(1);
                    std::lock_guard<std::mutex> lk(log_mu);
                    std::fprintf(stderr, "[EG-HF-PULL] range failed %s [%llu,%llu]: %s\n", fp.rel.c_str(),
                                 static_cast<unsigned long long>(j.start),
                                 static_cast<unsigned long long>(j.end), local_err.c_str());
                }
            }
        });
    }
    for (auto& t : pool) t.join();
    for (int fd : fds) {
        if (fd >= 0) ::close(fd);
    }

    // Verify sizes and compute SHA-256 for every downloaded file.
    bool size_ok = true;
    bool primary_sha_ok = false;
    for (auto& fp : rec.files) {
        struct stat st {};
        if (::stat(fp.dest.c_str(), &st) != 0 || static_cast<int64_t>(st.st_size) != fp.size) {
            fp.status = "size_mismatch";
            size_ok = false;
            continue;
        }
        bool hash_ok = false;
        fp.sha256 = Sha256::hex_file(fp.dest, &hash_ok);
        if (!hash_ok) {
            fp.status = "hash_failed";
            size_ok = false;
            continue;
        }
        if (fp.status == "planned" || fp.status.empty()) fp.status = "downloaded";
        fp.downloaded = true;
        if (fp.rel == opt.primary) {
            rec.sha256 = fp.sha256;
            rec.bytes = static_cast<uint64_t>(fp.size);
        }
    }
    rec.ranges = static_cast<uint64_t>(jobs.size());
    rec.failed_ranges = failed_jobs.load();
    rec.size_match = size_ok;
    rec.hf_cache_dir_created = (!cache_preexisting) && (!hf_cache.empty()) && path_exists(hf_cache);
    rec.bytes = 0;
    for (const auto& fp : rec.files) {
        if (fp.downloaded) rec.bytes += static_cast<uint64_t>(fp.size);
    }

    // If SHA256SUMS.txt was streamed, trust its entry for the primary file when present.
    for (const auto& fp : rec.files) {
        if (fp.rel == "SHA256SUMS.txt" && fp.downloaded) {
            std::ifstream ifs(fp.dest);
            std::string line;
            while (std::getline(ifs, line)) {
                const size_t sp = line.find("  ");
                if (sp == std::string::npos) continue;
                std::string hash = line.substr(0, sp);
                std::string name = line.substr(sp + 2);
                if (name.size() > 2 && name[0] == '*' && name[1] == ' ') name = name.substr(2);
                while (!name.empty() && (name.back() == '\r' || name.back() == ' ')) name.pop_back();
                if (name == opt.primary && hash.size() == 64) {
                    rec.expected_sha256 = hash;
                }
            }
        }
    }
    primary_sha_ok = !rec.sha256.empty() && rec.sha256 == rec.expected_sha256;
    rec.sha256_match = primary_sha_ok;
    rec.network_used = true;
    rec.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    rec.throughput_mib_s = rec.elapsed_s > 0.0
                               ? (static_cast<double>(rec.bytes) / (1024.0 * 1024.0)) / rec.elapsed_s
                               : 0.0;

    const std::string out = render_receipt(rec);
    std::fputs(out.c_str(), stdout);
    if (!opt.json_out.empty()) {
        std::ofstream ofs(opt.json_out, std::ios::binary);
        if (!ofs) {
            std::fprintf(stderr, "[EG-HF-PULL] cannot write receipt %s\n", opt.json_out.c_str());
            return 1;
        }
        ofs << out;
    }
    std::printf("[EG-HF-PULL] bytes=%llu ranges=%llu sha256=%s match=%s cache_created=%s telemetry=%s\n",
                static_cast<unsigned long long>(rec.bytes), static_cast<unsigned long long>(rec.ranges),
                rec.sha256.c_str(), rec.sha256_match ? "true" : "false",
                rec.hf_cache_dir_created ? "true" : "false",
                rec.hf_hub_disable_telemetry ? "true" : "false");

    if (rec.failed_ranges != 0 || !rec.size_match || !rec.sha256_match || rec.hf_cache_dir_created ||
        !rec.hf_hub_disable_telemetry) {
        return 1;
    }
    return 0;
}
