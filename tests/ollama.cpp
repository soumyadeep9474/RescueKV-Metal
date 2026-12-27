#include "ollama.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace rkv::test {

namespace {

const Json kNull;

struct Parser {
  const std::string& s;
  size_t i = 0;
  void ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
  }
  [[noreturn]] void bad() { throw std::runtime_error("bad JSON at offset " + std::to_string(i)); }
  static void put_utf8(std::string& o, unsigned cp) {
    if (cp < 0x80) o += char(cp);
    else if (cp < 0x800) { o += char(0xC0 | (cp >> 6)); o += char(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { o += char(0xE0 | (cp >> 12)); o += char(0x80 | ((cp >> 6) & 0x3F)); o += char(0x80 | (cp & 0x3F)); }
    else { o += char(0xF0 | (cp >> 18)); o += char(0x80 | ((cp >> 12) & 0x3F)); o += char(0x80 | ((cp >> 6) & 0x3F)); o += char(0x80 | (cp & 0x3F)); }
  }
  std::string string() {
    if (s[i] != '"') bad();
    ++i;
    std::string o;
    while (i < s.size() && s[i] != '"') {
      if (s[i] == '\\') {
        ++i;
        const char c = s[i++];
        switch (c) {
          case 'n': o += '\n'; break;
          case 't': o += '\t'; break;
          case 'r': o += '\r'; break;
          case 'b': o += '\b'; break;
          case 'f': o += '\f'; break;
          case 'u': {
            unsigned cp = std::stoul(s.substr(i, 4), nullptr, 16);
            i += 4;
            if (cp >= 0xD800 && cp < 0xDC00 && s.compare(i, 2, "\\u") == 0) {
              const unsigned lo = std::stoul(s.substr(i + 2, 4), nullptr, 16);
              i += 6;
              cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            }
            put_utf8(o, cp);
            break;
          }
          default: o += c;
        }
      } else {
        o += s[i++];
      }
    }
    ++i;
    return o;
  }
  Json value() {
    ws();
    if (i >= s.size()) bad();
    Json j;
    const char c = s[i];
    if (c == '{') {
      j.type = Json::Obj;
      ++i;
      ws();
      if (s[i] == '}') { ++i; return j; }
      for (;;) {
        ws();
        std::string k = string();
        ws();
        if (s[i++] != ':') bad();
        j.obj.emplace_back(std::move(k), value());
        ws();
        if (s[i] == ',') { ++i; continue; }
        if (s[i] == '}') { ++i; break; }
        bad();
      }
    } else if (c == '[') {
      j.type = Json::Arr;
      ++i;
      ws();
      if (s[i] == ']') { ++i; return j; }
      for (;;) {
        j.arr.push_back(value());
        ws();
        if (s[i] == ',') { ++i; continue; }
        if (s[i] == ']') { ++i; break; }
        bad();
      }
    } else if (c == '"') {
      j.type = Json::Str;
      j.str = string();
    } else if (s.compare(i, 4, "true") == 0) {
      j.type = Json::Bool; j.b = true; i += 4;
    } else if (s.compare(i, 5, "false") == 0) {
      j.type = Json::Bool; i += 5;
    } else if (s.compare(i, 4, "null") == 0) {
      i += 4;
    } else {
      j.type = Json::Num;
      size_t used = 0;
      j.num = std::stod(s.substr(i, 40), &used);
      i += used;
    }
    return j;
  }
};

}  // namespace

const Json& Json::operator[](const std::string& key) const {
  for (const auto& [k, v] : obj)
    if (k == key) return v;
  return kNull;
}

const Json& Json::operator[](size_t i) const { return i < arr.size() ? arr[i] : kNull; }

Json Json::parse(const std::string& text) {
  Parser p{text};
  return p.value();
}

std::string json_escape(const std::string& s) {
  std::string o = "\"";
  for (unsigned char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof b, "\\u%04x", c);
          o += b;
        } else {
          o += static_cast<char>(c);
        }
    }
  }
  return o + "\"";
}

std::string http_post(const std::string& path, const std::string& body) {
  int port = 11434;
  if (const char* e = std::getenv("RESCUEKV_OLLAMA_PORT")) port = std::atoi(e);
  const int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) throw std::runtime_error("socket failed");
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) {
    close(fd);
    throw std::runtime_error("cannot connect to Ollama on port " + std::to_string(port));
  }
  const std::string req = "POST " + path + " HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
  for (size_t sent = 0; sent < req.size();) {
    const ssize_t k = write(fd, req.data() + sent, req.size() - sent);
    if (k <= 0) { close(fd); throw std::runtime_error("write failed"); }
    sent += static_cast<size_t>(k);
  }
  std::string resp;
  char buf[65536];
  for (;;) {
    const ssize_t k = read(fd, buf, sizeof buf);
    if (k <= 0) break;
    resp.append(buf, static_cast<size_t>(k));
  }
  close(fd);
  const size_t hdr = resp.find("\r\n\r\n");
  if (hdr == std::string::npos) throw std::runtime_error("bad HTTP response");
  std::string head = resp.substr(0, hdr), out = resp.substr(hdr + 4);
  for (auto& ch : head) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (head.find("transfer-encoding: chunked") != std::string::npos) {
    std::string dec;
    size_t p = 0;
    for (;;) {
      const size_t e = out.find("\r\n", p);
      if (e == std::string::npos) break;
      const size_t len = std::stoul(out.substr(p, e - p), nullptr, 16);
      if (len == 0) break;
      dec += out.substr(e + 2, len);
      p = e + 2 + len + 2;
    }
    out = dec;
  }
  return out;
}

std::string model_tag() {
  const char* t = std::getenv("RESCUEKV_TAG");
  return t ? t : "qwen3:4b-instruct-2507-q4_K_M";
}

std::string model_path() {
  if (const char* p = std::getenv("RESCUEKV_GGUF")) return p;
  const std::string cmd = "ollama show --modelfile '" + model_tag() + "' 2>/dev/null";
  FILE* f = popen(cmd.c_str(), "r");
  if (!f) return "";
  char line[4096];
  std::string path;
  while (std::fgets(line, sizeof line, f)) {
    if (std::strncmp(line, "FROM /", 6) == 0) {
      path = line + 5;
      while (!path.empty() && (path.back() == '\n' || path.back() == '\r')) path.pop_back();
      break;
    }
  }
  pclose(f);
  return path;
}

}  // namespace rkv::test
