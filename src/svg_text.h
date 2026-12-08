// SVG text helpers: make a decoded prefix renderable, and frame the drawing on the picture.
#pragma once
#include <cstdio>
#include <string>
#include <vector>

namespace usvg {

// End of the tag that starts at text[i] == '<' (index of its '>'), or npos while it is incomplete.
inline size_t tag_end(const std::string &t, size_t i) {
    if (t.compare(i, 4, "<!--") == 0) {
        const size_t e = t.find("-->", i + 4);
        return e == std::string::npos ? e : e + 2;
    }
    if (t.compare(i, 9, "<![CDATA[") == 0) {
        const size_t e = t.find("]]>", i + 9);
        return e == std::string::npos ? e : e + 2;
    }
    char quote = 0;
    for (size_t j = i + 1; j < t.size(); ++j) {
        const char c = t[j];
        if (quote) {
            if (c == quote) quote = 0;
        } else if (c == '"' || c == '\'') {
            quote = c;
        } else if (c == '>') {
            return j;
        }
    }
    return std::string::npos;
}

inline std::string tag_name(const std::string &t, size_t i) {
    size_t j = i + 1;
    if (j < t.size() && t[j] == '/') ++j;
    size_t k = j;
    while (k < t.size() && !isspace((unsigned char)t[k]) && t[k] != '>' && t[k] != '/') ++k;
    return t.substr(j, k - j);
}

inline size_t find_root(const std::string &t) {
    size_t i = 0;
    while ((i = t.find("<svg", i)) != std::string::npos) {
        const char c = i + 4 < t.size() ? t[i + 4] : 0;
        if (c == 0 || isspace((unsigned char)c) || c == '>' || c == '/') return i;
        i += 4;
    }
    return std::string::npos;
}

// From the root <svg up to the last complete tag, with every open element closed.
// Empty when the root tag itself is not complete yet.
inline std::string close_partial(const std::string &t) {
    const size_t start = find_root(t);
    if (start == std::string::npos) return {};
    std::vector<std::string> open;
    size_t i = start, cut = start;
    while (i < t.size()) {
        if (t[i] != '<') {
            const size_t n = t.find('<', i);
            if (n == std::string::npos) break;
            i = n;
            continue;
        }
        const size_t e = tag_end(t, i);
        if (e == std::string::npos) break;
        if (t[i + 1] == '/') {
            const std::string name = tag_name(t, i);
            while (!open.empty()) {
                const bool match = open.back() == name;
                open.pop_back();
                if (match) break;
            }
        } else if (t[i + 1] != '!' && t[i + 1] != '?' && t[e - 1] != '/') {
            open.push_back(tag_name(t, i));
        }
        cut = e + 1;
        i = e + 1;
        if (open.empty()) break;   // the root closed
    }
    if (cut == start) return {};
    std::string doc = t.substr(start, cut - start);
    for (size_t k = open.size(); k-- > 0;) doc += "</" + open[k] + ">";
    return doc;
}

inline bool read_numbers(const std::string &s, double *v, int n) {
    const char *p = s.c_str();
    for (int k = 0; k < n; ++k) {
        while (*p == ' ' || *p == ',' || *p == '\t' || *p == '\n') ++p;
        char *end = nullptr;
        v[k] = strtod(p, &end);
        if (end == p) return false;
        p = end;
    }
    return true;
}

inline std::string fmt(double v) {
    char b[48];
    snprintf(b, sizeof b, "%.10g", v);
    return b;
}

// The root tag's attributes without width, height and viewBox, and the model canvas they gave.
// fx, fy, fw, fh: the picture's rectangle as fractions of the model canvas.
inline std::string frame(const std::string &doc, double fx, double fy, double fw, double fh, int width, int height) {
    const size_t s = find_root(doc);
    if (s == std::string::npos) return doc;
    const size_t e = tag_end(doc, s);
    if (e == std::string::npos) return doc;
    const bool self_closing = doc[e - 1] == '/';
    const std::string head = doc.substr(s + 4, (self_closing ? e - 1 : e) - (s + 4));
    std::string kept;
    double vb[4] = {0, 0, 1024, 1024};
    double cw = 0, ch = 0;
    bool have_vb = false;
    size_t i = 0;
    while (i < head.size()) {
        while (i < head.size() && isspace((unsigned char)head[i])) ++i;
        if (i >= head.size()) break;
        const size_t ns = i;
        while (i < head.size() && head[i] != '=' && !isspace((unsigned char)head[i])) ++i;
        const std::string name = head.substr(ns, i - ns);
        while (i < head.size() && isspace((unsigned char)head[i])) ++i;
        std::string value, raw;
        if (i < head.size() && head[i] == '=') {
            ++i;
            while (i < head.size() && isspace((unsigned char)head[i])) ++i;
            const char q = i < head.size() ? head[i] : 0;
            if (q == '"' || q == '\'') {
                const size_t ve = head.find(q, i + 1);
                const size_t stop = ve == std::string::npos ? head.size() : ve;
                value = head.substr(i + 1, stop - i - 1);
                i = ve == std::string::npos ? head.size() : ve + 1;
            } else {
                const size_t vs = i;
                while (i < head.size() && !isspace((unsigned char)head[i])) ++i;
                value = head.substr(vs, i - vs);
            }
        }
        raw = head.substr(ns, i - ns);
        if (name == "viewBox") have_vb = read_numbers(value, vb, 4);
        else if (name == "width") cw = strtod(value.c_str(), nullptr);
        else if (name == "height") ch = strtod(value.c_str(), nullptr);
        else if (!name.empty()) kept += " " + raw;
    }
    if (!have_vb && cw > 0 && ch > 0) { vb[2] = cw; vb[3] = ch; }
    const double x = vb[0] + fx * vb[2], y = vb[1] + fy * vb[3], w = fw * vb[2], h = fh * vb[3];
    std::string root = "<svg" + kept + " width=\"" + std::to_string(width) + "\" height=\"" + std::to_string(height) +
                       "\" viewBox=\"" + fmt(x) + " " + fmt(y) + " " + fmt(w) + " " + fmt(h) + "\"" +
                       (self_closing ? "/>" : ">");
    return doc.substr(0, s) + root + doc.substr(e + 1);
}

}  // namespace usvg
