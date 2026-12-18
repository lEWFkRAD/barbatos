#ifndef BARBATOS_DSV41_DENSE_CTA_H
#define BARBATOS_DSV41_DENSE_CTA_H

#include <cstdlib>

// Opt-in dense CTA geometry fixes for the DeepSeek-V4.1 Q8_0/F32 dense kernels
// (dense_gemv.cu, dsv41_ops.cu).
//
// Default OFF: when BARBATOS_DSV41_DENSE_CTA_FIX is unset (or not 1/true), every
// dispatcher keeps the baseline launch geometry unchanged.
static inline bool barbatos_dsv41_dense_cta_fix_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("BARBATOS_DSV41_DENSE_CTA_FIX");
        if (!v) return false;
        while (*v == ' ' || *v == '\t' || *v == '\n' || *v == '\r') ++v;
        if (*v == '1' && v[1] == '\0') return true;
        const char* t = "true";
        int i = 0;
        for (; i < 4 && v[i] != '\0'; ++i) {
            char c = v[i];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (c != t[i]) return false;
        }
        return i == 4 && v[4] == '\0';
    }();
    return enabled;
}

#endif  // BARBATOS_DSV41_DENSE_CTA_H
