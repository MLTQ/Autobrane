#pragma once

#include <QColor>
#include <QString>

#include <algorithm>
#include <array>
#include <cmath>

namespace BranePalette {

struct RGB {
    float r = 0.f;
    float g = 0.f;
    float b = 0.f;
};

struct Profile {
    std::array<RGB, 5> stops;  // Elevation stops at t = 0.00, 0.22, 0.48, 0.74, 1.00
    RGB wire;                  // Active 3D wireframe tint
    RGB ghostLower;            // Lower cortical stack ghost plate tint
    RGB ghostUpper;            // Upper cortical stack ghost plate tint
    RGB contourDark;           // Fine contour ink on lighter surface regions
    RGB contourLight;          // Fine contour ink on darker surface regions
    bool darkFloor = false;    // True when low elevation sits on dark ground (Obsidian or Cascade)
};

inline constexpr RGB hex(unsigned int rgb) {
    return {
        float((rgb >> 16) & 0xFFu) / 255.f,
        float((rgb >> 8) & 0xFFu) / 255.f,
        float(rgb & 0xFFu) / 255.f,
    };
}

inline RGB lerpRgb(const RGB &a, const RGB &b, float t) {
    t = std::clamp(t, 0.f, 1.f);
    return {
        a.r + (b.r - a.r) * t,
        a.g + (b.g - a.g) * t,
        a.b + (b.b - a.b) * t,
    };
}

inline float luma(const RGB &c) {
    return 0.299f * c.r + 0.587f * c.g + 0.114f * c.b;
}

inline QColor toQColor(const RGB &c, int alpha = 255) {
    return QColor(int(std::clamp(c.r, 0.f, 1.f) * 255.f + 0.5f),
                  int(std::clamp(c.g, 0.f, 1.f) * 255.f + 0.5f),
                  int(std::clamp(c.b, 0.f, 1.f) * 255.f + 0.5f),
                  std::clamp(alpha, 0, 255));
}

inline Profile profileFor(const QString &modelKey, bool light) {
    const QString k = modelKey.trimmed().toLower();

    // Mistral NemoChonk: warm terracotta-reds, crimson ridges, solar amber & saffron yellows
    if (k == QLatin1String("nemochonk") || k == QLatin1String("mistral")) {
        if (light) {
            return {
                {hex(0xDCD5C8), hex(0xDF916B), hex(0xCE3436), hex(0xEA8C16), hex(0xF9DC5C)},
                hex(0x4A161A),
                hex(0x9E4A3E),
                hex(0xB86A1E),
                hex(0x3B0F14),
                hex(0xFFF3C4),
                false,
            };
        }
        return {
            {hex(0x130709), hex(0x5A131E), hex(0xD63038), hex(0xF28C18), hex(0xFEF08A)},
            hex(0xF6DCC4),
            hex(0xA64B4B),
            hex(0xE8A85A),
            hex(0x2B090C),
            hex(0xFDE68A),
            true,
        };
    }

    // NVIDIA Nemotron Cascade 3: matte black floor + forest emerald & electric NVIDIA greens
    if (k == QLatin1String("cascade") || k == QLatin1String("nvidia")) {
        if (light) {
            return {
                {hex(0x181C18), hex(0x1F351D), hex(0x346B11), hex(0x76B900), hex(0xC6F656)},
                hex(0xA3E635),
                hex(0x365314),
                hex(0x4D7C0F),
                hex(0x0D1B09),
                hex(0xA7F370),
                true,
            };
        }
        return {
            {hex(0x040705), hex(0x0B230E), hex(0x296E12), hex(0x76B900), hex(0xD9F99D)},
            hex(0xBEF264),
            hex(0x3F6212),
            hex(0x84CC16),
            hex(0x091607),
            hex(0xBEF264),
            true,
        };
    }

    // Daughter (EIM-1): malachite jade depths & moonlit gold
    if (k == QLatin1String("daughter") || k == QLatin1String("eim1")) {
        if (light) {
            return {
                {hex(0xD8E4E2), hex(0x8CD5CA), hex(0x14B8A6), hex(0x0D9488), hex(0xF5D06B)},
                hex(0x0F3D38),
                hex(0x3D7A72),
                hex(0xB45309),
                hex(0x0A2622),
                hex(0xFEF3C7),
                false,
            };
        }
        return {
            {hex(0x040B0B), hex(0x0D312E), hex(0x149A8A), hex(0x2DD4BF), hex(0xFDE68A)},
            hex(0xCCFBF1),
            hex(0x2E6F67),
            hex(0xFCD34D),
            hex(0x071C1B),
            hex(0xFEF08A),
            true,
        };
    }

    // Qwen 4: deep royal violets, amethyst & luminous orchid purples
    if (k == QLatin1String("qwen4") || k == QLatin1String("qwen")) {
        if (light) {
            return {
                {hex(0xDDD9E4), hex(0xB39CD7), hex(0x7C3AED), hex(0x9333EA), hex(0xDE6FF7)},
                hex(0x2E1065),
                hex(0x6D4EA6),
                hex(0x5B21B6),
                hex(0x230A44),
                hex(0xF3E8FF),
                false,
            };
        }
        return {
            {hex(0x0A0514), hex(0x2B125C), hex(0x6D28D9), hex(0xA855F7), hex(0xF3E8FF)},
            hex(0xE9D5FF),
            hex(0x7C59B5),
            hex(0xC084FC),
            hex(0x1E083E),
            hex(0xE9D5FF),
            true,
        };
    }

    // DeepSeek-V4.1: abyssal marine slate, technical cerulean & sonar cyan
    if (k == QLatin1String("deepseek")) {
        if (light) {
            return {
                {hex(0xD6DFE5), hex(0x82B0CE), hex(0x0369A1), hex(0x0EA5E9), hex(0x67E8F9)},
                hex(0x0C354E),
                hex(0x3B6E8C),
                hex(0x0369A1),
                hex(0x08283D),
                hex(0xE0F2FE),
                false,
            };
        }
        return {
            {hex(0x040A13), hex(0x0B3052), hex(0x0284C7), hex(0x38BDF8), hex(0xE0F2FE)},
            hex(0xBAE6FD),
            hex(0x336B91),
            hex(0x7DD3FC),
            hex(0x062033),
            hex(0xBAE6FD),
            true,
        };
    }

    // Meta Muse Glimmer 1.5: cool alabaster-slate, deep ultramarine & Meta cobalt azure
    if (k == QLatin1String("muse") || k == QLatin1String("meta")) {
        if (light) {
            return {
                {hex(0xD7DDE8), hex(0x82A1DB), hex(0x1E40AF), hex(0x2563EB), hex(0x7CC4FF)},
                hex(0x172554),
                hex(0x4462A8),
                hex(0x1D4ED8),
                hex(0x111E47),
                hex(0xDBEAFE),
                false,
            };
        }
        return {
            {hex(0x050918), hex(0x102B6D), hex(0x0866FF), hex(0x60A5FA), hex(0xEFF6FF)},
            hex(0xDBEAFE),
            hex(0x3B60A8),
            hex(0x93C5FD),
            hex(0x0B1B4A),
            hex(0xBFDBFE),
            true,
        };
    }

    // Inkling-2: blush stone, calligraphic mulberry-crimson & luminous rose-magenta
    if (k == QLatin1String("inkling")) {
        if (light) {
            return {
                {hex(0xE2D9DD), hex(0xC98EA9), hex(0x9D174D), hex(0xDB2777), hex(0xF9A8D4)},
                hex(0x4A0D2B),
                hex(0x8E4A6B),
                hex(0xBE185D),
                hex(0x3B0820),
                hex(0xFCE7F3),
                false,
            };
        }
        return {
            {hex(0x12060C), hex(0x4C1130), hex(0xC01862), hex(0xF472B6), hex(0xFCE7F3)},
            hex(0xFBCFE8),
            hex(0x8E4368),
            hex(0xF472B6),
            hex(0x33071D),
            hex(0xFBCFE8),
            true,
        };
    }

    // Choir Toroid: mineral slate, deep toroid indigo & prism cyan-violet highlights
    if (k == QLatin1String("choir") || k == QLatin1String("braid")) {
        if (light) {
            return {
                {hex(0xD8DBE6), hex(0x8C93CE), hex(0x4338CA), hex(0x0284C7), hex(0x67E8F9)},
                hex(0x1E1B4B),
                hex(0x52559B),
                hex(0x3730A3),
                hex(0x16143B),
                hex(0xE0E7FF),
                false,
            };
        }
        return {
            {hex(0x070817), hex(0x231E5F), hex(0x6366F1), hex(0x38BDF8), hex(0xCFFAFE)},
            hex(0xC7D2FE),
            hex(0x5B5CA6),
            hex(0x93C5FD),
            hex(0x13113A),
            hex(0xC7D2FE),
            true,
        };
    }

    // Default / Xenobrane Consensus: architectural bronze, warm ochre & brass-gold
    if (light) {
        return {
            {hex(0xDBD9D0), hex(0xC1BBA7), hex(0x9D7538), hex(0xC97A00), hex(0xF2C94C)},
            hex(0x26241F),
            hex(0x6C665A),
            hex(0x46433B),
            hex(0x201E19),
            hex(0xFEF3C7),
            false,
        };
    }
    return {
        {hex(0x07080D), hex(0x1C202E), hex(0x6F4C19), hex(0xD97706), hex(0xFEF08A)},
        hex(0xE8E4D8),
        hex(0x6E7387),
        hex(0xB8B5A8),
        hex(0x1A1205),
        hex(0xFDE68A),
        true,
    };
}

inline RGB sampleRamp(const Profile &p, float z) {
    // Gentle non-linear lift so mid-elevation ridges read clearly even at moderate activations
    const float t = std::pow(std::clamp(z, 0.f, 1.f), 0.88f);
    static constexpr float kPos[5] = {0.00f, 0.22f, 0.48f, 0.74f, 1.00f};
    for (int i = 0; i < 4; ++i) {
        if (t <= kPos[i + 1] || i == 3) {
            const float u = (t - kPos[i]) / std::max(1e-5f, kPos[i + 1] - kPos[i]);
            return lerpRgb(p.stops[static_cast<std::size_t>(i)],
                           p.stops[static_cast<std::size_t>(i + 1)], u);
        }
    }
    return p.stops[4];
}

inline QColor sampleQColor(const QString &modelKey, double z, bool light) {
    const auto prof = profileFor(modelKey, light);
    return toQColor(sampleRamp(prof, float(z)));
}

// Sculptural 3D vertex shading combining the model's elevation gradient with soft
// two-light architectural hillshading and crisp slope specular highlights.
inline void shadeVertex3D(const Profile &prof, float hAct, float nx, float ny, float nz,
                          bool light, float &outR, float &outG, float &outB) {
    if (nz < 0.f) {
        nx = -nx;
        ny = -ny;
        nz = -nz;
    }
    const float invN = 1.f / std::max(1e-6f, std::sqrt(nx * nx + ny * ny + nz * nz));
    nx *= invN;
    ny *= invN;
    nz *= invN;

    const float t = std::clamp(hAct, 0.f, 1.f);
    const RGB base = sampleRamp(prof, t);

    const float key = std::max(0.f, nx * -0.42f + ny * 0.74f + nz * 0.52f);
    const float fill = std::max(0.f, nx * 0.62f + ny * 0.36f + nz * 0.70f);
    const float halfV = std::max(0.f, nx * -0.24f + ny * 0.46f + nz * 0.85f);
    const float spec = std::pow(halfV, 18.f) * (prof.darkFloor ? (0.14f + 0.16f * t) : (0.06f + 0.10f * t));

    const float shade = prof.darkFloor
                            ? (0.58f + 0.42f * key + 0.16f * fill + 0.12f * t)
                            : (light ? (0.76f + 0.24f * key + 0.08f * fill)
                                     : (0.54f + 0.46f * key + 0.16f * fill + 0.12f * t));

    outR = std::clamp(base.r * shade + spec, 0.f, 1.f);
    outG = std::clamp(base.g * shade + spec, 0.f, 1.f);
    outB = std::clamp(base.b * shade + spec, 0.f, 1.f);
}

// Screen-space derivative antialiased fine topographic contour overlay (CPU fwidth equivalent).
// Draws razor-sharp ~0.8px minor contours every 0.05 elevation and ~1.25px index contours every 0.20,
// with luminance-adaptive ink so lines read crisply over both dark basins and luminous peaks.
inline void applyFineContour3D(const Profile &prof, float ph, float gradH,
                               float &r, float &g, float &b) {
    const float ah = std::abs(ph);
    if (ah < 0.022f || gradH < 1e-5f) return;

    auto lineCov = [&](float freq, float halfPx, float maxSlope) -> float {
        const float scaledGrad = gradH * freq;
        if (scaledGrad > maxSlope) return 0.f;
        const float u = ah * freq;
        const float frac = u - std::floor(u);
        const float dist = std::min(frac, 1.f - frac);
        const float distPx = dist / std::max(1e-5f, scaledGrad);
        if (distPx >= halfPx + 0.65f) return 0.f;
        const float edge = std::clamp((halfPx + 0.65f - distPx) / 0.85f, 0.f, 1.f);
        const float smooth = edge * edge * (3.f - 2.f * edge);
        // Smoothly thin crowded minor contours on near-vertical cliff faces
        const float crowdFade = std::clamp((maxSlope - scaledGrad) / (maxSlope * 0.35f), 0.f, 1.f);
        return smooth * crowdFade;
    };

    const float minorCov = lineCov(20.f, 0.42f, 0.34f);  // 20 intervals (step 0.05)
    const float majorCov = lineCov(5.f, 0.72f, 0.65f);   // 5 index intervals (step 0.20)
    const float edgeFade = std::clamp((ah - 0.022f) / 0.030f, 0.f, 1.f);

    const float strength = std::max(minorCov * 0.26f, majorCov * 0.50f) * edgeFade;
    if (strength <= 0.004f) return;

    const float lum = 0.299f * r + 0.587f * g + 0.114f * b;
    const RGB ink = (lum > 0.38f) ? prof.contourDark : prof.contourLight;
    r = r + (ink.r - r) * strength;
    g = g + (ink.g - g) * strength;
    b = b + (ink.b - b) * strength;
}

inline QColor mapContourColor(const Profile &prof, float iso, bool major) {
    const RGB sample = sampleRamp(prof, std::abs(iso));
    const float lum = luma(sample);
    const RGB ink = (lum > 0.38f) ? prof.contourDark : prof.contourLight;
    const int alpha = major ? (lum > 0.38f ? 155 : 165) : (lum > 0.38f ? 68 : 78);
    return toQColor(ink, alpha);
}

}  // namespace BranePalette
