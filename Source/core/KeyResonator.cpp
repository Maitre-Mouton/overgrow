#include "KeyResonator.h"

#include <algorithm>
#include <cmath>

namespace overgrow
{
namespace
{
constexpr float kGlideSec = 0.04f;
constexpr float kFadeSec = 0.12f;
constexpr float kOutputTrim = 3.0f; // short pings (clicks, bubbles) ring at roughly half their input peak
constexpr float kMaxRingRatio = 0.7f; // output never exceeds this fraction of the input envelope
constexpr float kLimiterAttackMs = 2.0f;
constexpr float kLimiterReleaseMs = 80.0f;
constexpr float kOutputEnvReleaseMs = 40.0f; // longer than a period of the lowest note: the envelope never follows the wave
constexpr float kMaxModeHz = 9000.0f; // modes fade out towards this (and stay below 0.45 x the rate)
constexpr float kTaperOctaves = 0.4f; // ...over this much range below it
constexpr float kBandNormSlewPerSec = 60.0f; // output level change per band count: at most this fast, whatever the block size
constexpr float kTaperSlewPerSec = 40.0f;    // mode taper: 0 -> 1 in no less than 25 ms

struct BodyMode
{
    float ratio, gain, decayScale;
};

struct BodyRecipe
{
    float decayScale; // relative to SetDecaySec()
    int count;
    BodyMode modes[KeyResonator::kMaxModes];
};

// Overtone ratios of real objects; upper modes quieter and shorter-lived.
constexpr BodyRecipe kBodies[] = {
    { 1.0f, 1, { { 1.0f, 1.0f, 1.0f } } },                                                               // Pure
    { 2.5f, 3, { { 1.0f, 1.0f, 1.0f }, { 6.27f, 0.28f, 0.3f }, { 17.55f, 0.08f, 0.12f } } },              // Kalimba (clamped tine)
    { 1.4f, 3, { { 1.0f, 1.0f, 1.0f }, { 3.99f, 0.35f, 0.4f }, { 10.65f, 0.12f, 0.18f } } },              // Marimba (tuned bar)
    { 2.0f, 4, { { 1.0f, 1.0f, 1.0f }, { 2.76f, 0.45f, 0.7f }, { 5.40f, 0.25f, 0.45f }, { 8.93f, 0.12f, 0.3f } } }, // Glass (free bar)
};
} // namespace

void KeyResonator::Init (float sampleRate) noexcept
{
    sampleRate_ = sampleRate > 0.0f ? sampleRate : 48000.0f;
    limiterAttack_ = OnePoleCoeff (kLimiterAttackMs, sampleRate_);
    limiterRelease_ = OnePoleCoeff (kLimiterReleaseMs, sampleRate_);
    outputEnvRelease_ = OnePoleCoeff (kOutputEnvReleaseMs, sampleRate_);
    SetDecaySec (1.2f);
    Reset();
}

void KeyResonator::Reset() noexcept
{
    for (auto& b : bands_)
    {
        std::fill (std::begin (b.reL), std::end (b.reL), 0.0f);
        std::fill (std::begin (b.imL), std::end (b.imL), 0.0f);
        std::fill (std::begin (b.reR), std::end (b.reR), 0.0f);
        std::fill (std::begin (b.imR), std::end (b.imR), 0.0f);
        std::fill (std::begin (b.taper), std::end (b.taper), 0.0f);
        b.gain = b.gainTarget = 0.0f;
    }
    activeBands_ = 0;
    inputEnv_ = 0.0f;
    outputEnv_ = 0.0f;
    bandNorm_ = -1.0f;
    limiterGain_ = 1.0f;
}

void KeyResonator::SetDecaySec (float seconds) noexcept
{
    decaySec_ = std::max (0.02f, seconds);
    UpdateModes();
}

void KeyResonator::SetBody (ResonatorBody body) noexcept
{
    if (body == body_)
        return;
    body_ = body;
    UpdateModes();
}

void KeyResonator::UpdateModes() noexcept
{
    const BodyRecipe& recipe = kBodies[static_cast<int> (body_)];
    modeCount_ = recipe.count;

    float energy = 0.0f;
    for (int k = 0; k < modeCount_; ++k)
        energy += recipe.modes[k].gain * recipe.modes[k].gain;
    const float normalise = 1.0f / std::sqrt (std::max (energy, 1.0e-6f));

    float longestRadius = 0.0f;
    for (int k = 0; k < kMaxModes; ++k)
    {
        Mode& m = modes_[k];
        if (k >= modeCount_)
        {
            m = Mode {};
            continue;
        }
        const BodyMode& spec = recipe.modes[k];
        m.ratio = spec.ratio;
        m.gain = spec.gain * normalise;
        m.radius = std::exp (-1.0f / (decaySec_ * recipe.decayScale * spec.decayScale * sampleRate_));
        m.inputScale = 1.0f - m.radius;                  // unity gain at resonance
        m.makeup = std::sqrt (4.0f / (1.0f - m.radius)); // white noise in -> about the same power out
        longestRadius = std::max (longestRadius, m.radius);
    }
    envRelease_ = longestRadius; // the input envelope releases like the longest ring
}

void KeyResonator::SetFrequencies (const float* hz, int count) noexcept
{
    count = std::max (0, std::min (count, kMaxBands));
    const float nyquistGuard = 0.45f * sampleRate_;

    for (int i = 0; i < kMaxBands; ++i)
    {
        Band& b = bands_[i];
        if (i < count && hz[i] > 20.0f && hz[i] < nyquistGuard)
        {
            b.target = hz[i];
            if (b.gain < 1.0e-3f)
                b.freq = b.target; // silent band: jump straight to the new note
            b.gainTarget = 1.0f;
        }
        else
        {
            b.gainTarget = 0.0f;
        }
    }
    activeBands_ = count;
}

void KeyResonator::Process (const float* inL, const float* inR, float* outL, float* outR, int numFrames) noexcept
{
    std::fill (outL, outL + numFrames, 0.0f);
    std::fill (outR, outR + numFrames, 0.0f);

    const auto n = static_cast<float> (numFrames);
    const float glide = 1.0f - std::exp (-n / (kGlideSec * sampleRate_));
    const float fade = 1.0f - std::exp (-n / (kFadeSec * sampleRate_));
    // More bands share the output: their level follows the band count, ramped over the block
    // (a ringing note whose level jumps when a band is added is a click).
    const float bandNormTarget = kOutputTrim / std::sqrt (static_cast<float> (std::max (1, activeBands_)));
    const float bandNorm0 = bandNorm_ < 0.0f ? bandNormTarget : bandNorm_;
    const float bandNormStep = SlewStep (bandNorm0, bandNormTarget, numFrames, kBandNormSlewPerSec, sampleRate_);
    bandNorm_ = bandNorm0 + bandNormStep * n;
    const float maxModeHz = std::min (kMaxModeHz, 0.45f * sampleRate_);
    constexpr float tiny = 1.0e-9f; // ~-180 dBFS

    for (auto& b : bands_)
    {
        if (b.gainTarget <= 0.0f && b.gain < 1.0e-5f)
        {
            b.gain = 0.0f;
            Band cleared;
            cleared.freq = b.freq;
            cleared.target = b.target;
            b = cleared;
            continue;
        }

        b.freq += (b.target - b.freq) * glide;
        const float g0 = b.gain;
        b.gain += (b.gainTarget - b.gain) * fade;
        const float gStep = (b.gain - g0) / n;

        for (int k = 0; k < modeCount_; ++k)
        {
            const Mode& m = modes_[k];
            const float modeHz = b.freq * m.ratio;

            // A mode gliding up to the top of the range fades out (and back in) instead of being
            // cut while it rings: the level ramps across the block, it never jumps.
            const float taperTarget = modeHz >= maxModeHz ? 0.0f
                : Clamp01 (std::log2 (maxModeHz / std::max (modeHz, 1.0f)) / kTaperOctaves);
            const float t0 = b.taper[k];
            const float tStep = SlewStep (t0, taperTarget, numFrames, kTaperSlewPerSec, sampleRate_);
            b.taper[k] = t0 + tStep * n;
            if (t0 <= 0.0f && taperTarget <= 0.0f)
            {
                b.reL[k] = b.imL[k] = b.reR[k] = b.imR[k] = 0.0f; // silent all block: drop the ring
                continue;
            }

            const float w = 2.0f * kPi * std::min (modeHz, 0.45f * sampleRate_) / sampleRate_;
            const float rc = m.radius * std::cos (w);
            const float rs = m.radius * std::sin (w);
            const float outScale = m.gain * m.makeup;

            float reL = b.reL[k], imL = b.imL[k], reR = b.reR[k], imR = b.imR[k];
            float g = g0;
            float tp = t0;
            for (int i = 0; i < numFrames; ++i)
            {
                tp += tStep;
                const float nreL = rc * reL - rs * imL + inL[i] * m.inputScale * tp;
                imL = rs * reL + rc * imL;
                reL = nreL;
                const float nreR = rc * reR - rs * imR + inR[i] * m.inputScale * tp;
                imR = rs * reR + rc * imR;
                reR = nreR;

                g += gStep;
                outL[i] += imL * g * outScale * tp;
                outR[i] += imR * g * outScale * tp;
            }

            // Rings decay towards denormals: settle them to exact zero.
            b.reL[k] = std::fabs (reL) < tiny ? 0.0f : reL;
            b.imL[k] = std::fabs (imL) < tiny ? 0.0f : imL;
            b.reR[k] = std::fabs (reR) < tiny ? 0.0f : reR;
            b.imR[k] = std::fabs (imR) < tiny ? 0.0f : imR;
        }
    }

    // Limit the ring to a fraction of how hard the bank was hit. Both sides are peak envelopes
    // (instant rise, slow fall), so the gain moves with the loudness, never inside a cycle of
    // the wave: riding the waveform itself would distort it (crackle).
    float norm = bandNorm0;
    for (int i = 0; i < numFrames; ++i)
    {
        norm += bandNormStep;
        outL[i] *= norm;
        outR[i] *= norm;

        const float x = std::max (std::fabs (inL[i]), std::fabs (inR[i]));
        inputEnv_ = std::max (x, inputEnv_ * envRelease_);

        const float y = std::max (std::fabs (outL[i]), std::fabs (outR[i]));
        outputEnv_ = std::max (y, outputEnv_ * outputEnvRelease_);
        const float allowed = kMaxRingRatio * inputEnv_;
        const float target = outputEnv_ > allowed ? (outputEnv_ > 0.0f ? allowed / outputEnv_ : 0.0f) : 1.0f;
        const float coeff = target < limiterGain_ ? limiterAttack_ : limiterRelease_;
        limiterGain_ = target + coeff * (limiterGain_ - target);

        outL[i] *= limiterGain_;
        outR[i] *= limiterGain_;
    }
    if (inputEnv_ < 1.0e-12f)
        inputEnv_ = 0.0f;
    if (outputEnv_ < 1.0e-12f)
        outputEnv_ = 0.0f;
}

} // namespace overgrow
