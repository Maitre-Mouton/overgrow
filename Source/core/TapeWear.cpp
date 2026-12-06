#include "TapeWear.h"

#include <algorithm>
#include <cmath>

namespace overgrow
{
namespace
{
constexpr float kWowHz = 0.55f;
constexpr float kFlutterHz = 6.8f;
constexpr float kWowMs = 2.2f;      // at amount 1: ~0.75 % (13 cent) pitch sway
constexpr float kFlutterMs = 0.06f;
constexpr float kDriftMs = 1.2f;
constexpr float kDriftSec = 0.7f;   // new drift target this often (smoothed)
constexpr float kMaxHold = 3.5f;    // sample-rate divisor at amount 1 (48 k -> ~14 k)
constexpr float kCrushBlend = 0.7f;
constexpr float kDropoutsPerSec = 0.18f;
constexpr float kAmountSmoothingSec = 0.05f;
constexpr float kEngageSec = 0.03f;   // pass-through <-> worn crossfade

// Bit reduction in the mu-law domain: the step is proportional to the level, so the
// grit rides on loud material and quiet tails stay clean (linear steps turn a fading
// tail into a sparse train of +/-1 LSB pulses, which is crackle).
inline float CrushMuLaw (float x, float levels) noexcept
{
    constexpr float kMu = 255.0f;
    constexpr float kLogMu = 5.5451774f; // ln (1 + 255)
    const float ax = std::min (std::fabs (x), 1.0f);
    const float c = std::log1p (kMu * ax) / kLogMu;
    const float q = std::round (c * levels) / levels;
    const float y = std::expm1 (q * kLogMu) / kMu;
    return x < 0.0f ? -y : y;
}
} // namespace

void TapeWear::Init (float sampleRate, uint32_t seed)
{
    sampleRate_ = sampleRate > 0.0f ? sampleRate : 48000.0f;
    rng_.Seed (seed);

    baseDelay_ = std::max (4u, static_cast<uint32_t> (kBaseDelayMs * 0.001f * sampleRate_));
    wowDepth_ = kWowMs * 0.001f * sampleRate_;
    flutterDepth_ = kFlutterMs * 0.001f * sampleRate_;
    driftDepth_ = kDriftMs * 0.001f * sampleRate_;

    const float maxDelay = static_cast<float> (baseDelay_) + wowDepth_ + flutterDepth_ + driftDepth_ + 4.0f;
    uint32_t size = 16;
    while (static_cast<float> (size) < maxDelay)
        size <<= 1;
    bufL_.assign (size, 0.0f);
    bufR_.assign (size, 0.0f);
    mask_ = size - 1;

    wowRotCos_ = std::cos (2.0f * kPi * kWowHz / sampleRate_);
    wowRotSin_ = std::sin (2.0f * kPi * kWowHz / sampleRate_);
    flutRotCos_ = std::cos (2.0f * kPi * kFlutterHz / sampleRate_);
    flutRotSin_ = std::sin (2.0f * kPi * kFlutterHz / sampleRate_);
    driftCoeff_ = OnePoleCoeff (kDriftSec * 1000.0f, sampleRate_);
    wornMixStep_ = 1.0f / (kEngageSec * sampleRate_);

    Reset();
}

void TapeWear::Reset() noexcept
{
    std::fill (bufL_.begin(), bufL_.end(), 0.0f);
    std::fill (bufR_.begin(), bufR_.end(), 0.0f);
    write_ = 0;
    wowCos_ = flutCos_ = 1.0f;
    wowSin_ = flutSin_ = 0.0f;
    drift_ = driftTarget_ = 0.0f;
    driftCountdown_ = 0;
    holdPhase_ = 0.0f;
    heldL_ = heldR_ = prevHeldL_ = prevHeldR_ = 0.0f;
    ic1L_ = ic2L_ = ic1R_ = ic2R_ = 0.0f;
    toneG_ = -1.0f;
    dropoutCountdown_ = static_cast<uint32_t> (sampleRate_);
    dropoutAge_ = dropoutLength_ = 0;
    amount_ = target_;
    active_ = false;
    wornMix_ = amount_ > 0.0f ? 1.0f : 0.0f;
}

float TapeWear::ToneG (float amount) const noexcept
{
    // Worn tape loses top end: 18 kHz at a touch of wear, ~8 kHz at full.
    const float cutoff = std::min (18000.0f - 10000.0f * amount, 0.45f * sampleRate_);
    return std::tan (kPi * cutoff / sampleRate_);
}

void TapeWear::Process (float* left, float* right, int numFrames) noexcept
{
    if (bufL_.empty())
        return;

    // Block-rate amount smoothing; inside the block the amount is ramped per sample, because it
    // sets the depth of the delay modulation: a read position that jumps at each block boundary
    // (even by a fraction of a sample) is a click.
    const float aStart = amount_;
    const float k = 1.0f - std::exp (-static_cast<float> (numFrames) / (kAmountSmoothingSec * sampleRate_));
    amount_ += (target_ - amount_) * k;
    if (std::fabs (target_ - amount_) < 1.0e-4f)
        amount_ = target_;

    const float a = amount_;
    const float aStep = (a - aStart) / static_cast<float> (std::max (1, numFrames));
    float aNow = aStart;
    const bool wantWorn = a > 0.0f;
    if (wantWorn && ! active_)
    {
        // Coming out of pass-through: start the worn path from a clean state. It is crossfaded
        // in from the pass-through (wornMix_ starts at 0), so the reset itself is never heard.
        ic1L_ = ic2L_ = ic1R_ = ic2R_ = 0.0f;
        toneG_ = -1.0f;
        heldL_ = heldR_ = prevHeldL_ = prevHeldR_ = 0.0f;
        holdPhase_ = 1.0f;
        wornMix_ = 0.0f;
    }
    active_ = wantWorn || wornMix_ > 0.0f;
    const float gEnd = ToneG (a);
    const float gStart = toneG_ < 0.0f ? gEnd : toneG_;
    const float gStep = (gEnd - gStart) / static_cast<float> (std::max (1, numFrames));
    float g = gStart;
    toneG_ = active_ ? gEnd : -1.0f;
    constexpr float kTwoPoleK = 1.41421356f; // 1 / Q, Butterworth
    const float mixStep = wantWorn ? wornMixStep_ : -wornMixStep_;

    const float holdStep = 1.0f / (1.0f + (kMaxHold - 1.0f) * a);
    const float levels = std::exp2 (11.0f - 4.0f * a); // 12 -> 8 bits

    for (int i = 0; i < numFrames; ++i)
    {
        aNow += aStep;
        const float crush = kCrushBlend * aNow;
        bufL_[write_] = left[i];
        bufR_[write_] = right[i];
        write_ = (write_ + 1) & mask_;

        float yl, yr;

        // Exact pass-through (delayed).
        const float dryL = bufL_[(write_ - baseDelay_) & mask_];
        const float dryR = bufR_[(write_ - baseDelay_) & mask_];

        if (! active_)
        {
            yl = dryL;
            yr = dryR;
        }
        else
        {
            // Transport: wow + flutter + drift on the read position.
            float c = wowCos_;
            wowCos_ = c * wowRotCos_ - wowSin_ * wowRotSin_;
            wowSin_ = wowSin_ * wowRotCos_ + c * wowRotSin_;
            c = flutCos_;
            flutCos_ = c * flutRotCos_ - flutSin_ * flutRotSin_;
            flutSin_ = flutSin_ * flutRotCos_ + c * flutRotSin_;

            if (driftCountdown_-- == 0)
            {
                driftTarget_ = rng_.NextBipolar();
                driftCountdown_ = static_cast<uint32_t> (kDriftSec * sampleRate_);
            }
            drift_ = driftTarget_ + driftCoeff_ * (drift_ - driftTarget_);

            const float mod = aNow * (wowDepth_ * wowSin_ + flutterDepth_ * flutSin_ + driftDepth_ * drift_);
            const float delay = static_cast<float> (baseDelay_) + mod;
            const auto whole = static_cast<uint32_t> (delay);
            const float frac = delay - static_cast<float> (whole);
            const uint32_t i0 = (write_ - whole) & mask_;
            const uint32_t i1 = (write_ - whole - 1) & mask_;
            yl = bufL_[i0] + frac * (bufL_[i1] - bufL_[i0]);
            yr = bufR_[i0] + frac * (bufR_[i1] - bufR_[i0]);

            // Lossy: sample-and-hold at a lower rate + fewer bits, blended in.
            holdPhase_ += holdStep;
            if (holdPhase_ >= 1.0f)
            {
                holdPhase_ -= 1.0f;
                prevHeldL_ = heldL_;
                prevHeldR_ = heldR_;
                heldL_ = CrushMuLaw (yl, levels);
                heldR_ = CrushMuLaw (yr, levels);
            }
            const float lofiL = prevHeldL_ + holdPhase_ * (heldL_ - prevHeldL_);
            const float lofiR = prevHeldR_ + holdPhase_ * (heldR_ - prevHeldR_);
            yl += crush * (lofiL - yl);
            yr += crush * (lofiR - yr);

            g += gStep;
            const float t1 = 1.0f / (1.0f + g * (g + kTwoPoleK));
            const float t2 = g * t1;
            const float t3 = g * t2;
            {
                const float v3 = yl - ic2L_;
                const float v1 = t1 * ic1L_ + t2 * v3;
                const float v2 = ic2L_ + t2 * ic1L_ + t3 * v3;
                ic1L_ = 2.0f * v1 - ic1L_;
                ic2L_ = 2.0f * v2 - ic2L_;
                yl = v2;
            }
            {
                const float v3 = yr - ic2R_;
                const float v1 = t1 * ic1R_ + t2 * v3;
                const float v2 = ic2R_ + t2 * ic1R_ + t3 * v3;
                ic1R_ = 2.0f * v1 - ic1R_;
                ic2R_ = 2.0f * v2 - ic2R_;
                yr = v2;
            }

            // Occasional soft dropouts.
            if (dropoutLength_ > 0)
            {
                const float t = static_cast<float> (dropoutAge_) / static_cast<float> (dropoutLength_);
                const float dip = 1.0f - dropoutDepth_ * SinQuarter (kHalfPi * (1.0f - std::fabs (2.0f * t - 1.0f)));
                yl *= dip;
                yr *= dip;
                if (++dropoutAge_ >= dropoutLength_)
                    dropoutLength_ = dropoutAge_ = 0;
            }
            else if (dropoutCountdown_-- == 0)
            {
                dropoutLength_ = static_cast<uint32_t> ((0.04f + 0.11f * rng_.Next01()) * sampleRate_);
                dropoutDepth_ = a * (0.35f + 0.3f * rng_.Next01());
                dropoutAge_ = 0;
                ++dropouts_;
                const float gap = sampleRate_ / (kDropoutsPerSec * std::max (a, 1.0e-3f)) * (0.5f + rng_.Next01());
                dropoutCountdown_ = static_cast<uint32_t> (std::min (gap, 1.0e9f));
            }

            // In and out of pass-through as a crossfade.
            wornMix_ = Clamp01 (wornMix_ + mixStep);
            if (wornMix_ < 1.0f)
            {
                yl = dryL + wornMix_ * (yl - dryL);
                yr = dryR + wornMix_ * (yr - dryR);
            }
        }

        left[i] = yl;
        right[i] = yr;
    }

    if (! wantWorn && wornMix_ <= 0.0f)
        active_ = false;

    // Keep the oscillators on the unit circle.
    float norm = 1.0f / std::sqrt (wowCos_ * wowCos_ + wowSin_ * wowSin_);
    wowCos_ *= norm;
    wowSin_ *= norm;
    norm = 1.0f / std::sqrt (flutCos_ * flutCos_ + flutSin_ * flutSin_);
    flutCos_ *= norm;
    flutSin_ *= norm;
}

} // namespace overgrow
