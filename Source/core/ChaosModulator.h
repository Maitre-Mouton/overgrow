#pragma once

#include "DspMath.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace overgrow
{

/**
    Safety net on the effects bus (never on the dry guitar): a smooth gain rider
    plus a soft clip, so whatever the knobs do, the effects never come out louder
    than kCeiling (-1.06 dBFS). It looks ~1.5 ms ahead (the effects come out that
    much later), so the gain is down before a peak arrives and onsets are not
    clipped. Below kKnee (-1.4 dBFS) samples pass bit-exact (just delayed), so at
    ordinary levels it is not there at all. Never lets a NaN through.
*/
class SafetyLimiter
{
public:
    static constexpr float kKnee = 0.85f;
    static constexpr float kCeiling = 0.885f;
    static constexpr float kTarget = 0.8f; // where the gain rider aims once it is engaged
    static constexpr int kMaxLookahead = 256; // samples (power of two)

    void Init (float sampleRate) noexcept
    {
        // Look-ahead limiter: the effects are delayed by ~1.5 ms and the gain starts moving as soon
        // as a peak enters, so it has arrived by the time the peak comes out. The gain follows a
        // peak envelope (instant rise, held 10 ms, then a 50 ms fall), never the waveform itself,
        // and it goes through two smoothing stages, so its curve has no corners: a gain that moves
        // within a cycle of the wave, a kink in the gain curve, or a clipper hit by every onset, crackles.
        lookahead_ = std::max (1, std::min (kMaxLookahead - 1, static_cast<int> (0.0015f * sampleRate)));
        hold_ = std::max (lookahead_, static_cast<int> (0.01f * sampleRate));
        attack_ = std::exp (-6.0f / static_cast<float> (lookahead_)); // two stages: ~98 % of the way within the look-ahead
        release_ = std::exp (-1.0f / (0.08f * sampleRate));
        envRelease_ = std::exp (-1.0f / (0.05f * sampleRate));
        Reset();
    }

    void Reset() noexcept
    {
        gain_ = gainStage_ = 1.0f;
        minGain_ = 1.0f;
        env_ = 0.0f;
        holdLeft_ = 0;
        bufL_.fill (0.0f);
        bufR_.fill (0.0f);
        write_ = 0;
    }

    /** In place, stereo-linked. The output is the input delayed by Latency() samples. */
    void Process (float* left, float* right, int numFrames) noexcept
    {
        constexpr uint32_t mask = kMaxLookahead - 1;
        for (int i = 0; i < numFrames; ++i)
        {
            float l = left[i], r = right[i];
            const float peak = std::max (std::fabs (l), std::fabs (r));
            if (! std::isfinite (peak))
            {
                l = r = 0.0f; // never let a NaN through
            }
            else if (peak >= env_)
            {
                env_ = peak;
                holdLeft_ = hold_;
            }
            else if (holdLeft_ > 0)
            {
                --holdLeft_;
            }
            else
            {
                env_ *= envRelease_;
            }
            bufL_[write_] = l;
            bufR_[write_] = r;
            const uint32_t read = (write_ - static_cast<uint32_t> (lookahead_)) & mask;
            write_ = (write_ + 1) & mask;

            if (gain_ == 1.0f && gainStage_ == 1.0f && env_ <= kKnee)
            {
                left[i] = bufL_[read]; // the usual case: untouched (just delayed)
                right[i] = bufR_[read];
                continue;
            }
            // Aim a little under the knee, so the soft clip stays a last resort.
            const float target = env_ > kTarget ? kTarget / env_ : 1.0f;
            gainStage_ = target + (target < gainStage_ ? attack_ : release_) * (gainStage_ - target);
            gain_ = gainStage_ + (gainStage_ < gain_ ? attack_ : release_) * (gain_ - gainStage_);
            if (gain_ > 0.999999f && gainStage_ > 0.999999f)
                gain_ = gainStage_ = 1.0f;
            minGain_ = std::min (minGain_, gain_);
            left[i] = SoftClip (bufL_[read] * gain_);
            right[i] = SoftClip (bufR_[read] * gain_);
        }
        if (env_ < 1.0e-9f)
            env_ = 0.0f;
    }

    int Latency() const noexcept { return lookahead_; }

    /** Lowest gain since the last call (1 = untouched). */
    float TakeMinGain() noexcept
    {
        const float g = minGain_;
        minGain_ = gain_;
        return g;
    }

private:
    static float SoftClip (float x) noexcept
    {
        const float a = std::fabs (x);
        if (a <= kKnee)
            return x;
        constexpr float range = kCeiling - kKnee;
        const float y = kKnee + range * std::tanh ((a - kKnee) / range);
        return x < 0.0f ? -y : y;
    }

    float attack_ = 0.0f, release_ = 0.0f, gain_ = 1.0f, gainStage_ = 1.0f, minGain_ = 1.0f;
    float env_ = 0.0f, envRelease_ = 0.0f;
    int lookahead_ = 1, hold_ = 1, holdLeft_ = 0;
    std::array<float, kMaxLookahead> bufL_ {}, bufR_ {};
    uint32_t write_ = 0;
};

/**
    The "Fuck It Up" knob: mischief on top of the knobs the user set (never
    written back to them).

        - Random walks ("lanes"): each lane holds a random target and glides to it,
          then picks another. The knob sets how far they reach (depth) and how often
          they move (every ~5 s near 0, every ~0.7 s at full). The engine adds
          depth * lane to the user's tune, wear, grains, swells, whistles, pad,
          reverb, nature EQ, field-recording pace, call rate, hit pitch spread and
          swell length.
        - Glitch events, rare and only higher up the knob (each has its own
          threshold): a field recording swapped out, a burst of calls, a storm of
          grains, a stutter (the last slice of the effects repeated), a tape stop
          (the effects slow down to a halt, pitch diving, then come back), a
          resonant filter sweep. Every change glides or crossfades: no clicks.

    At 0 (once the knob has settled and the last event has finished) it is
    completely idle and the engine sounds exactly as without it. It has its own
    random generator, so it never disturbs the engine's.

    Threading: Init() allocates (the stutter/tape history). Advance() and
    ProcessAudio() run on the audio thread and never allocate.
*/
class ChaosModulator
{
public:
    enum Lane : int
    {
        kTune, kWear, kGrains, kSwells, kWhistles, kPad, kSpace, kGuitarSend, kWildlife,
        kLowCut, kLow, kMid, kHigh, kBedPace, kHitSpread, kReverse, kNumLanes
    };

    enum class Event : uint8_t { None = 0, BedSwap, CallBurst, GrainStorm, Stutter, TapeStop, FilterSweep };
    static constexpr int kNumEvents = 7;

    void Init (float sampleRate, uint32_t seed)
    {
        sampleRate_ = sampleRate > 0.0f ? sampleRate : 48000.0f;
        seed_ = seed;
        uint32_t size = 1;
        while (size < static_cast<uint32_t> (2.5f * sampleRate_))
            size <<= 1;
        histL_.assign (size, 0.0f);
        histR_.assign (size, 0.0f);
        mask_ = size - 1;
        Reset();
    }

    void Reset() noexcept
    {
        rng_.Seed (seed_ != 0 ? seed_ : 0xC4A05u);
        depth_ = 0.0f;
        active_ = false;
        for (auto& lane : lanes_)
            lane = {};
        for (auto& c : cooldown_)
            c = 0;
        swapPending_ = false;
        swapLayer_ = 0;
        swapTimer_ = burstTimer_ = stormTimer_ = 0;
        fx_ = Event::None;
        fxPos_ = 0;
        std::fill (histL_.begin(), histL_.end(), 0.0f);
        std::fill (histR_.begin(), histR_.end(), 0.0f);
        write_ = 0;
        eventCount_ = 0;
        lastEvent_ = Event::None;
        glow_ = 0.0f;
    }

    /** Control rate, once per chunk before rendering. `amount` is the knob, 0..1. */
    void Advance (float amount, int numFrames) noexcept
    {
        amount = Clamp01 (amount);
        const float sec = static_cast<float> (numFrames) / sampleRate_;
        depth_ += (amount - depth_) * (1.0f - std::exp (-sec / (amount > depth_ ? 0.3f : 1.0f)));
        if (std::fabs (amount - depth_) < 1.0e-4f)
            depth_ = amount;

        swapTimer_ = std::max<int64_t> (0, swapTimer_ - numFrames);
        burstTimer_ = std::max<int64_t> (0, burstTimer_ - numFrames);
        stormTimer_ = std::max<int64_t> (0, stormTimer_ - numFrames);
        glow_ *= std::exp (-sec / 0.6f);

        if (depth_ <= 0.0f && ! Busy())
        {
            if (active_)
            {
                for (auto& lane : lanes_)
                    lane = {};
                glow_ = 0.0f;
                active_ = false;
            }
            return;
        }
        active_ = true;
        const float d = depth_;

        // Random walks.
        const float meanSec = 5.0f - 4.3f * std::pow (d, 0.8f);
        for (auto& lane : lanes_)
        {
            lane.countdown -= numFrames;
            if (lane.countdown <= 0)
            {
                lane.target = rng_.NextBipolar();
                const float interval = meanSec * (0.5f + rng_.Next01());
                lane.countdown = static_cast<int64_t> (interval * sampleRate_);
                lane.glideSec = interval * (0.6f - 0.25f * d);
                if (d > 0.6f && rng_.Next01() < 0.25f * d)
                    lane.glideSec = 0.15f; // a sudden lurch, still a glide
                lane.glideSec = std::max (0.15f, lane.glideSec);
            }
            lane.value += (lane.target - lane.value) * (1.0f - std::exp (-sec / lane.glideSec));
        }

        // Glitch events: rare, each only above its own point on the knob.
        static constexpr float kRate[kNumEvents] = { 0.0f, 1.0f / 9.0f, 1.0f / 9.0f, 1.0f / 10.0f, 1.0f / 7.0f, 1.0f / 14.0f, 1.0f / 8.0f };
        static constexpr float kStart[kNumEvents] = { 1.0f, 0.25f, 0.2f, 0.35f, 0.4f, 0.55f, 0.3f };
        for (int e = 1; e < kNumEvents; ++e)
        {
            if (cooldown_[e] > 0)
            {
                cooldown_[e] -= numFrames;
                continue;
            }
            const float over = Clamp01 ((d - kStart[e]) / (1.0f - kStart[e]));
            const float rate = kRate[e] * over * std::sqrt (over);
            if (rate > 0.0f && rng_.Next01() < rate * sec)
                Start (static_cast<Event> (e), d);
        }
        if (fx_ != Event::None)
            glow_ = std::max (glow_, 0.8f);
        glow_ = std::max ({ glow_, CallBurst(), GrainStorm(), swapTimer_ > 0 ? 0.5f : 0.0f });
    }

    bool Active() const noexcept { return active_; }
    float Depth() const noexcept { return depth_; }
    float LaneValue (int lane) const noexcept { return lanes_[lane].value; }

    /** 0..1, for UIs: how wild it is right now (the knob, plus a flare during events). */
    float Activity() const noexcept { return active_ ? Clamp01 (0.75f * depth_ + 0.45f * glow_) : 0.0f; }
    uint32_t EventCount() const noexcept { return eventCount_; }
    Event LastEvent() const noexcept { return lastEvent_; }
    Event RunningFx() const noexcept { return fx_; }

    /** A field-recording layer (0 or 1) should move on now. Consumed by the call. */
    bool TakeBedSwap (int& layer) noexcept
    {
        if (! swapPending_)
            return false;
        swapPending_ = false;
        layer = swapLayer_;
        return true;
    }
    /** While a swap is under way, crossfades are kept short (but never abrupt). */
    bool BedSwapWindow() const noexcept { return swapTimer_ > 0; }
    /** 0..1 (rises and falls) while a burst of calls is on. */
    float CallBurst() const noexcept { return Envelope (burstTimer_, burstLength_); }
    /** 0..1 while the grains go wild. */
    float GrainStorm() const noexcept { return Envelope (stormTimer_, stormLength_); }

    /** Audio rate, on the finished effects bus (in place): stutter, tape stop, filter
        sweep. Untouched (not even read) while idle. */
    void ProcessAudio (float* left, float* right, int numFrames) noexcept
    {
        if (! active_)
            return;
        for (int i = 0; i < numFrames; ++i)
        {
            histL_[write_ & mask_] = left[i];
            histR_[write_ & mask_] = right[i];
            switch (fx_)
            {
                case Event::Stutter:     StutterSample (left[i], right[i]); break;
                case Event::TapeStop:    TapeStopSample (left[i], right[i]); break;
                case Event::FilterSweep: SweepSample (left[i], right[i]); break;
                case Event::None:
                case Event::BedSwap:
                case Event::CallBurst:
                case Event::GrainStorm:  break;
            }
            ++write_;
        }
    }

private:
    struct Walk
    {
        float value = 0.0f, target = 0.0f, glideSec = 1.0f;
        int64_t countdown = 0;
    };

    bool Busy() const noexcept { return fx_ != Event::None || swapTimer_ > 0 || burstTimer_ > 0 || stormTimer_ > 0; }

    static float Envelope (int64_t timer, int64_t length) noexcept
    {
        if (timer <= 0 || length <= 0)
            return 0.0f;
        const float t = 1.0f - static_cast<float> (timer) / static_cast<float> (length);
        return std::sin (kPi * t);
    }

    int64_t Samples (float seconds) const noexcept { return static_cast<int64_t> (seconds * sampleRate_); }

    void Start (Event e, float d) noexcept
    {
        const bool isFx = e == Event::Stutter || e == Event::TapeStop || e == Event::FilterSweep;
        if (isFx && fx_ != Event::None)
            return;

        switch (e)
        {
            case Event::BedSwap:
                swapPending_ = true;
                swapLayer_ = static_cast<int> (rng_.NextInt (2));
                swapTimer_ = Samples (2.5f);
                cooldown_[static_cast<int> (e)] = Samples (6.0f);
                break;
            case Event::CallBurst:
                burstLength_ = burstTimer_ = Samples (1.5f + 2.0f * rng_.Next01());
                cooldown_[static_cast<int> (e)] = burstLength_ + Samples (3.0f);
                break;
            case Event::GrainStorm:
                stormLength_ = stormTimer_ = Samples (1.5f + 1.5f * rng_.Next01());
                cooldown_[static_cast<int> (e)] = stormLength_ + Samples (3.0f);
                break;
            case Event::Stutter:
            {
                static constexpr float kSlices[] = { 0.06f, 0.09f, 0.125f, 0.18f, 0.25f };
                sliceLen_ = static_cast<uint32_t> (kSlices[rng_.NextInt (5)] * sampleRate_);
                const uint32_t repeats = 3 + rng_.NextInt (6);
                fxLength_ = std::min (sliceLen_ * repeats, static_cast<uint32_t> (2.0f * sampleRate_));
                sliceStart_ = write_ - sliceLen_;
                repGain_ = 1.0f;
                break;
            }
            case Event::TapeStop:
                spinLen_ = static_cast<uint32_t> ((0.4f + 0.7f * rng_.Next01()) * sampleRate_);
                holdLen_ = static_cast<uint32_t> ((0.12f + 0.3f * rng_.Next01()) * sampleRate_);
                fadeLen_ = static_cast<uint32_t> (0.03f * sampleRate_);
                fxLength_ = spinLen_ + holdLen_ + fadeLen_;
                delay_ = 0.0f;
                break;
            case Event::FilterSweep:
            {
                lowpass_ = rng_.Next01() < 0.6f;
                const float nyquistSafe = 0.45f * sampleRate_;
                sweepFrom_ = std::log2 (lowpass_ ? std::min (18000.0f, nyquistSafe) : 25.0f);
                sweepTo_ = std::log2 (lowpass_ ? 250.0f + 450.0f * rng_.Next01() : 1200.0f + 1300.0f * rng_.Next01());
                k_ = 1.0f / (1.0f + 1.2f * rng_.Next01()); // Q 1 .. 2.2
                fxLength_ = static_cast<uint32_t> ((1.2f + 1.8f * rng_.Next01()) * sampleRate_);
                for (auto& s : svf_)
                    s = {};
                break;
            }
            case Event::None: return;
        }

        if (isFx)
        {
            fx_ = e;
            fxPos_ = 0;
            // Not two glitches back to back: a gap that shrinks as the knob goes up.
            const auto gap = static_cast<int64_t> (fxLength_) + Samples (4.0f - 2.8f * d);
            for (Event other : { Event::Stutter, Event::TapeStop, Event::FilterSweep })
                cooldown_[static_cast<int> (other)] = std::max (cooldown_[static_cast<int> (other)], gap);
        }
        ++eventCount_;
        lastEvent_ = e;
        glow_ = 1.0f;
    }

    /** Fade weight of the effect against the live signal: ramps in and out. */
    float Mix (uint32_t inLen, uint32_t outLen) const noexcept
    {
        if (fxPos_ < inLen)
            return static_cast<float> (fxPos_) / static_cast<float> (inLen);
        if (fxPos_ + outLen > fxLength_)
            return static_cast<float> (fxLength_ - fxPos_) / static_cast<float> (outLen);
        return 1.0f;
    }

    void Finish() noexcept
    {
        if (++fxPos_ >= fxLength_)
            fx_ = Event::None;
    }

    void StutterSample (float& l, float& r) noexcept
    {
        const uint32_t k = fxPos_ % sliceLen_;
        if (k == 0 && fxPos_ > 0)
            repGain_ *= 0.88f;
        // Each repeat fades in and out over a few ms: a chop, never a click.
        const auto edge = static_cast<float> (std::max<uint32_t> (1, static_cast<uint32_t> (0.003f * sampleRate_)));
        const float w = std::min ({ 1.0f, static_cast<float> (k) / edge, static_cast<float> (sliceLen_ - k) / edge }) * repGain_;
        const float m = Mix (static_cast<uint32_t> (0.004f * sampleRate_), static_cast<uint32_t> (0.01f * sampleRate_));
        const uint32_t at = (sliceStart_ + k) & mask_;
        l += (histL_[at] * w - l) * m;
        r += (histR_[at] * w - r) * m;
        Finish();
    }

    void TapeStopSample (float& l, float& r) noexcept
    {
        if (fxPos_ < spinLen_)
        {
            // The tape slows to a halt: the read head falls behind, pitch dives.
            const float t = static_cast<float> (fxPos_) / static_cast<float> (spinLen_);
            const float speed = (1.0f - t) * (1.0f - t);
            const auto di = static_cast<uint32_t> (delay_);
            const float frac = delay_ - static_cast<float> (di);
            const uint32_t a = (write_ - di) & mask_, b = (write_ - di - 1) & mask_;
            const float g = t < 0.6f ? 1.0f : (1.0f - t) / 0.4f;
            l = (histL_[a] + (histL_[b] - histL_[a]) * frac) * g;
            r = (histR_[a] + (histR_[b] - histR_[a]) * frac) * g;
            delay_ += 1.0f - speed;
        }
        else if (fxPos_ < spinLen_ + holdLen_)
        {
            l = r = 0.0f;
        }
        else
        {
            const float m = static_cast<float> (fxPos_ - spinLen_ - holdLen_) / static_cast<float> (fadeLen_);
            l *= m;
            r *= m;
        }
        Finish();
    }

    void SweepSample (float& l, float& r) noexcept
    {
        if ((fxPos_ & 15u) == 0)
        {
            const float u = std::sin (kPi * static_cast<float> (fxPos_) / static_cast<float> (fxLength_));
            const float hz = std::exp2 (sweepFrom_ + (sweepTo_ - sweepFrom_) * u);
            const float g = std::tan (kPi * std::min (hz, 0.45f * sampleRate_) / sampleRate_);
            a1_ = 1.0f / (1.0f + g * (g + k_));
            a2_ = g * a1_;
            a3_ = g * a2_;
        }
        const float m = Mix (static_cast<uint32_t> (0.02f * sampleRate_), static_cast<uint32_t> (0.02f * sampleRate_));
        float* io[2] = { &l, &r };
        for (int ch = 0; ch < 2; ++ch)
        {
            auto& s = svf_[ch];
            const float x = *io[ch];
            const float v3 = x - s.ic2;
            const float v1 = a1_ * s.ic1 + a2_ * v3;
            const float v2 = s.ic2 + a2_ * s.ic1 + a3_ * v3;
            s.ic1 = 2.0f * v1 - s.ic1;
            s.ic2 = 2.0f * v2 - s.ic2;
            const float y = lowpass_ ? v2 : x - k_ * v1 - v2;
            *io[ch] = x + (y - x) * m;
        }
        Finish();
    }

    float sampleRate_ = 48000.0f;
    uint32_t seed_ = 0;
    Rng rng_;
    float depth_ = 0.0f;
    bool active_ = false;
    Walk lanes_[kNumLanes] {};
    int64_t cooldown_[kNumEvents] {};

    bool swapPending_ = false;
    int swapLayer_ = 0;
    int64_t swapTimer_ = 0;
    int64_t burstTimer_ = 0, burstLength_ = 0;
    int64_t stormTimer_ = 0, stormLength_ = 0;

    // Audio glitches
    Event fx_ = Event::None;
    uint32_t fxPos_ = 0, fxLength_ = 0;
    std::vector<float> histL_, histR_;
    uint32_t mask_ = 0, write_ = 0;
    uint32_t sliceStart_ = 0, sliceLen_ = 1;
    float repGain_ = 1.0f;
    uint32_t spinLen_ = 1, holdLen_ = 0, fadeLen_ = 1;
    float delay_ = 0.0f;
    struct Svf { float ic1 = 0.0f, ic2 = 0.0f; };
    Svf svf_[2] {};
    bool lowpass_ = true;
    float sweepFrom_ = 0.0f, sweepTo_ = 0.0f, k_ = 1.0f, a1_ = 0.0f, a2_ = 0.0f, a3_ = 0.0f;

    uint32_t eventCount_ = 0;
    Event lastEvent_ = Event::None;
    float glow_ = 0.0f;
};

} // namespace overgrow
