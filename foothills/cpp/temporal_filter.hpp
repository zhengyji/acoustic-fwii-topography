#ifndef FWII_TEMPORAL_FILTER_HPP
#define FWII_TEMPORAL_FILTER_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fwii {

enum class GaussianResponse { None, FreeSurface, AbsorbingTop };

// Finite-record, zero-phase amplitude low-pass: F = E^T Q^* H Q E.
// E appends zeros to at least twice the record length; E^T crops precisely the
// same samples. H is real/even, so the *cropped* operator is self-adjoint.
// In particular, weighting and a second application of F cannot be replaced
// with one pass using H^2: the intervening crop is part of the operator.
class TemporalLowpass {
public:
    TemporalLowpass(std::size_t nt, double dt, bool enabled = false,
                    double pass_hz = 0.0, double stop_hz = 0.0, bool su = false,
                    GaussianResponse gaussian = GaussianResponse::None, bool gaussian_lowpass = false,
                    double butterworth_hz = 0.0)
        : nt_(nt), dt_(dt), enabled_(enabled || gaussian != GaussianResponse::None || butterworth_hz != 0.0), su_(su),
          gaussian_(gaussian), gaussian_lowpass_(gaussian_lowpass), butterworth_hz_(butterworth_hz), pass_hz_(pass_hz), stop_hz_(stop_hz) {
        if (nt == 0 || !std::isfinite(dt) || dt <= 0.0)
            throw std::invalid_argument("temporal filter requires nt > 0 and finite dt > 0");
        if (!enabled_) return;  // Identity is a literal no-op, not an FFT roundtrip.
        if (butterworth_hz_ != 0.0 && !(butterworth_hz_ > 0.0 && butterworth_hz_ < 0.5 / dt))
            throw std::invalid_argument("Butterworth cutoff must be between zero and Nyquist");
        if (butterworth_hz_ == 0.0 && (gaussian_ == GaussianResponse::None || gaussian_lowpass_) &&
            !(std::isfinite(pass_hz) && std::isfinite(stop_hz) &&
              0.0 < pass_hz && pass_hz < stop_hz && stop_hz < 0.5 / dt))
            throw std::invalid_argument("temporal filter requires 0 < pass_hz < stop_hz < Nyquist");
        if (nt > std::numeric_limits<std::size_t>::max() / 2)
            throw std::overflow_error("temporal filter record is too long");
        nfft_ = 1;
        while (nfft_ < 2 * nt) {
            if (nfft_ > std::numeric_limits<std::size_t>::max() / 2)
                throw std::overflow_error("temporal filter FFT is too long");
            nfft_ *= 2;
        }
        transfer_.resize(nfft_);
        reverse_.resize(nfft_);
        roots_.resize(nfft_ / 2);
        const double pi = std::acos(-1.0);
        std::size_t reversed = 0;
        for (std::size_t k = 0; k < nfft_; ++k) {
            reverse_[k] = reversed;
            std::size_t bit = nfft_ / 2;
            while (bit && (reversed & bit)) { reversed ^= bit; bit /= 2; }
            reversed ^= bit;
            const double frequency = static_cast<double>(std::min(k, nfft_ - k)) /
                                     (static_cast<double>(nfft_) * dt_);
            transfer_[k] = amplitude(frequency);
            if (k < roots_.size()) {
                const double phase = -2.0 * pi * static_cast<double>(k) / static_cast<double>(nfft_);
                roots_[k] = {std::cos(phase), std::sin(phase)};
            }
        }
    }

    bool enabled() const { return enabled_; }
    std::size_t nt() const { return nt_; }
    std::size_t nfft() const { return nfft_; }
    double dt() const { return dt_; }

    double amplitude(double frequency) const {
        if (!enabled_) return 1.0;
        frequency = std::abs(frequency);
        if (butterworth_hz_ > 0.0)
            return 1.0 / std::sqrt(1.0 + std::pow(frequency / butterworth_hz_, 6));
        if (gaussian_ != GaussianResponse::None) {
            const double f = frequency / gaussian_sigma_hz();
            const double g = std::exp(-0.5 * f * f);
            const double shaping = gaussian_ == GaussianResponse::FreeSurface ? g : 1.0 - ab_attenuation * g;
            return gaussian_lowpass_ ? shaping * cosine_lowpass(frequency) : shaping;
        }
        if (su_) {
            const long k=std::lround(frequency*nfft_*dt_), lo=std::lround(pass_hz_*nfft_*dt_), hi=std::lround(stop_hz_*nfft_*dt_);
            if (k<lo) return 1.;
            if (k>hi) return 0.;
            const double s=std::sin(.5*std::acos(-1.)*(hi-k+1)/(hi-lo+2));
            return s*s;
        }
        return cosine_lowpass(frequency);
    }

    // Gather storage is time-major: data[it * nrec + receiver]. At most one
    // nfft-sized complex workspace per OpenMP thread; no dense nt-by-nt matrix.
    void apply_inplace(std::vector<double>& data, int nrec) const {
        if (nrec <= 0 || nt_ > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(nrec) ||
            data.size() != nt_ * static_cast<std::size_t>(nrec))
            throw std::invalid_argument("temporal filter gather shape does not match nt/nrec");
        if (!enabled_) return;
#pragma omp parallel
        {
            std::vector<std::complex<double>> work(nfft_);
#pragma omp for schedule(static)
            for (int receiver = 0; receiver < nrec; ++receiver) {
                std::fill(work.begin(), work.end(), std::complex<double>(0.0, 0.0));
                for (std::size_t it = 0; it < nt_; ++it)
                    work[it] = data[it * static_cast<std::size_t>(nrec) + receiver];
                fft(work, false);
                for (std::size_t k = 0; k < nfft_; ++k) work[k] *= transfer_[k];
                fft(work, true);
                for (std::size_t it = 0; it < nt_; ++it)
                    data[it * static_cast<std::size_t>(nrec) + receiver] = work[it].real();
            }
        }
    }

    void transpose_inplace(std::vector<double>& data, int nr) const { apply_inplace(data,nr); }

    // Reproduce the *cropped* convolution from a different FFT length exactly:
    // only impulse lags -(nt-1)..nt-1 can contribute on a finite record.
    void set_even_impulse(const std::vector<double>& impulse) {
        if (!enabled_ || impulse.size()!=nt_) throw std::invalid_argument("bad convolution kernel");
        std::vector<std::complex<double>> embedded(nfft_);
        embedded[0]=impulse[0];
        for(std::size_t j=1;j<nt_;++j) embedded[j]=embedded[nfft_-j]=impulse[j];
        fft(embedded,false);
        for(std::size_t k=0;k<nfft_;++k) transfer_[k]=embedded[k].real();
    }

    std::string json() const {
        if (!enabled_) return "null";
        std::ostringstream result;
        result << std::setprecision(17);
        if (butterworth_hz_ > 0.0) {
            result << R"({"kind":"butterworth3_lowpass","order":3,"cutoff_hz":)" << butterworth_hz_;
        } else if (gaussian_ != GaussianResponse::None) {
            result << "{\"kind\":\"" << (gaussian_lowpass_ ? "fs_ab_gaussian_lowpass_v1" : "fs_ab_gaussian_smooth_v1")
                   << "\",\"boundary\":\""
                   << (gaussian_ == GaussianResponse::FreeSurface ? "FS" : "AB")
                   << "\",\"sigma_hz\":" << gaussian_sigma_hz();
            if (gaussian_lowpass_) result << ",\"pass_hz\":" << pass_hz_ << ",\"stop_hz\":" << stop_hz_;
            if (gaussian_ == GaussianResponse::AbsorbingTop)
                result << ",\"low_frequency_attenuation\":" << ab_attenuation;
        } else {
            result << "{\"kind\":\"" << (su_?"vz_window_su_lowpass":"zero_padded_raised_cosine_lowpass")
                   << "\",\"pass_hz\":" << pass_hz_ << ",\"stop_hz\":" << stop_hz_;
        }
        result << ",\"nfft\":" << nfft_
               << ",\"nt\":" << nt_ << ",\"dt\":" << dt_
               << ",\"self_adjoint\":true}";
        return result.str();
    }

private:
    double cosine_lowpass(double frequency) const {
        if (frequency <= pass_hz_) return 1.0;
        if (frequency >= stop_hz_) return 0.0;
        return 0.5 * (1.0 + std::cos(std::acos(-1.0) *
                                   (frequency - pass_hz_) / (stop_hz_ - pass_hz_)));
    }

    static constexpr double ab_attenuation = 0.899;
    double gaussian_sigma_hz() const {
        return gaussian_ == GaussianResponse::FreeSurface ? 18.252 : 12.045;
    }

    void fft(std::vector<std::complex<double>>& values, bool inverse) const {
        for (std::size_t k = 0; k < nfft_; ++k)
            if (k < reverse_[k]) std::swap(values[k], values[reverse_[k]]);
        for (std::size_t length = 2; length <= nfft_;) {
            const std::size_t half = length / 2, stride = nfft_ / length;
            for (std::size_t start = 0; start < nfft_; start += length) {
                for (std::size_t j = 0; j < half; ++j) {
                    const auto root = inverse ? std::conj(roots_[j * stride]) : roots_[j * stride];
                    const auto even = values[start + j];
                    const auto odd = values[start + j + half] * root;
                    values[start + j] = even + odd;
                    values[start + j + half] = even - odd;
                }
            }
            if (length == nfft_) break;  // Avoid size_t overflow at the final stage.
            length *= 2;
        }
        if (inverse)
            for (auto& value : values) value /= static_cast<double>(nfft_);
    }

    std::size_t nt_, nfft_ = 0;
    double dt_;
    bool enabled_, su_;
    GaussianResponse gaussian_;
    bool gaussian_lowpass_;
    double butterworth_hz_, pass_hz_, stop_hz_;
    std::vector<double> transfer_;
    std::vector<std::size_t> reverse_;
    std::vector<std::complex<double>> roots_;
};

struct TemporalMisfit {
    double objective = 0.0, data_norm = 0.0;
    double raw_objective = 0.0, raw_data_norm = 0.0;
    double raw_unweighted_objective = 0.0, raw_unweighted_data_norm = 0.0;
    double weight_squared_sum = 0.0;
};

// Diagonal W. Compact O(nt + near*n_early) storage, not an nt*nrec mask.
struct VzWindow {
    std::vector<double> tail;
    std::vector<std::pair<int,std::vector<double>>> early;
    void apply(std::vector<double>& d, int nr) const {
        if (tail.empty()) return;
        const auto start=d.size()/nr-tail.size();
        for (const auto& entry: early)
            for (std::size_t t=0;t<entry.second.size();++t) d[t*nr+entry.first]*=entry.second[t];
        for (std::size_t i=0;i<tail.size();++i)
            for (int j=0;j<nr;++j) d[(start+i)*nr+j]*=tail[i];
    }
};

// Reuse synthetic as the adjoint source and observed as filtered observed data.
// The wave-equation adjoint already supplies the dt factor and residual sign;
// its input here is F^T W^2 F (observed - synthetic), *without* an extra dt.
template<class Filter>
inline TemporalMisfit filtered_temporal_misfit(
    const Filter& filter, std::vector<double>& synthetic,
    std::vector<double>& observed, const std::vector<double>& weights, int nrec,
    const VzWindow& pre_window = {}, std::vector<double>* trace_energies = nullptr) {
    if (synthetic.size() != observed.size() ||
        (!weights.empty() && weights.size() != synthetic.size()))
        throw std::invalid_argument("temporal misfit gather/weight sizes differ");
    TemporalMisfit stats;
    for (std::size_t i = 0; i < synthetic.size(); ++i) {
        const double raw = observed[i] - synthetic[i];
        const double weight = weights.empty() ? 1.0 : weights[i];
        if (!std::isfinite(raw) || !std::isfinite(observed[i]) || !std::isfinite(weight))
            throw std::runtime_error("nonfinite temporal misfit data/weights");
        const double w2 = weight * weight;
        stats.raw_objective += w2 * raw * raw;
        stats.raw_data_norm += w2 * observed[i] * observed[i];
        stats.raw_unweighted_objective += raw * raw;
        stats.raw_unweighted_data_norm += observed[i] * observed[i];
        stats.weight_squared_sum += w2;
        synthetic[i] = raw;
    }
    stats.raw_objective *= 0.5 * filter.dt();
    stats.raw_data_norm *= filter.dt();
    stats.raw_unweighted_objective *= 0.5 * filter.dt();
    stats.raw_unweighted_data_norm *= filter.dt();
    pre_window.apply(synthetic,nrec);
    pre_window.apply(observed,nrec);
    filter.apply_inplace(synthetic, nrec);
    filter.apply_inplace(observed, nrec);
    // Per receiver: [residual energy, observed energy] before the adjoint
    // filter. Their sums reproduce 2*objective and data_norm, respectively.
    if (trace_energies) trace_energies->assign(2u * nrec, 0.0);
    for (std::size_t i = 0; i < synthetic.size(); ++i) {
        const double weight = weights.empty() ? 1.0 : weights[i];
        const double w2 = weight * weight;
        const double residual_energy = w2 * synthetic[i] * synthetic[i];
        const double observed_energy = w2 * observed[i] * observed[i];
        stats.objective += residual_energy;
        stats.data_norm += observed_energy;
        if (trace_energies) {
            const auto j = 2 * (i % nrec);
            (*trace_energies)[j] += residual_energy;
            (*trace_energies)[j+1] += observed_energy;
        }
        synthetic[i] *= w2;
    }
    if (trace_energies)
        for (auto& energy : *trace_energies) energy *= filter.dt();
    stats.objective *= 0.5 * filter.dt();
    stats.data_norm *= filter.dt();
    filter.transpose_inplace(synthetic, nrec);  // Exact transpose, including cropping.
    pre_window.apply(synthetic,nrec);  // (F W)^T = W F
    return stats;
}

}  // namespace fwii
#endif
