#include "TeleopCommand.h"
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

TeleopCommand::TeleopCommand(const Params& params, const std::vector<float>& motor_ids, const Eigen::VectorXf& default_q)
: p_(params), q_default_(default_q)
{
    for(auto m : motor_ids) {
        const int id = static_cast<int>(std::lround(m));
        if(id < 0 || id >= 29) throw std::runtime_error("Teleop command: joint_ids_map must hold motor ids 0..28");
        motor_ids_.push_back(id);
    }
    if(default_q.size() != (int)motor_ids_.size()) {
        throw std::runtime_error("Teleop command: default_joint_pos must have one angle per joint_ids_map entry");
    }
    q = q_stream_ = q_from_ = q_default_;
    dq = Eigen::VectorXf::Zero(q_default_.size());

    sub_ = std::make_shared<unitree::robot::ChannelSubscriber<MimicObs_>>(p_.topic);
    sub_->InitChannel([this](const void* msg) {
        std::lock_guard<std::mutex> lock(mtx_);
        latest_ = *static_cast<const MimicObs_*>(msg);
        received_++;
        last_rx_ = std::chrono::steady_clock::now();
    }, 1);
    spdlog::info("Teleop command: listening on {} (stale after {:.0f} ms, blends {:.1f} s)", p_.topic, p_.stale_ms, p_.blend_s);
}

void TeleopCommand::reset(const Eigen::VectorXf& q_measured)
{
    q = q_from_ = q_measured;
    q_stream_ = q_default_;
    dq.setZero();
    roll = pitch = yaw = 0.0f;
    roll_from_ = pitch_from_ = roll_stream_ = pitch_stream_ = 0.0f;
    root = Eigen::Quaternionf::Identity();
    fresh = streaming = false;
    blend = 0.0f;
    blend_time_ = p_.entry_s;
    first_ = true;
}

void TeleopCommand::step(float dt)
{
    // the newest frame
    MimicObs_ m;
    long n = 0;
    std::chrono::steady_clock::time_point t_rx;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        m = latest_;
        n = received_;
        t_rx = last_rx_;
    }
    frames = n;
    stamp_us = m.timestamp_us();
    age_ms = n > 0 ? std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_rx).count() : -1.0f;
    const auto& a = m.action_mimic();
    const bool finite = std::all_of(a.begin(), a.end(), [](float v) { return std::isfinite(v); });
    fresh = n > 0 && m.timestamp_us() != 0 && age_ms <= p_.stale_ms && finite;

    float yaw_rate = 0.0f;
    if(fresh) {
        for(size_t i = 0; i < motor_ids_.size(); i++) q_stream_[i] = a[6 + motor_ids_[i]];
        roll_stream_ = a[3];
        pitch_stream_ = a[4];
        yaw_rate = std::clamp(a[5], -p_.yaw_rate_max, p_.yaw_rate_max);
    }

    // a new target: blend to it from where the command is now
    if(fresh != streaming && !first_) {
        streaming = fresh;
        q_from_ = q;
        roll_from_ = roll;
        pitch_from_ = pitch;
        blend = 0.0f;
        blend_time_ = p_.blend_s;
        spdlog::info("Teleop command: stream {} -> blending to {}", fresh ? "fresh" : "stale", fresh ? "the stream" : "the default pose");
    } else if(first_ && fresh) {
        streaming = true;  // the entry blend goes straight to the stream
    }
    blend = std::min(1.0f, blend + dt / std::max(blend_time_, 1e-3f));

    const Eigen::VectorXf& q_target = streaming ? q_stream_ : q_default_;
    const Eigen::VectorXf q_new = (1.0f - blend) * q_from_ + blend * q_target;
    roll = (1.0f - blend) * roll_from_ + blend * (streaming ? roll_stream_ : 0.0f);
    pitch = (1.0f - blend) * pitch_from_ + blend * (streaming ? pitch_stream_ : 0.0f);
    if(streaming) yaw = std::remainder(yaw + blend * yaw_rate * dt, 2.0f * static_cast<float>(M_PI));
    root = Eigen::AngleAxisf(yaw, Eigen::Vector3f::UnitZ())
         * Eigen::AngleAxisf(pitch, Eigen::Vector3f::UnitY())
         * Eigen::AngleAxisf(roll, Eigen::Vector3f::UnitX());

    if(first_ || dt <= 0.0f) {
        dq.setZero();
    } else {
        dq = ((q_new - q) / dt).cwiseMax(-p_.dq_max).cwiseMin(p_.dq_max);
    }
    q = q_new;
    first_ = false;
}
