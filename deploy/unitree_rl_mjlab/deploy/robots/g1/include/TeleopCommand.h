#pragma once
// The live command from a teleoperation stream. A bridge process (not part of this repository) publishes one
// MimicObs_ frame on DDS topic rt/mimic_obs about every 10 ms:
//   action_mimic = [vx, vy, z, roll, pitch, yaw_vel, 29 joint angles in motor order], timestamp_us (0 = stale)
// Each policy tick this turns the newest frame into what State_SafeRecovery otherwise reads from a motion file:
//   q     the 23 joint angles the policy drives (motors joint_ids_map: legs, waist, shoulders, elbows)
//   dq    their speeds: the change of q since the last tick over dt, clamped to +-dq_max
//   root  the pelvis orientation Rz(yaw) Ry(pitch) Rx(roll), yaw summed from yaw_vel * dt
// State_SafeRecovery builds the command torso from root and the three waist angles, as it does for a motion file.
//
// Fresh or stale: a frame is stale when timestamp_us is 0, a number in it is not finite, or no frame came for
// stale_ms. The command follows one of two targets:
//   stream  the newest fresh frame (q, roll, pitch; yaw keeps summing yaw_vel)
//   hold    the default pose: deploy.yaml default_joint_pos, pelvis upright, heading kept where it is
// Whenever the target changes, the command blends from where it is to the new target over blend_s (a linear blend
// toward a target that may keep moving), so it never jumps. At state entry it starts at the measured joint angles and
// blends to the first target (entry_s).
// Not used: vx, vy and z (the policy reads no root position or speed) and the six wrist angles (the wrists are braced).
// Smoothing of the operator's command belongs in the bridge. The policy's actions and the latch are never smoothed.

#include "mimic_obs/MimicObs_.hpp"
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <Eigen/Dense>
#include <chrono>
#include <mutex>
#include <string>
#include <vector>

class TeleopCommand
{
public:
    struct Params
    {
        std::string topic = "rt/mimic_obs";
        float stale_ms = 200.0f;      // no frame for this long = stale
        float blend_s = 1.0f;         // blend time when the target changes (stream <-> hold)
        float entry_s = 1.0f;         // blend time at state entry, from the measured pose
        float dq_max = 10.0f;         // rad/s; 99.9% of the training clips' joint speeds are below 10.5
        float yaw_rate_max = 3.0f;    // rad/s
    };

    TeleopCommand(const Params& params, const std::vector<float>& motor_ids, const Eigen::VectorXf& default_q);

    void reset(const Eigen::VectorXf& q_measured);  // at state entry: start from the measured joint angles
    void step(float dt);                            // one policy tick

    // the command (the policy's joint order)
    Eigen::Quaternionf root = Eigen::Quaternionf::Identity();
    Eigen::VectorXf q, dq;

    // for the log
    bool fresh = false;      // this tick's frame was fresh
    bool streaming = false;  // the target is the stream (else the default pose)
    float blend = 1.0f;      // progress of the current blend, 0 to 1
    float roll = 0.0f, pitch = 0.0f, yaw = 0.0f;  // the command's pelvis angles, rad
    float age_ms = -1.0f;    // time since the last frame arrived (-1: none yet)
    long frames = 0;         // frames received
    int64_t stamp_us = 0;    // timestamp_us of the newest frame

private:
    Params p_;
    std::vector<int> motor_ids_;
    Eigen::VectorXf q_default_, q_stream_, q_from_;
    float roll_stream_ = 0.0f, pitch_stream_ = 0.0f, roll_from_ = 0.0f, pitch_from_ = 0.0f;
    float blend_time_ = 1.0f;
    bool first_ = true;

    std::shared_ptr<unitree::robot::ChannelSubscriber<MimicObs_>> sub_;
    std::mutex mtx_;
    MimicObs_ latest_;
    long received_ = 0;
    std::chrono::steady_clock::time_point last_rx_;
};
