#include "State_SafeRecovery.h"
#include "unitree_articulation.h"
#include "unitree_joystick_dsl.hpp"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"
#include <chrono>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <limits>

State_SafeRecovery::Command State_SafeRecovery::cmd;
Eigen::Quaternionf State_SafeRecovery::init_quat = Eigen::Quaternionf::Identity();
float State_SafeRecovery::latch = 0.0f;

namespace
{
// The torso's orientation: pelvis x waist yaw (z) x waist roll (x) x waist pitch (y). The G1's waist bodies carry no
// fixed rotation, so the three joint rotations are the whole chain. The policy's joint order has the waist at 12, 13, 14.
Eigen::Quaternionf torso_from(const Eigen::Quaternionf& pelvis, float yaw, float roll, float pitch)
{
    return pelvis * Eigen::AngleAxisf(yaw, Eigen::Vector3f::UnitZ())
                  * Eigen::AngleAxisf(roll, Eigen::Vector3f::UnitX())
                  * Eigen::AngleAxisf(pitch, Eigen::Vector3f::UnitY());
}

// The robot's torso: the pelvis IMU and the three waist encoders.
Eigen::Quaternionf robot_torso(isaaclab::ManagerBasedRLEnv* env)
{
    const auto& d = env->robot->data;
    return torso_from(d.root_quat_w, d.joint_pos[12], d.joint_pos[13], d.joint_pos[14]);
}

// The command's torso: the command's pelvis orientation and its three waist angles.
Eigen::Quaternionf command_torso(const State_SafeRecovery::Command& c)
{
    return torso_from(c.root, c.jp[12], c.jp[13], c.jp[14]);
}
}

namespace isaaclab
{
namespace mdp
{

// 46: the command's 23 joint angles, then its 23 joint speeds (the policy's joint order)
REGISTER_OBSERVATION(recovery_motion_command)
{
    const auto& c = State_SafeRecovery::cmd;
    std::vector<float> data(c.jp.data(), c.jp.data() + c.jp.size());
    data.insert(data.end(), c.jv.data(), c.jv.data() + c.jv.size());
    return data;
}

// 6: the command's torso seen from the robot's torso, R(robot^-1 command), its first two columns row by row
REGISTER_OBSERVATION(recovery_motion_anchor_ori_b)
{
    const auto real = robot_torso(env);
    const auto ref = State_SafeRecovery::init_quat * command_torso(State_SafeRecovery::cmd);
    const Eigen::Matrix3f rot = (real.conjugate() * ref).toRotationMatrix();
    return {rot(0, 0), rot(0, 1), rot(1, 0), rot(1, 1), rot(2, 0), rot(2, 1)};
}

// 1: the latch bit (the ONNX input "latch")
REGISTER_OBSERVATION(recovery_latch)
{
    return {State_SafeRecovery::latch};
}

}
}


State_SafeRecovery::State_SafeRecovery(int state_mode, std::string state_string)
: FSMState(state_mode, state_string)
{
    auto cfg = param::config["FSM"][state_string];
    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());
    auto articulation = std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate);

    const std::string source = cfg["command"] ? cfg["command"].as<std::string>() : "motion";
    if(source != "motion" && source != "teleop") {
        throw std::runtime_error("SafeRecovery: command must be motion or teleop, not " + source);
    }
    if(source == "motion") {
        std::filesystem::path motion_file = cfg["motion_file"].as<std::string>();
        if(!motion_file.is_absolute()) {
            motion_file = param::proj_dir / motion_file;
        }
        motion_ = std::make_shared<MotionLoader>(motion_file.string());
        spdlog::info("SafeRecovery: loaded motion file '{}' with duration {:.2f}s", motion_file.stem().string(), motion_->duration);

        time_range_[0] = cfg["time_start"] ? std::clamp(cfg["time_start"].as<float>(), 0.0f, motion_->duration) : 0.0f;
        time_range_[1] = cfg["time_end"] ? std::clamp(cfg["time_end"].as<float>(), 0.0f, motion_->duration) : motion_->duration;
        hold_last_frame_ = cfg["hold_last_frame"] ? cfg["hold_last_frame"].as<bool>() : true;
    } else {
        time_range_ = {0.0f, std::numeric_limits<float>::infinity()};  // live: no end
        hold_last_frame_ = true;
    }
    std::string end_state = cfg["end_state"] ? cfg["end_state"].as<std::string>() : "Passive";
    std::string policy_file = cfg["policy_file"] ? cfg["policy_file"].as<std::string>() : "exported/policy_deploy.onnx";
    log_ = cfg["log"] ? cfg["log"].as<bool>() : true;
    log_obs_ = cfg["log_obs"] ? cfg["log_obs"].as<bool>() : true;

    auto deploy_cfg = YAML::LoadFile((policy_dir / "params" / "deploy.yaml").string());
    if(deploy_cfg["hold_joint_ids"]) {
        hold_ids_ = deploy_cfg["hold_joint_ids"].as<std::vector<int>>();
        hold_q_ = deploy_cfg["hold_joint_pos"].as<std::vector<float>>();
        if(hold_q_.size() != hold_ids_.size()) {
            throw std::runtime_error("SafeRecovery: hold_joint_pos must have one angle per hold_joint_ids entry");
        }
    }
    // building the env computes the observations once, so cmd must already hold a command of the right size
    if(motion_) {
        update_command_(time_range_[0], false);  // the motion file's first frame (teleop_ is not made yet)
    } else {
        const auto d = deploy_cfg["default_joint_pos"].as<std::vector<float>>();
        cmd.root = Eigen::Quaternionf::Identity();
        cmd.jp = Eigen::Map<const Eigen::VectorXf>(d.data(), d.size());
        cmd.jv = Eigen::VectorXf::Zero(d.size());
    }
    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(deploy_cfg, articulation);
    env->alg = std::make_unique<isaaclab::OrtRunner>((policy_dir / policy_file).string());
    if(env->robot->data.joint_stiffness.size() != 29) {
        throw std::runtime_error("SafeRecovery: deploy.yaml stiffness/damping must list all 29 motors (motor order)");
    }
    if(source == "teleop") {
        TeleopCommand::Params tp;
        if(auto t = cfg["teleop"]) {
            if(t["topic"]) tp.topic = t["topic"].as<std::string>();
            if(t["stale_ms"]) tp.stale_ms = t["stale_ms"].as<float>();
            if(t["blend_s"]) tp.blend_s = t["blend_s"].as<float>();
            if(t["entry_s"]) tp.entry_s = t["entry_s"].as<float>();
            if(t["dq_max"]) tp.dq_max = t["dq_max"].as<float>();
            if(t["yaw_rate_max"]) tp.yaw_rate_max = t["yaw_rate_max"].as<float>();
        }
        teleop_ = std::make_unique<TeleopCommand>(tp, env->robot->data.joint_ids_map, env->robot->data.default_joint_pos);
    }

    if(cfg["latch_reset"]) {
        unitree::common::dsl::Parser p(cfg["latch_reset"].as<std::string>());
        auto ast = p.Parse();
        reset_check_ = unitree::common::dsl::Compile(*ast);
    }
    reset_key_ = cfg["latch_reset_key"] ? cfg["latch_reset_key"].as<std::string>() : "";

    if(!hold_last_frame_) {
        this->registered_checks.emplace_back(
            std::make_pair(
                [&]()->bool{ return (env->episode_length * env->step_dt) > time_range_[1]; }, // the motion is over
                FSMStringMap.right.at(end_state)
            )
        );
    }
}

void State_SafeRecovery::open_log_()
{
    if(!log_) return;
    std::time_t now = std::time(nullptr);
    char stamp[32];
    std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", std::localtime(&now));
    auto dir = param::proj_dir / "log";
    std::filesystem::create_directories(dir);
    auto path = dir / (getStateString() + "_" + stamp + ".csv");
    log_file_.open(path);
    const int n = env->robot->data.joint_ids_map.size();
    log_file_ << "step,tick_ms,motion_time,frame,latch_in,h_hat,latch_out,flip,"
                 "imu_w,imu_x,imu_y,imu_z,gyro_x,gyro_y,gyro_z";
    for(int i = 0; i < n; i++) log_file_ << ",q" << i;
    for(int i = 0; i < n; i++) log_file_ << ",dq" << i;
    for(int i = 0; i < n; i++) log_file_ << ",action" << i;
    for(int i = 0; i < n; i++) log_file_ << ",target" << i;
    log_file_ << ",init_w,init_x,init_y,init_z";
    if(teleop_) {
        log_file_ << ",tele_fresh,tele_streaming,tele_blend,tele_roll,tele_pitch,tele_yaw,tele_age_ms,tele_frames,tele_stamp_us";
    }
    if(log_obs_) {
        for(int i = 0; i < 635; i++) log_file_ << ",obs" << i;
    }
    log_file_ << "\n";
    log_file_ << std::setprecision(9);
    spdlog::info("SafeRecovery: logging to {}", path.string());
}

void State_SafeRecovery::enter()
{
    // gains for all 29 motors (deploy.yaml lists them in motor order), no speed target, no feed-forward
    for (int i = 0; i < env->robot->data.joint_stiffness.size(); i++)
    {
        lowcmd->msg_.motor_cmd()[i].kp() = env->robot->data.joint_stiffness[i];
        lowcmd->msg_.motor_cmd()[i].kd() = env->robot->data.joint_damping[i];
        lowcmd->msg_.motor_cmd()[i].dq() = 0;
        lowcmd->msg_.motor_cmd()[i].tau() = 0;
    }
    // the braced wrists, held where deploy.yaml says
    for (size_t k = 0; k < hold_ids_.size(); k++)
    {
        lowcmd->msg_.motor_cmd()[hold_ids_[k]].q() = hold_q_[k];
    }

    have_target = false;  // until the policy's first action, the previous state's targets stay on the other motors
    reset_request = false;
    latch = 0.0f;
    env->reset();
    open_log_();

    policy_thread_running = true;
    policy_thread = std::thread([this]{
        using clock = std::chrono::high_resolution_clock;
        const std::chrono::duration<double> desiredDuration(env->step_dt);
        const auto dt = std::chrono::duration_cast<clock::duration>(desiredDuration);
        const auto start = clock::now();
        auto sleepTill = start + dt;

        // the command's heading turned onto the robot's: torso yaw on both sides (training compares torso with torso)
        env->robot->update();
        if(teleop_) teleop_->reset(env->robot->data.joint_pos);  // the live command starts at the measured pose
        update_command_(time_range_[0], false);
        const auto robot_yaw = isaaclab::yawQuaternion(robot_torso(env.get()));
        const auto ref_yaw = isaaclab::yawQuaternion(command_torso(cmd));
        init_quat = robot_yaw * ref_yaw.conjugate();
        latch = 0.0f;
        env->reset();
        spdlog::info("SafeRecovery: started, latch 0");

        auto* robot = dynamic_cast<unitree::BaseArticulation<LowState_t::SharedPtr>*>(env->robot.get());
        float last_print = -1.0f;
        while (policy_thread_running)
        {
            if(reset_request.exchange(false)) {
                if(latch > 0.5f) spdlog::warn("SafeRecovery: latch reset to 0 by the operator");
                latch = 0.0f;
            }
            const float t = env->episode_length * env->step_dt + time_range_[0];
            update_command_(t, true);

            // one tick of env->step(), kept open so the readings can be logged
            const float latch_in = latch;
            env->episode_length += 1;
            env->robot->update();
            auto obs = env->observation_manager->compute();
            auto action = env->alg->act(obs);
            env->action_manager->process_action(action);
            auto outs = env->alg->get_outputs();
            const float h = outs.count("h_hat") ? outs["h_hat"][0] : NAN;
            const float latch_out = outs.count("latch_out") ? outs["latch_out"][0] : latch_in;
            latch = latch_out;
            const bool flip = latch_in < 0.5f && latch_out > 0.5f;
            auto target = env->action_manager->processed_actions();
            {
                std::lock_guard<std::mutex> lock(target_mtx_);
                target_ = target;
            }
            have_target = true;

            if(flip) {
                spdlog::warn("SafeRecovery: LATCH ON at {:.2f} s (h_hat {:+.3f}): the backup policy drives until reset", t, h);
            }
            if(t - last_print >= 1.0f) {
                if(teleop_) {
                    spdlog::info("SafeRecovery: t {:.1f} s, h_hat {:+.3f}, latch {:.0f} | teleop {} (to {} {:.0f}%), frames {}, age {:.0f} ms",
                                 t, h, latch, teleop_->fresh ? "fresh" : "STALE", teleop_->streaming ? "stream" : "default",
                                 100.0f * teleop_->blend, teleop_->frames, teleop_->age_ms);
                } else {
                    spdlog::info("SafeRecovery: t {:.1f} s, h_hat {:+.3f}, latch {:.0f}", t, h, latch);
                }
                last_print = t;
            }
            if(log_file_.is_open()) {
                const auto& d = env->robot->data;
                long tick = 0;
                {
                    std::lock_guard<std::mutex> lock(robot->lowstate->mutex_);
                    tick = robot->lowstate->msg_.tick();
                }
                const long frame = teleop_ ? teleop_->frames : motion_->frame;
                log_file_ << env->episode_length - 1 << "," << tick << "," << t << "," << frame << ","
                          << latch_in << "," << h << "," << latch_out << "," << (flip ? 1 : 0) << ","
                          << d.root_quat_w.w() << "," << d.root_quat_w.x() << "," << d.root_quat_w.y() << "," << d.root_quat_w.z()
                          << "," << d.root_ang_vel_b[0] << "," << d.root_ang_vel_b[1] << "," << d.root_ang_vel_b[2];
                for(int i = 0; i < d.joint_pos.size(); i++) log_file_ << "," << d.joint_pos[i];
                for(int i = 0; i < d.joint_vel.size(); i++) log_file_ << "," << d.joint_vel[i];
                for(auto v : action) log_file_ << "," << v;
                for(auto v : target) log_file_ << "," << v;
                log_file_ << "," << init_quat.w() << "," << init_quat.x() << "," << init_quat.y() << "," << init_quat.z();
                if(teleop_) {
                    const auto& tc = *teleop_;
                    log_file_ << "," << (tc.fresh ? 1 : 0) << "," << (tc.streaming ? 1 : 0) << "," << tc.blend
                              << "," << tc.roll << "," << tc.pitch << "," << tc.yaw << "," << tc.age_ms
                              << "," << tc.frames << "," << tc.stamp_us;
                }
                if(log_obs_) {
                    for(auto v : obs["obs"]) log_file_ << "," << v;
                }
                log_file_ << "\n";
            }

            std::this_thread::sleep_until(sleepTill);
            sleepTill += dt;
        }
    });
}

void State_SafeRecovery::update_command_(float t, bool advance)
{
    if(teleop_) {
        if(advance) teleop_->step(env->step_dt);
        cmd.root = teleop_->root;
        cmd.jp = teleop_->q;
        cmd.jv = teleop_->dq;
    } else {
        motion_->update(t);
        cmd.root = motion_->root_quaternion();
        cmd.jp = motion_->joint_pos();
        cmd.jv = motion_->joint_vel();
    }
}

void State_SafeRecovery::run()
{
    // the operator's latch reset: the joystick combo or the keyboard key
    if((reset_check_ && reset_check_(lowstate->joystick)) ||
       (!reset_key_.empty() && keyboard && keyboard->on_pressed && keyboard->key() == reset_key_)) {
        reset_request = true;
    }
    if(!have_target) return;
    std::lock_guard<std::mutex> lock(target_mtx_);
    for(int i(0); i < env->robot->data.joint_ids_map.size(); i++) {
        lowcmd->msg_.motor_cmd()[(int)env->robot->data.joint_ids_map[i]].q() = target_[i];
    }
}

void State_SafeRecovery::exit()
{
    policy_thread_running = false;
    if (policy_thread.joinable()) {
        policy_thread.join();
    }
    if(log_file_.is_open()) {
        log_file_.close();
    }
    spdlog::info("SafeRecovery: stopped (latch was {:.0f})", latch);
}
