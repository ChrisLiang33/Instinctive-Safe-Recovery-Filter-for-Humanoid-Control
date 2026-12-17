#pragma once
// The safe recovery filter on the robot: the distilled student policy, exported as policy_deploy.onnx.
// One network tracks the operator's command and estimates its own safety value h_hat. Once h_hat >= 0 the latch turns on
// and stays on: the network then acts as the backup policy until the latch is reset (joystick latch_reset or keyboard
// latch_reset_key) or the state is left.
// The latch rule lives inside policy_deploy.onnx: this state feeds the latch bit in and reads latch_out back.
// Motors: the policy drives 23 of the 29 (joint_ids_map in deploy.yaml); the six wrist motors are braced and held
// (hold_joint_ids / hold_joint_pos in deploy.yaml).
// The command comes from one of two sources (config key "command"):
//   motion  (default) a motion file, played from time_start
//   teleop  a live teleoperation stream on DDS topic rt/mimic_obs (TeleopCommand; settings under "teleop")

#include "State_Mimic.h"   // the motion file loader (State_Mimic::MotionLoader_)
#include "TeleopCommand.h"
#include <atomic>
#include <fstream>
#include <functional>
#include <mutex>

class State_SafeRecovery : public FSMState
{
public:
    State_SafeRecovery(int state_mode, std::string state_string);

    void enter();
    void run();
    void exit();

    using MotionLoader = State_Mimic::MotionLoader_;
    // the command on this tick, read by the recovery_* observations: pelvis orientation, 23 joint angles, 23 joint speeds
    struct Command
    {
        Eigen::Quaternionf root = Eigen::Quaternionf::Identity();
        Eigen::VectorXf jp, jv;
    };
    static Command cmd;
    static Eigen::Quaternionf init_quat;          // turns the command's heading onto the robot's; set at the start
    static float latch;                           // the latch bit fed to the network on this tick

private:
    std::unique_ptr<isaaclab::ManagerBasedRLEnv> env;
    std::shared_ptr<MotionLoader> motion_;            // command "motion"
    std::unique_ptr<TeleopCommand> teleop_;         // command "teleop"
    void update_command_(float t, bool advance);      // fills cmd for time t (teleop: advance = one tick)

    std::thread policy_thread;
    std::atomic<bool> policy_thread_running{false};
    std::atomic<bool> reset_request{false};
    std::atomic<bool> have_target{false};
    std::mutex target_mtx_;
    std::vector<float> target_;

    std::array<float, 2> time_range_;
    bool hold_last_frame_ = true;
    std::vector<int> hold_ids_;
    std::vector<float> hold_q_;
    std::function<bool(const unitree::common::UnitreeJoystick&)> reset_check_;
    std::string reset_key_;

    bool log_ = true;
    bool log_obs_ = true;
    std::ofstream log_file_;
    void open_log_();
};

REGISTER_FSM(State_SafeRecovery)
