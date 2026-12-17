// recovery_planner: contact-implicit trajectory optimization of fall recoveries for the Unitree G1.
//
// From a start state, usually a fall, it looks for a motion into the three-point stance: both soles and the right hand
// on the floor, held at rest. Each start state is one optimal control problem, solved with OCS2's
// multiple-shooting SQP solver. The program follows the interfaces of wb_humanoid_mpc (BSD-3-Clause, Copyright 2025
// Manuel Yves Galliker, Copyright 2024 1X Technologies), which also builds the robot model.
//
//   Model    Centroidal dynamics of the full robot: 23 joints, wrists locked, a ball in place of each hand. The state
//            has 61 numbers: the centroidal model's 35 (momentum per unit mass, base position, base yaw-pitch-roll,
//            joint angles), the 23 joint speeds, and how far each of the 3 contacts has slid under load. The input is
//            the rate of change of the 23 joint speeds (rad/s^2), called "speed changes" below.
//   Contact  There is no contact schedule. The floor is a spring and damper with smooth friction under the four corners
//            of each sole and under the ball hand, so when and where to touch is part of the solution (SpringLaw).
//   Motors   Inverse dynamics gives each motor's torque. It stays inside the motor's torque-speed line: peak torque at
//            rest, none at top speed (SpringTorque).
//   Rules    Joint ranges and speeds, motors, collision clearance, sink depth and sliding distance are soft penalties,
//            zero while a rule holds with a small margin.
//   End      Over the last G1_END_WINDOW seconds the soles and the hand are on the floor and the momentum is steady; at
//            the final moment the momentum is close to zero.
//   Charts   The base attitude is yaw-pitch-roll, which is singular at 90 degrees of pitch. PLANNER_TILT (0, 45 or -45
//            degrees) picks one of three root frames, each with its own robot file, that keep the singularity away from
//            the motion. Files always hold the pelvis's own angles; toChart and fromChart convert.
//
// usage: recovery_planner task.info robot.urdf reference.info starts.csv [iterations=50] [threads=1] [dump.csv]
//
//   starts.csv  one start state per row: the 35 numbers, or 58 with the joint speeds. An index column in front and a
//               header line are allowed. Rows are solved in turn: the first starts cold or from the plan in G1_GUESS,
//               the later ones from an earlier plan.
//   stdout      one RESULT line of key=value pairs per solve. The settings in use go to stderr.
//   dump.csv    one file per solve, <dump>_<row>.csv, with one row per moment: t; x0..x34, the 35 numbers; u0..u17, the
//               wrenches of left sole, right sole and hand (force then moment, world axes, about the contact frame);
//               u18..u40, the joint speeds each step ends with; c0..c2, 1 while a contact is loaded; a0..a22, the speed
//               changes; floor, the floor's height; travel0..travel2; tilt, the chart in degrees.
//
// Settings are environment variables (G1_* and PLANNER_*); planner/env.sh holds the released values. wb_humanoid_mpc
// must be built with the right hand as a third contact (N_CONTACTS = 3). The derivative code is generated once and
// reused from the task file's modelFolderCppAd: delete that folder after a change to the dynamics or to a rule.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <pinocchio/fwd.hpp>  // pinocchio forward declarations must come first

#include <Eigen/Dense>

#include <ocs2_core/constraint/LinearStateConstraint.h>
#include <ocs2_core/constraint/StateConstraint.h>
#include <ocs2_core/constraint/StateConstraintCppAd.h>
#include <ocs2_core/constraint/StateInputConstraint.h>
#include <ocs2_core/constraint/StateInputConstraintCppAd.h>
#include <ocs2_core/cost/QuadraticStateCost.h>
#include <ocs2_core/cost/QuadraticStateInputCost.h>
#include <ocs2_core/cost/StateInputGaussNewtonCostAd.h>
#include <ocs2_core/dynamics/SystemDynamicsBaseAD.h>
#include <ocs2_core/initialization/DefaultInitializer.h>
#include <ocs2_core/PreComputation.h>
#include <ocs2_core/automatic_differentiation/CppAdInterface.h>
#include <ocs2_core/initialization/Initializer.h>
#include <ocs2_core/integration/SensitivityIntegrator.h>
#include <ocs2_core/misc/LoadData.h>
#include <ocs2_core/penalties/penalties/PieceWisePolynomialBarrierPenalty.h>
#include <ocs2_core/penalties/penalties/RelaxedBarrierPenalty.h>
#include <ocs2_core/reference/ModeSchedule.h>
#include <ocs2_core/reference/TargetTrajectories.h>
#include <ocs2_core/soft_constraint/StateInputSoftBoxConstraint.h>
#include <ocs2_core/soft_constraint/StateInputSoftConstraint.h>
#include <ocs2_core/soft_constraint/StateSoftConstraint.h>
#include <ocs2_oc/oc_problem/OptimalControlProblem.h>
#include <ocs2_oc/synchronized_module/ReferenceManager.h>
#include <ocs2_sqp/SqpSolver.h>

#include <ocs2_centroidal_model/AccessHelperFunctions.h>
#include <ocs2_centroidal_model/CentroidalModelInfo.h>
#include <ocs2_centroidal_model/CentroidalModelPinocchioMapping.h>
#include <ocs2_centroidal_model/FactoryFunctions.h>
#include <ocs2_centroidal_model/ModelHelperFunctions.h>
#include <ocs2_pinocchio_interface/PinocchioInterface.h>

#include <humanoid_centroidal_mpc/CentroidalMpcInterface.h>
#include <humanoid_common_mpc/common/ModelSettings.h>
#include <humanoid_common_mpc/common/MpcRobotModelBase.h>
#include <humanoid_common_mpc/constraint/JointLimitsSoftConstraint.h>
#include <humanoid_common_mpc/pinocchio_model/pinocchioUtils.h>

#include <pinocchio/algorithm/center-of-mass.hpp>
#include <pinocchio/algorithm/centroidal.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>

using namespace ocs2;
using namespace ocs2::humanoid;

namespace {

double envOr(const char* name, double fallback) {
  const char* v = std::getenv(name);
  return v ? std::stod(v) : fallback;
}
bool envOn(const char* name, bool fallback) {
  const char* v = std::getenv(name);
  return v ? std::stod(v) > 0.0 : fallback;
}

// ---- charts ---------------------------------------------------------------------------------------------------------
// The solver's root frame is the pelvis frame turned by -TILT about its y axis. The robot file sets this, and
// PLANNER_TILT says which file was given. The root's pitch is zero when the pelvis is pitched forward by TILT, so the
// yaw-pitch-roll angles are singular only at pelvis pitches of TILT + 90 and TILT - 90 degrees. Files hold the pelvis's
// own angles.
double TILT = 0.0;  // rad
Eigen::Matrix3d zyxToRotation(const Eigen::Vector3d& zyx) {  // R = Rz(yaw) Ry(pitch) Rx(roll)
  return (Eigen::AngleAxisd(zyx(0), Eigen::Vector3d::UnitZ()) * Eigen::AngleAxisd(zyx(1), Eigen::Vector3d::UnitY()) *
          Eigen::AngleAxisd(zyx(2), Eigen::Vector3d::UnitX())).toRotationMatrix();
}
Eigen::Vector3d rotationToZyx(const Eigen::Matrix3d& R) {
  const double s = std::max(-1.0, std::min(1.0, -R(2, 0)));
  if (std::abs(s) > 1.0 - 1e-12) return Eigen::Vector3d(std::atan2(-R(0, 1), R(1, 1)), std::asin(s), 0.0);  // straight up or down: roll is free, take 0
  return Eigen::Vector3d(std::atan2(R(1, 0), R(0, 0)), std::asin(s), std::atan2(R(2, 1), R(2, 2)));
}
// Convert the base angles of a state, in place, from the pelvis's to the root's (toChart) and back (fromChart). The
// state is any vector that starts with the 35 numbers.
void toChart(vector_t& x) {
  if (TILT == 0.0) return;
  const Eigen::Vector3d zyx = x.segment<3>(9);
  x.segment<3>(9) = rotationToZyx(zyxToRotation(zyx) * Eigen::AngleAxisd(-TILT, Eigen::Vector3d::UnitY()).toRotationMatrix());
}
void fromChart(vector_t& x) {
  if (TILT == 0.0) return;
  const Eigen::Vector3d zyx = x.segment<3>(9);
  x.segment<3>(9) = rotationToZyx(zyxToRotation(zyx) * Eigen::AngleAxisd(TILT, Eigen::Vector3d::UnitY()).toRotationMatrix());
}
// How far the pelvis is from upright (rad), from the solver's state.
double pelvisTilt(const vector_t& x) {
  const Eigen::Vector3d zyx = x.segment<3>(9);
  const Eigen::Matrix3d R = zyxToRotation(zyx) * Eigen::AngleAxisd(TILT, Eigen::Vector3d::UnitY()).toRotationMatrix();
  return std::acos(std::max(-1.0, std::min(1.0, R(2, 2))));
}

// ---- the floor as a spring ------------------------------------------------------------------------------------------
struct SpringLaw {
  // The values keep the contact stable under the solver's step (see springFlow): one step multiplies a small error by
  // less than one for any number of loaded points and any depth up to the sink limit.
  double k = 1e4;     // N/m per point. Standing sinks about 4 mm, one foot about 8 mm.
  double dn = 600.0;  // N s/m per point. Normal damper, faded in with depth: dn x depth / (depth + d0).
  double mu = 0.4;    // friction coefficient
  double ct = 400.0;  // N s/m per point. Friction is viscous at low sliding speed and saturates at mu x normal force.
                      // The price is creep under sideways load, about load / (points x ct). The step bounds ct: points
                      // x ct x dt / mass must stay near 1 or below.
  double w = 0.002;   // m. Width of the floor's surface: the depth fades out over a few w above it (softplus).
  double wf = 1.0;    // N. Smoothing of the clip at zero force.
  double floor = 0.0; // m. Height of the floor's surface. By default set so that the standing pose rests on its springs (G1_FLOOR=auto).
  double d0 = 0.01;   // m. Depth over which the normal damper fades in.
  double dt = 0.01;   // s. The solver's step, for the semi-implicit update (G1_DT).
  // The numbers as a vector, in this order. They enter the generated derivative code as run-time parameters, so a
  // setting can change without regenerating that code.
  vector_t vec() const { return (vector_t(9) << k, dn, mu, ct, w, wf, floor, d0, dt).finished(); }
};
enum { LAW_K, LAW_DN, LAW_MU, LAW_CT, LAW_W, LAW_WF, LAW_FLOOR, LAW_D0, LAW_DT, LAW_SIZE };
// The planner's state is the centroidal model's 35 numbers, the 23 joint speeds, and for each contact how far it has
// slid while carrying weight. There are 3 contacts (left sole, right sole, right hand), or 4 with the left hand
// (G1_HANDS=2). Set in main before any rule is built.
size_t N_TRAVEL = 3;
// The name of a rule's generated derivative code ends with the size of the planner's state, so that the code for 3 and
// for 4 contacts can share a folder.
std::string codeName(const std::string& name, size_t stateSize) { return name + std::to_string(stateSize); }

// A body part that may touch the floor: a frame and the points on it, in the frame's axes. With a radius the points are
// the centers of balls of that radius, and the floor touches each ball at its lowest point (the right hand).
struct ContactPoints {
  std::string name;
  size_t frameId;
  std::vector<vector3_t> points;
  double radius = 0.0;
};

// One of the simulator's collision shapes (planner/model/shapes_ball.csv): everything within `radius` of the segment
// from a to b on a link. A ball has a = b.
struct Shape {
  std::string name, link, group, side;
  double radius = 0.0;
  vector3_t a = vector3_t::Zero(), b = vector3_t::Zero();  // in the link's frame
  bool floor = false, pair = false, palm = false;           // part of the floor rule, of the pair rule; the contact hand
  size_t frameId = 0;
  bool ball() const { return (a - b).norm() < 1e-12; }
};

// if a >= b then t else f, for doubles and for CppAD types
inline double selectGe(double a, double b, double t, double f) { return a >= b ? t : f; }
inline ad_scalar_t selectGe(const ad_scalar_t& a, const ad_scalar_t& b, const ad_scalar_t& t, const ad_scalar_t& f) {
  return CppAD::CondExpGe(a, b, t, f);
}

// How deep a point at height z is in the floor: w x softplus(-z / w). Deep inside it is -z, and at the surface w log 2.
// Above the floor it fades out over a few w instead of being exactly zero, so the solver still sees a slope toward the
// floor from a few millimeters up. Written in the stable form, so that deep penetration does not overflow the
// exponential.
inline double softplus(double y) { return std::max(y, 0.0) + std::log(1.0 + std::exp(-std::abs(y))); }
inline ad_scalar_t softplus(const ad_scalar_t& y) {
  const ad_scalar_t zero(0.0);
  return CppAD::CondExpGt(y, zero, y, zero) + log(ad_scalar_t(1.0) + exp(-CppAD::abs(y)));
}
template <typename S>
S sinkDepth(const S& z, const S& w) {
  return w * softplus(S(-z / w));
}

// max(f, 0), smoothed over wf: zero at or below zero, f - wf / 2 above wf.
template <typename S>
S clipPositive(const S& f, const S& wf) {
  const S zero(0.0);
  return selectGe(zero, f, zero, selectGe(f, wf, S(f - S(0.5) * wf), S(f * f / (S(2.0) * wf))));
}

// The floor's forces on every point, after forwardKinematics(model, data, q, v) and for a given center of mass:
//   normal    k x depth, plus a damper dn x depth / (depth + d0) x sinking speed, clipped at zero;
//   friction  against the sliding velocity, ct x speed at low speed, saturating at mu x normal force.
// Fills one wrench per contact (force, then moment about the frame origin, world axes) and sums the forces and their
// moments about the center of mass. Optionally lists every point's depth, normal force and squared sliding speed,
// contact by contact.
template <typename S>
void springForces(const pinocchio::ModelTpl<S>& model, pinocchio::DataTpl<S>& data, const Eigen::Matrix<S, 3, 1>& com,
                  const std::vector<ContactPoints>& contacts, const Eigen::Matrix<S, -1, 1>& law, std::vector<Eigen::Matrix<S, 6, 1>>& wrenches,
                  Eigen::Matrix<S, 3, 1>& forceSum, Eigen::Matrix<S, 3, 1>& momentSum, std::vector<S>* depths = nullptr,
                  std::vector<S>* normals = nullptr, std::vector<S>* slides2 = nullptr) {
  using std::sqrt;
  using vec3 = Eigen::Matrix<S, 3, 1>;
  const S k = law(LAW_K), dn = law(LAW_DN), mu = law(LAW_MU), ct = law(LAW_CT), w = law(LAW_W), wf = law(LAW_WF), floor = law(LAW_FLOOR), d0 = law(LAW_D0);
  forceSum.setZero();
  momentSum.setZero();
  wrenches.assign(contacts.size(), Eigen::Matrix<S, 6, 1>::Zero());
  if (depths) depths->clear();
  if (normals) normals->clear();   // each point's normal force
  if (slides2) slides2->clear();   // each point's squared sliding speed
  for (size_t c = 0; c < contacts.size(); ++c) {
    const auto& pose = pinocchio::updateFramePlacement(model, data, contacts[c].frameId);
    const auto twist = pinocchio::getFrameVelocity(model, data, contacts[c].frameId, pinocchio::LOCAL_WORLD_ALIGNED);
    const S radius(contacts[c].radius);
    for (const vector3_t& o : contacts[c].points) {
      vec3 arm = pose.rotation() * o.template cast<S>();
      arm(2) -= radius;  // a ball touches the floor at its lowest point
      const vec3 p = pose.translation() + arm;
      const vec3 vp = twist.linear() + twist.angular().cross(arm);
      const S depth = sinkDepth(S(p(2) - floor), w);
      // normal: the spring, and a damper that fades in with depth; never a pull
      const S fn = clipPositive(S(k * depth - dn * depth / (depth + d0) * vp(2)), wf);
      // friction: viscous at low sliding speed, saturating at mu x fn; zero when the point carries nothing
      const S grip = mu * fn;
      const S ft = -grip * ct / sqrt(grip * grip + ct * ct * (vp(0) * vp(0) + vp(1) * vp(1)) + S(1e-6));
      const vec3 f(ft * vp(0), ft * vp(1), fn);
      wrenches[c].template head<3>() += f;
      wrenches[c].template tail<3>() += arm.cross(f);
      forceSum += f;
      momentSum += (p - com).cross(f);
      if (depths) depths->push_back(depth);
      if (normals) normals->push_back(fn);
      if (slides2) slides2->push_back(S(vp(0) * vp(0) + vp(1) * vp(1)));
    }
  }
}

// Shared first half of every evaluation: the generalized coordinates and velocities of the centroidal model at (state,
// input), with the kinematics and the center of mass updated in the interface's data. Writes into pin, so callers pass
// a copy.
template <typename S>
void updateKinematics(PinocchioInterfaceTpl<S>& pin, const CentroidalModelInfoTpl<S>& info, const Eigen::Matrix<S, -1, 1>& state,
                      const Eigen::Matrix<S, -1, 1>& input, Eigen::Matrix<S, -1, 1>& q, Eigen::Matrix<S, -1, 1>& v, Eigen::Matrix<S, 3, 1>& com) {
  CentroidalModelPinocchioMappingTpl<S> mapping(info);
  mapping.setPinocchioInterface(pin);
  q = centroidal_model::getGeneralizedCoordinates(state, info);
  updateCentroidalDynamics(pin, info, q);  // the momentum matrix and the center of mass
  v = mapping.getPinocchioJointVelocity(state, input);
  com = pin.getData().com[0];
  pinocchio::forwardKinematics(pin.getModel(), pin.getData(), q, v);
}

// The centroidal model's flow with the floor as a spring. Gravity and the spring forces change the momentum, the base
// velocity follows from the momentum and the joint speeds, and the joint speeds change at the commanded rate. The last
// states count how far each contact has slid while carrying weight (see TravelBudget).
// The solver advances x by dt x flow(x, u). The flow returned here moves the pose with the velocity the step ends with,
// after the momentum and the joint speeds have been updated. That makes the step semi-implicit (symplectic) Euler:
// forces from the current pose, new speeds from the forces, new pose from the new speeds. Explicit Euler would add
// energy to a spring at every step; this scheme does not, as long as dt x sqrt(stiffness / mass) is below 2. Writes
// into pin (pass a copy).
template <typename S>
Eigen::Matrix<S, -1, 1> springFlow(PinocchioInterfaceTpl<S>& pin, const CentroidalModelInfoTpl<S>& info, const std::vector<ContactPoints>& contacts,
                                   const Eigen::Matrix<S, -1, 1>& law, const Eigen::Matrix<S, -1, 1>& state, const Eigen::Matrix<S, -1, 1>& input) {
  using std::sqrt;
  using vec = Eigen::Matrix<S, -1, 1>;
  const vec reduced = state.head(info.stateDim), speeds = state.segment(info.stateDim, info.actuatedDofNum);
  vec q, v;
  Eigen::Matrix<S, 3, 1> com;
  updateKinematics(pin, info, reduced, speeds, q, v, com);
  std::vector<Eigen::Matrix<S, 6, 1>> wrenches;
  Eigen::Matrix<S, 3, 1> forceSum, momentSum;
  std::vector<S> depths, normals, slides2;
  springForces(pin.getModel(), pin.getData(), com, contacts, law, wrenches, forceSum, momentSum, &depths, &normals, &slides2);
  vec rate(state.size());
  rate.head(3) = forceSum / info.robotMass;
  rate(2) -= S(9.81);
  rate.segment(3, 3) = momentSum / info.robotMass;
  rate.segment(info.stateDim, info.actuatedDofNum) = input;  // the joint speeds change at the commanded rate
  // travel: each contact's sliding speed, its points weighted by the force they carry; zero for a contact in the air
  for (size_t c = 0, i = 0; c < contacts.size(); ++c) {
    S carried(0.0), slid(0.0);
    for (size_t k = 0; k < contacts[c].points.size(); ++k, ++i) {
      carried += normals[i];
      slid += normals[i] * (sqrt(slides2[i] + S(1e-6)) - S(1e-3));
    }
    rate(info.stateDim + info.actuatedDofNum + c) = slid / (carried + S(10.0));
  }
  // the pose advances with the momentum and the joint speeds the step ends with
  const S dt = law(LAW_DT);
  vec reducedNext = reduced;
  reducedNext.head(6) += dt * rate.head(6);
  const vec speedsNext = speeds + dt * input;
  CentroidalModelPinocchioMappingTpl<S> mapping(info);
  mapping.setPinocchioInterface(pin);
  rate.segment(6, info.generalizedCoordinatesNum) = mapping.getPinocchioJointVelocity(reducedNext, speedsNext);
  return rate;
}

// The flow above as the solver's dynamics.
class SpringDynamics final : public SystemDynamicsBaseAD {
 public:
  SpringDynamics(const PinocchioInterface& pinocchioInterface, const CentroidalModelInfo& info, std::vector<ContactPoints> contacts,
                 const SpringLaw& law, const ModelSettings& settings)
      : pinocchioInterfaceCppAd_(pinocchioInterface.toCppAd()), infoCppAd_(info.toCppAd()), contacts_(std::move(contacts)), law_(law) {
    if (contacts_.size() != N_TRAVEL) throw std::runtime_error("SpringDynamics: one travel state per contact");
    initialize(info.stateDim + info.actuatedDofNum + N_TRAVEL, info.actuatedDofNum, codeName("spring_dynamics", info.stateDim + info.actuatedDofNum + N_TRAVEL), settings.modelFolderCppAd, settings.recompileLibrariesCppAd,
               settings.verboseCppAd);
  }
  SpringDynamics* clone() const override { return new SpringDynamics(*this); }

 protected:
  SpringDynamics(const SpringDynamics& other) = default;
  vector_t getFlowMapParameters(scalar_t, const PreComputation&) const override { return law_.vec(); }
  size_t getNumFlowMapParameters() const override { return LAW_SIZE; }
  ad_vector_t systemFlowMap(ad_scalar_t, const ad_vector_t& state, const ad_vector_t& input, const ad_vector_t& parameters) const override {
    PinocchioInterfaceCppAd pin = pinocchioInterfaceCppAd_;  // a copy: the kinematics write into its data
    return springFlow(pin, infoCppAd_, contacts_, parameters, state, input);
  }

 private:
  PinocchioInterfaceCppAd pinocchioInterfaceCppAd_;
  CentroidalModelInfoCppAd infoCppAd_;
  std::vector<ContactPoints> contacts_;
  SpringLaw law_;
};

// A locked wrist joint, read from the optional table PLANNER_WRISTS. The planner's robot has the wrists locked at zero,
// so everything beyond a wrist joint is one rigid body that moves with the elbow joint. All places are in the elbow
// joint's frame.
struct WristJoint {
  std::string name;
  size_t parent = 0;            // the elbow joint, in the planner's robot
  double limit = 0.0;           // its motor's peak torque (N m)
  int contact = -1;             // the contact whose springs push on the bodies beyond it (-1: none)
  pinocchio::SE3 placement;     // the wrist joint's frame
  Eigen::Vector3d axis;         // its axis, in its own frame
  pinocchio::Inertia distal;    // everything beyond it, as one rigid body
};

// The static (holding) torque of every degree of freedom at a state, the base's six first, then the 23 joints: gravity
// minus J^T x wrench summed over the contacts. The torque that accelerates the limbs is not in it. Writes into pin
// (pass a copy).
template <typename S>
Eigen::Matrix<S, -1, 1> staticTorque(PinocchioInterfaceTpl<S>& pin, const CentroidalModelInfoTpl<S>& info, const std::vector<ContactPoints>& contacts,
                                     const Eigen::Matrix<S, -1, 1>& law, const Eigen::Matrix<S, -1, 1>& state) {
  const Eigen::Matrix<S, -1, 1> reduced = state.head(info.stateDim), speeds = state.segment(info.stateDim, info.actuatedDofNum);
  Eigen::Matrix<S, -1, 1> q, v;
  Eigen::Matrix<S, 3, 1> com;
  updateKinematics(pin, info, reduced, speeds, q, v, com);
  const auto& model = pin.getModel();
  auto& data = pin.getData();
  std::vector<Eigen::Matrix<S, 6, 1>> wrenches;
  Eigen::Matrix<S, 3, 1> forceSum, momentSum;
  springForces(model, data, com, contacts, law, wrenches, forceSum, momentSum);
  Eigen::Matrix<S, -1, 1> tau = pinocchio::computeGeneralizedGravity(model, data, q);
  pinocchio::computeJointJacobians(model, data, q);
  for (size_t c = 0; c < contacts.size(); ++c) {
    Eigen::Matrix<S, 6, Eigen::Dynamic> J(6, model.nv);
    J.setZero();
    pinocchio::getFrameJacobian(model, data, contacts[c].frameId, pinocchio::LOCAL_WORLD_ALIGNED, J);
    tau -= J.transpose() * wrenches[c];
  }
  return tau;
}

// The torque every motor must give at (state, input): the static torque above, plus the torque that accelerates the
// limbs, plus the torque that accelerates the motor's own rotor. The joint accelerations are the input. The base's
// acceleration follows from the momentum equation, A vdot + Adot v = hdot, with hdot from gravity and the springs.
// Inverse dynamics then gives the torque:
//   tau = M(q) vdot + C(q, v) v + g(q) - sum over contacts of J^T x wrench,
// plus rotor_j x its acceleration for joint j, where rotor_j is the rotor's inertia seen at the joint (gear ratio
// squared times the rotor's own; MuJoCo's "armature").
// The first six entries, the base's, are zero up to rounding, because they repeat the momentum equation; the RESULT
// line reports the largest of them (base_res) as a check. With wrists given, wristTau gets the torque each locked wrist
// joint holds. Writes into pin (pass a copy).
template <typename S>
Eigen::Matrix<S, -1, 1> motorTorque(PinocchioInterfaceTpl<S>& pin, const CentroidalModelInfoTpl<S>& info, const std::vector<ContactPoints>& contacts,
                                    const Eigen::Matrix<S, -1, 1>& law, const Eigen::Matrix<S, -1, 1>& state, const Eigen::Matrix<S, -1, 1>& input,
                                    const Eigen::Matrix<S, -1, 1>& rotor, const std::vector<WristJoint>* wrists = nullptr,
                                    Eigen::Matrix<S, -1, 1>* wristTau = nullptr) {
  using vec = Eigen::Matrix<S, -1, 1>;
  const size_t nj = info.actuatedDofNum;
  const vec reduced = state.head(info.stateDim), speeds = state.segment(info.stateDim, nj);
  vec q, v;
  Eigen::Matrix<S, 3, 1> com;
  updateKinematics(pin, info, reduced, speeds, q, v, com);
  const auto& model = pin.getModel();
  auto& data = pin.getData();
  std::vector<Eigen::Matrix<S, 6, 1>> wrenches;
  Eigen::Matrix<S, 3, 1> forceSum, momentSum;
  springForces(model, data, com, contacts, law, wrenches, forceSum, momentSum);
  // the momentum's rate: gravity and the springs
  Eigen::Matrix<S, 6, 1> hdot;
  hdot.template head<3>() = forceSum;
  hdot(2) -= info.robotMass * S(9.81);
  hdot.template tail<3>() = momentSum;
  // the base's acceleration from A vdot + Adot v = hdot; Adot v is the momentum's rate when nothing accelerates
  const Eigen::Matrix<S, 6, Eigen::Dynamic> A = getCentroidalMomentumMatrix(pin);  // a copy: the calls below write into data
  const Eigen::Matrix<S, 6, 6> Ab = A.template leftCols<6>();
  const Eigen::Matrix<S, 6, 6> AbInv = computeFloatingBaseCentroidalMomentumMatrixInverse(Ab);
  const vec still = vec::Zero(model.nv);
  const Eigen::Matrix<S, 6, 1> dAv = pinocchio::computeCentroidalMomentumTimeVariation(model, data, q, v, still).toVector();
  vec vdot(model.nv);
  vdot.head(6) = AbInv * (hdot - dAv - A.rightCols(nj) * input);
  vdot.tail(nj) = input;
  vec tau = pinocchio::rnea(model, data, q, v, vdot);
  pinocchio::computeJointJacobians(model, data, q);
  for (size_t c = 0; c < contacts.size(); ++c) {
    Eigen::Matrix<S, 6, Eigen::Dynamic> J(6, model.nv);
    J.setZero();
    pinocchio::getFrameJacobian(model, data, contacts[c].frameId, pinocchio::LOCAL_WORLD_ALIGNED, J);
    tau -= J.transpose() * wrenches[c];
  }
  tau.tail(nj) += rotor.cwiseProduct(input);
  // The torque each locked wrist joint must hold: the force it takes to move everything beyond the joint along with the
  // elbow (a_gf is the acceleration with gravity in it), minus the floor's push on the hand, as a torque about the
  // joint's axis. It equals inverse dynamics on the robot with all 29 joints and the wrists held at zero.
  if (wrists && wristTau) {
    wristTau->resize(wrists->size());
    for (size_t i = 0; i < wrists->size(); ++i) {
      const WristJoint& w = (*wrists)[i];
      const pinocchio::InertiaTpl<S> Y = w.distal.template cast<S>();
      const pinocchio::MotionTpl<S> vel = data.v[w.parent], acc = data.a_gf[w.parent];
      pinocchio::ForceTpl<S> f = Y * acc + vel.cross(Y * vel);  // in the elbow joint's frame
      if (w.contact >= 0) {
        const pinocchio::SE3Tpl<S> oMe = data.oMi[w.parent];
        const pinocchio::SE3Tpl<S> oMc = pinocchio::updateFramePlacement(model, data, contacts[w.contact].frameId);
        const Eigen::Matrix<S, 3, 1> force = wrenches[w.contact].template head<3>(), couple = wrenches[w.contact].template tail<3>();
        const Eigen::Matrix<S, 3, 1> arm = oMc.translation() - oMe.translation();
        const Eigen::Matrix<S, 3, 3> Rt = oMe.rotation().transpose();
        f.linear() -= Rt * force;
        f.angular() -= Rt * (couple + arm.cross(force));
      }
      // the moment in the wrist joint's own frame, about its origin (written out, because casting a whole placement to
      // the code generator's number type re-orthogonalizes its rotation with an SVD, which that type cannot do)
      const Eigen::Matrix<S, 3, 3> Rw = w.placement.rotation().template cast<S>();
      const Eigen::Matrix<S, 3, 1> pw = w.placement.translation().template cast<S>();
      const Eigen::Matrix<S, 3, 1> lin = f.linear(), ang = f.angular();
      const Eigen::Matrix<S, 3, 1> moment = Rw.transpose() * (ang - pw.cross(lin));
      (*wristTau)(i) = w.axis.template cast<S>().dot(moment);
    }
  }
  return tau;
}

// Motor rule: each joint's torque stays within scale x the motor's peak torque. The torque is the full one
// (motorTorque), or only the static one with `hold`. With `speedLine` the limit also shrinks with the joint's speed
// (see below). Rows are >= 0 when satisfied: scale - tau_j / limit_j and scale + tau_j / limit_j.
class SpringTorque final : public StateInputConstraintCppAd {
 public:
  SpringTorque(const PinocchioInterface& pinocchioInterface, const CentroidalModelInfo& info, std::vector<ContactPoints> contacts,
               const SpringLaw& law, scalar_t scale, vector_t rotor, std::vector<WristJoint> wrists, bool speedLine, const ModelSettings& settings,
               bool hold = false)
      : StateInputConstraintCppAd(ConstraintOrder::Linear),
        pinocchioInterfaceCppAd_(pinocchioInterface.toCppAd()),
        infoCppAd_(info.toCppAd()),
        contacts_(std::move(contacts)),
        law_(law),
        limits_(pinocchioInterface.getModel().effortLimit.tail(info.actuatedDofNum)),
        topSpeed_(pinocchioInterface.getModel().velocityLimit.tail(info.actuatedDofNum)),
        rotor_(std::move(rotor)),
        wrists_(std::move(wrists)),
        speedLine_(speedLine),
        hold_(hold),
        scale_(scale) {
    if (hold_ && !wrists_.empty()) throw std::runtime_error("the holding-torque motor rule (G1_TORQUE_HOLD) has no wrist rows");
    // each variant (wrist rows, torque-speed line, holding torque only) generates other code, so each has its own name
    initialize(info.stateDim + info.actuatedDofNum + N_TRAVEL, info.actuatedDofNum, LAW_SIZE + 1,
               codeName(std::string(wrists_.empty() ? "motor_torque" : "motor_torque_wrists") + (hold_ ? "_hold" : "") + (speedLine_ ? "_line" : ""),
                        info.stateDim + info.actuatedDofNum + N_TRAVEL),
               settings.modelFolderCppAd, settings.recompileLibrariesCppAd, settings.verboseCppAd);
  }
  SpringTorque* clone() const override { return new SpringTorque(*this); }
  size_t getNumConstraints(scalar_t) const override { return 2 * (limits_.size() + wrists_.size()); }
  vector_t getParameters(scalar_t, const PreComputation&) const override { return (vector_t(LAW_SIZE + 1) << law_.vec(), scale_).finished(); }

 private:
  SpringTorque(const SpringTorque& other) = default;
  ad_vector_t constraintFunction(ad_scalar_t, const ad_vector_t& state, const ad_vector_t& input, const ad_vector_t& parameters) const override {
    PinocchioInterfaceCppAd pin = pinocchioInterfaceCppAd_;
    const ad_vector_t law = parameters.head(LAW_SIZE);
    const ad_vector_t rotor = rotor_.cast<ad_scalar_t>();
    ad_vector_t wristTau;
    // G1_TORQUE_HOLD=1 counts only the torque that holds the pose against gravity and the floor. Caps on the speed
    // changes (PLANNER_DV_CAPS) can then bound the acceleration of the limbs.
    const ad_vector_t tau = hold_ ? staticTorque(pin, infoCppAd_, contacts_, law, state)
                                  : motorTorque(pin, infoCppAd_, contacts_, law, state, input, rotor, wrists_.empty() ? nullptr : &wrists_, &wristTau);
    const size_t n = limits_.size(), m = wrists_.size();  // the 23 motors, then the locked wrists' motors
    // The torque-speed line (G1_TORQUE_SPEED=1): a motor gives its peak torque at rest and none at its top speed. While
    // it drives the motion (torque and speed of one sign) the limit is peak x (1 - speed / top speed); while it brakes,
    // it is the peak. So the row for the positive direction loses the positive part of speed / top speed, and the row
    // for the negative direction the positive part of -speed / top speed. The positive part is smoothed over 0.02 (it
    // reads 0.01 at rest), so the rule has no kink. The locked wrists do not move.
    const size_t nj = infoCppAd_.actuatedDofNum;
    const ad_vector_t speeds = state.segment(infoCppAd_.stateDim, nj);
    auto positivePart = [](const ad_scalar_t& x) { return ad_scalar_t(0.5) * (x + CppAD::sqrt(x * x + ad_scalar_t(4e-4))); };
    ad_vector_t h(2 * (n + m));
    for (size_t j = 0; j < n + m; ++j) {
      const ad_scalar_t ratio = j < n ? tau(6 + j) / ad_scalar_t(limits_(j)) : wristTau(j - n) / ad_scalar_t(wrists_[j - n].limit);
      ad_scalar_t up = ad_scalar_t(0.0), down = ad_scalar_t(0.0);
      if (speedLine_ && j < n) {
        const ad_scalar_t pace = speeds(j) / ad_scalar_t(topSpeed_(j));
        up = positivePart(pace);
        down = positivePart(-pace);
      }
      h(j) = parameters(LAW_SIZE) - up - ratio;
      h(n + m + j) = parameters(LAW_SIZE) - down + ratio;
    }
    return h;
  }

  PinocchioInterfaceCppAd pinocchioInterfaceCppAd_;
  CentroidalModelInfoCppAd infoCppAd_;
  std::vector<ContactPoints> contacts_;
  SpringLaw law_;
  vector_t limits_;
  vector_t topSpeed_;
  vector_t rotor_;
  std::vector<WristJoint> wrists_;
  bool speedLine_;
  bool hold_;
  scalar_t scale_;
};

// Smooth-torque cost: a price on how fast each joint's static torque changes, so that the solver prefers torques that
// ramp to torques that jump. The change is taken along the step the solver makes from this moment (the state dt later,
// by the flow at this moment), so the term depends only on this moment's state and input, as a cost in OCS2 must. One
// residual per joint: the change per second as a fraction of the joint's peak torque (1/s; 20 is a fifth of the peak in
// 10 ms), times the square root of the weight G1_R_TAU. The cost is half the sum of their squares. It is a cost, not a
// rule: it shapes the plan, and planner/python/score.py does not count it. It uses the static torque, while the motor
// rule may also count the torque that accelerates the limbs and rotors.
class TorqueRate final : public StateInputCostGaussNewtonAd {
 public:
  TorqueRate(const PinocchioInterface& pinocchioInterface, const CentroidalModelInfo& info, std::vector<ContactPoints> contacts,
             const SpringLaw& law, scalar_t weight, const ModelSettings& settings)
      : pinocchioInterfaceCppAd_(pinocchioInterface.toCppAd()),
        infoCppAd_(info.toCppAd()),
        contacts_(std::move(contacts)),
        law_(law),
        limits_(pinocchioInterface.getModel().effortLimit.tail(info.actuatedDofNum)),
        weight_(weight) {
    initialize(info.stateDim + info.actuatedDofNum + N_TRAVEL, info.actuatedDofNum, LAW_SIZE + 1, codeName("spring_torque_rate", info.stateDim + info.actuatedDofNum + N_TRAVEL), settings.modelFolderCppAd,
               settings.recompileLibrariesCppAd, settings.verboseCppAd);
  }
  TorqueRate* clone() const override { return new TorqueRate(*this); }
  vector_t getParameters(scalar_t, const TargetTrajectories&, const PreComputation&) const override {
    return (vector_t(LAW_SIZE + 1) << law_.vec(), std::sqrt(weight_)).finished();
  }

 private:
  TorqueRate(const TorqueRate& other) = default;
  ad_vector_t costVectorFunction(ad_scalar_t, const ad_vector_t& state, const ad_vector_t& input, const ad_vector_t& parameters) override {
    const ad_vector_t law = parameters.head(LAW_SIZE);
    const ad_scalar_t dt = law(LAW_DT);
    PinocchioInterfaceCppAd pinFlow = pinocchioInterfaceCppAd_, pinNow = pinocchioInterfaceCppAd_, pinNext = pinocchioInterfaceCppAd_;
    const ad_vector_t next = state + dt * springFlow(pinFlow, infoCppAd_, contacts_, law, state, input);
    const ad_vector_t now = staticTorque(pinNow, infoCppAd_, contacts_, law, state);
    const ad_vector_t then = staticTorque(pinNext, infoCppAd_, contacts_, law, next);
    const size_t n = limits_.size(), first = now.size() - n;
    ad_vector_t r(n);
    for (size_t j = 0; j < n; ++j) r(j) = parameters(LAW_SIZE) * (then(first + j) - now(first + j)) / (dt * ad_scalar_t(limits_(j)));
    return r;
  }

  PinocchioInterfaceCppAd pinocchioInterfaceCppAd_;
  CentroidalModelInfoCppAd infoCppAd_;
  std::vector<ContactPoints> contacts_;
  SpringLaw law_;
  vector_t limits_;
  scalar_t weight_;
};

// ---- the holding torque, computed once per moment -------------------------------------------------------------------
// With G1_TORQUE_HOLD=1, the motor rule (SpringTorque with hold) and the smooth-torque cost (TorqueRate) both need the
// 23 joints' holding torque and its derivative at the same state. With G1_SHARE_HOLD=1 it is computed once: the solver
// calls request() at every moment before it evaluates the costs and rules there (with Request::Approximation when it
// wants derivatives), and the two terms below read the result. The numbers are the same; only the work is shared.
class HoldingTorque final : public PreComputation {
 public:
  HoldingTorque(const PinocchioInterface& pinocchioInterface, const CentroidalModelInfo& info, std::vector<ContactPoints> contacts,
                const SpringLaw& law, const ModelSettings& settings)
      : law_(law.vec()) {
    const size_t nx = info.stateDim + info.actuatedDofNum + N_TRAVEL, nj = info.actuatedDofNum;
    PinocchioInterfaceCppAd pinAd = pinocchioInterface.toCppAd();
    CentroidalModelInfoCppAd infoAd = info.toCppAd();
    auto f = [pinAd, infoAd, contacts, nj](const ad_vector_t& x, const ad_vector_t& p, ad_vector_t& y) {
      PinocchioInterfaceCppAd pin = pinAd;
      y = staticTorque(pin, infoAd, contacts, ad_vector_t(p), ad_vector_t(x)).tail(nj);
    };
    ad_.reset(new CppAdInterface(f, nx, LAW_SIZE, codeName("holding_torque", nx), settings.modelFolderCppAd));
    if (settings.recompileLibrariesCppAd) ad_->createModels(CppAdInterface::ApproximationOrder::First, settings.verboseCppAd);
    else ad_->loadModelsIfAvailable(CppAdInterface::ApproximationOrder::First, settings.verboseCppAd);
  }
  HoldingTorque* clone() const override { return new HoldingTorque(*this); }
  void request(RequestSet request, scalar_t, const vector_t& x, const vector_t&) override {
    if (!request.containsAny(Request::Cost + Request::SoftConstraint + Request::Constraint)) return;
    tau = ad_->getFunctionValue(x, law_);
    if (request.contains(Request::Approximation)) dtau = ad_->getJacobian(x, law_);
  }
  vector_t tau;   // the 23 joints' holding torque, N m
  matrix_t dtau;  // its derivative along the state (23 x state size), when the solver asked for derivatives

 private:
  HoldingTorque(const HoldingTorque& other) : PreComputation(other), ad_(new CppAdInterface(*other.ad_)), law_(other.law_) {}
  std::unique_ptr<CppAdInterface> ad_;
  vector_t law_;
};

namespace {
double positivePart(double x) { return 0.5 * (x + std::sqrt(x * x + 4e-4)); }       // as in SpringTorque
double positivePartSlope(double x) { return 0.5 * (1.0 + x / std::sqrt(x * x + 4e-4)); }
}  // namespace

// The holding-torque motor rule on the shared torque: the same rows as SpringTorque with hold (and the torque-speed
// line when speedLine), scale - up - tau_j / limit_j and scale - down + tau_j / limit_j, read off HoldingTorque.
class SharedMotorRule final : public StateInputConstraint {
 public:
  SharedMotorRule(const PinocchioInterface& pinocchioInterface, const CentroidalModelInfo& info, scalar_t scale, bool speedLine)
      : StateInputConstraint(ConstraintOrder::Linear),
        limits_(pinocchioInterface.getModel().effortLimit.tail(info.actuatedDofNum)),
        topSpeed_(pinocchioInterface.getModel().velocityLimit.tail(info.actuatedDofNum)),
        speedAt_(info.stateDim),
        scale_(scale),
        speedLine_(speedLine) {}
  SharedMotorRule* clone() const override { return new SharedMotorRule(*this); }
  size_t getNumConstraints(scalar_t) const override { return 2 * limits_.size(); }
  vector_t getValue(scalar_t, const vector_t& x, const vector_t&, const PreComputation& preComp) const override {
    const auto& hold = cast<HoldingTorque>(preComp);
    const size_t n = limits_.size();
    vector_t h(2 * n);
    for (size_t j = 0; j < n; ++j) {
      const double ratio = hold.tau(j) / limits_(j), pace = speedLine_ ? x(speedAt_ + j) / topSpeed_(j) : 0.0;
      h(j) = scale_ - (speedLine_ ? positivePart(pace) : 0.0) - ratio;
      h(n + j) = scale_ - (speedLine_ ? positivePart(-pace) : 0.0) + ratio;
    }
    return h;
  }
  VectorFunctionLinearApproximation getLinearApproximation(scalar_t t, const vector_t& x, const vector_t& u, const PreComputation& preComp) const override {
    const auto& hold = cast<HoldingTorque>(preComp);
    const size_t n = limits_.size();
    VectorFunctionLinearApproximation lin(2 * n, x.size(), u.size());
    lin.f = getValue(t, x, u, preComp);
    lin.dfdu.setZero();
    for (size_t j = 0; j < n; ++j) {
      lin.dfdx.row(j) = -hold.dtau.row(j) / limits_(j);
      lin.dfdx.row(n + j) = hold.dtau.row(j) / limits_(j);
      if (speedLine_) {
        const double pace = x(speedAt_ + j) / topSpeed_(j);
        lin.dfdx(j, speedAt_ + j) -= positivePartSlope(pace) / topSpeed_(j);
        lin.dfdx(n + j, speedAt_ + j) += positivePartSlope(-pace) / topSpeed_(j);
      }
    }
    return lin;
  }

 private:
  SharedMotorRule(const SharedMotorRule& other) = default;
  vector_t limits_, topSpeed_;
  size_t speedAt_;
  scalar_t scale_;
  bool speedLine_;
};

// The smooth-torque cost on the shared holding torque: the same residuals as TorqueRate, sqrt(weight) x (tau at the
// state dt later - tau now) / (dt x limit), with "tau now" read off HoldingTorque. Only "tau dt later" has its own
// generated code. Gauss-Newton: the cost is half the sum of squared residuals, its curvature J^T J.
class SharedTorqueRate final : public StateInputCost {
 public:
  SharedTorqueRate(const PinocchioInterface& pinocchioInterface, const CentroidalModelInfo& info, std::vector<ContactPoints> contacts,
                   const SpringLaw& law, scalar_t weight, const ModelSettings& settings)
      : limits_(pinocchioInterface.getModel().effortLimit.tail(info.actuatedDofNum)), law_(law.vec()), dt_(law.dt), weight_(weight),
        nx_(info.stateDim + info.actuatedDofNum + N_TRAVEL) {
    const size_t nx = nx_, nj = info.actuatedDofNum;
    PinocchioInterfaceCppAd pinAd = pinocchioInterface.toCppAd();
    CentroidalModelInfoCppAd infoAd = info.toCppAd();
    auto f = [pinAd, infoAd, contacts, nx, nj](const ad_vector_t& xu, const ad_vector_t& p, ad_vector_t& y) {
      PinocchioInterfaceCppAd pinFlow = pinAd, pinNext = pinAd;
      const ad_vector_t law = p, state = xu.head(nx), input = xu.tail(nj);
      const ad_vector_t next = state + law(LAW_DT) * springFlow(pinFlow, infoAd, contacts, law, state, input);
      y = staticTorque(pinNext, infoAd, contacts, law, next).tail(nj);
    };
    ad_.reset(new CppAdInterface(f, nx + nj, LAW_SIZE, codeName("holding_torque_next", nx), settings.modelFolderCppAd));
    if (settings.recompileLibrariesCppAd) ad_->createModels(CppAdInterface::ApproximationOrder::First, settings.verboseCppAd);
    else ad_->loadModelsIfAvailable(CppAdInterface::ApproximationOrder::First, settings.verboseCppAd);
  }
  SharedTorqueRate* clone() const override { return new SharedTorqueRate(*this); }
  scalar_t getValue(scalar_t, const vector_t& x, const vector_t& u, const TargetTrajectories&, const PreComputation& preComp) const override {
    vector_t xu(x.size() + u.size());
    xu << x, u;
    return 0.5 * residual(ad_->getFunctionValue(xu, law_), cast<HoldingTorque>(preComp).tau).squaredNorm();
  }
  ScalarFunctionQuadraticApproximation getQuadraticApproximation(scalar_t, const vector_t& x, const vector_t& u, const TargetTrajectories&,
                                                                 const PreComputation& preComp) const override {
    const auto& hold = cast<HoldingTorque>(preComp);
    vector_t xu(x.size() + u.size());
    xu << x, u;
    const vector_t r = residual(ad_->getFunctionValue(xu, law_), hold.tau);
    matrix_t J = ad_->getJacobian(xu, law_);   // d(tau later)/d(x, u)
    J.leftCols(x.size()) -= hold.dtau;
    const vector_t c = std::sqrt(weight_) / dt_ * limits_.cwiseInverse();
    J = c.asDiagonal() * J;
    ScalarFunctionQuadraticApproximation q;
    q.f = 0.5 * r.squaredNorm();
    q.dfdx = J.leftCols(x.size()).transpose() * r;
    q.dfdu = J.rightCols(u.size()).transpose() * r;
    q.dfdxx = J.leftCols(x.size()).transpose() * J.leftCols(x.size());
    q.dfdux = J.rightCols(u.size()).transpose() * J.leftCols(x.size());
    q.dfduu = J.rightCols(u.size()).transpose() * J.rightCols(u.size());
    return q;
  }

 private:
  SharedTorqueRate(const SharedTorqueRate& other)
      : StateInputCost(other), ad_(new CppAdInterface(*other.ad_)), limits_(other.limits_), law_(other.law_), dt_(other.dt_), weight_(other.weight_), nx_(other.nx_) {}
  vector_t residual(const vector_t& later, const vector_t& now) const {
    return (std::sqrt(weight_) / dt_) * (later - now).cwiseQuotient(limits_);
  }
  std::unique_ptr<CppAdInterface> ad_;
  vector_t limits_, law_;
  scalar_t dt_, weight_;
  size_t nx_;
};

// Heights of points on the body, as rules on the state. Two uses:
//   the sink limit: every contact point stays above -sinkMax (rows: z + sinkMax >= 0);
//   the end stance: the center of each sole and of the hand is at or below a set height (rows: tol - z >= 0) over the
//   plan's last moments.
// z is the height above the floor's surface. The offsets and the floor's height are run-time parameters.
class PointHeights final : public StateConstraintCppAd {
 public:
  // points: a frame and offsets in it; sign +1 for "above -offset", -1 for "below +offset"; offset per row
  PointHeights(const PinocchioInterface& pinocchioInterface, const CentroidalModelInfo& info, std::vector<ContactPoints> points, scalar_t sign,
               vector_t offsets, scalar_t floor, const std::string& name, const ModelSettings& settings)
      : StateConstraintCppAd(ConstraintOrder::Linear),
        pinocchioInterfaceCppAd_(pinocchioInterface.toCppAd()),
        infoCppAd_(info.toCppAd()),
        points_(std::move(points)),
        sign_(sign),
        offsets_(std::move(offsets)),
        floor_(floor) {
    size_t rows = 0;
    for (const auto& c : points_) rows += c.points.size();
    if (static_cast<size_t>(offsets_.size()) != rows) throw std::runtime_error("PointHeights: one offset per point");
    initialize(info.stateDim + info.actuatedDofNum + N_TRAVEL, rows + 1, codeName(name, info.stateDim + info.actuatedDofNum + N_TRAVEL), settings.modelFolderCppAd, settings.recompileLibrariesCppAd, settings.verboseCppAd);
  }
  PointHeights* clone() const override { return new PointHeights(*this); }
  size_t getNumConstraints(scalar_t) const override { return offsets_.size(); }
  vector_t getParameters(scalar_t, const PreComputation&) const override { return (vector_t(offsets_.size() + 1) << offsets_, floor_).finished(); }
  void activeFrom(scalar_t time) { activeFrom_ = time; }  // the rule holds from this time on (default: always)
  bool isActive(scalar_t time) const override { return time >= activeFrom_; }

 private:
  PointHeights(const PointHeights& other) = default;
  ad_vector_t constraintFunction(ad_scalar_t, const ad_vector_t& state, const ad_vector_t& parameters) const override {
    const auto& model = pinocchioInterfaceCppAd_.getModel();
    auto data = pinocchioInterfaceCppAd_.getData();
    const ad_vector_t q = state.segment(6, infoCppAd_.generalizedCoordinatesNum);
    pinocchio::forwardKinematics(model, data, q);
    ad_vector_t h(offsets_.size());
    const ad_scalar_t floor = parameters(offsets_.size());
    size_t row = 0;
    for (const auto& c : points_) {
      const auto& pose = pinocchio::updateFramePlacement(model, data, c.frameId);
      for (const vector3_t& o : c.points) {
        const ad_scalar_t z = (pose.translation() + pose.rotation() * o.cast<ad_scalar_t>())(2) - ad_scalar_t(c.radius) - floor;
        h(row) = ad_scalar_t(sign_) * z + parameters(row);
        ++row;
      }
    }
    return h;
  }

  PinocchioInterfaceCppAd pinocchioInterfaceCppAd_;
  CentroidalModelInfoCppAd infoCppAd_;
  std::vector<ContactPoints> points_;
  scalar_t sign_;
  vector_t offsets_;
  scalar_t floor_;
  scalar_t activeFrom_ = -1e9;
};

// At least one hand on the floor at the end (G1_HANDS=2): the lower of the two hands is at or below a set height. The
// lower height is taken as a soft minimum with smoothing s, -s log(exp(-a/s) + exp(-b/s)): it is the lower height when
// the two differ by more than a few s, and s log 2 under it when they are equal. Heights are above the floor's surface.
// One row, >= 0 when satisfied: the tolerance minus the soft minimum.
class LowestHand final : public StateConstraintCppAd {
 public:
  LowestHand(const PinocchioInterface& pinocchioInterface, const CentroidalModelInfo& info, size_t rightFrame, size_t leftFrame, scalar_t tol,
             scalar_t smoothing, scalar_t floor, const ModelSettings& settings)
      : StateConstraintCppAd(ConstraintOrder::Linear),
        pinocchioInterfaceCppAd_(pinocchioInterface.toCppAd()),
        infoCppAd_(info.toCppAd()),
        rightFrame_(rightFrame),
        leftFrame_(leftFrame),
        tol_(tol),
        smoothing_(smoothing),
        floor_(floor) {
    initialize(info.stateDim + info.actuatedDofNum + N_TRAVEL, 3, codeName("lowest_hand", info.stateDim + info.actuatedDofNum + N_TRAVEL),
               settings.modelFolderCppAd, settings.recompileLibrariesCppAd, settings.verboseCppAd);
  }
  LowestHand* clone() const override { return new LowestHand(*this); }
  size_t getNumConstraints(scalar_t) const override { return 1; }
  vector_t getParameters(scalar_t, const PreComputation&) const override { return (vector_t(3) << tol_, smoothing_, floor_).finished(); }
  void activeFrom(scalar_t time) { activeFrom_ = time; }  // the rule holds from this time on (default: always)
  bool isActive(scalar_t time) const override { return time >= activeFrom_; }

 private:
  LowestHand(const LowestHand& other) = default;
  ad_vector_t constraintFunction(ad_scalar_t, const ad_vector_t& state, const ad_vector_t& parameters) const override {
    const auto& model = pinocchioInterfaceCppAd_.getModel();
    auto data = pinocchioInterfaceCppAd_.getData();
    const ad_vector_t q = state.segment(6, infoCppAd_.generalizedCoordinatesNum);
    pinocchio::forwardKinematics(model, data, q);
    const ad_scalar_t s = parameters(1), floor = parameters(2);
    const ad_scalar_t a = pinocchio::updateFramePlacement(model, data, rightFrame_).translation()(2) - floor;
    const ad_scalar_t b = pinocchio::updateFramePlacement(model, data, leftFrame_).translation()(2) - floor;
    // the soft minimum, written about the lower height so that neither exponential can overflow
    const ad_scalar_t low = CppAD::CondExpLt(a, b, a, b);
    const ad_scalar_t soft = low - s * log(exp(-(a - low) / s) + exp(-(b - low) / s));
    ad_vector_t h(1);
    h(0) = parameters(0) - soft;
    return h;
  }

  PinocchioInterfaceCppAd pinocchioInterfaceCppAd_;
  CentroidalModelInfoCppAd infoCppAd_;
  size_t rightFrame_, leftFrame_;
  scalar_t tol_, smoothing_, floor_;
  scalar_t activeFrom_ = -1e9;
};

// Least support: the springs' vertical forces add up to at least a fraction of the body's weight, so the plan cannot
// fly. Optional (G1_MIN_SUPPORT, off by default), since nothing in physics forbids a hop. One row, >= 0 when satisfied:
// (sum of vertical spring forces) / (m g) - fraction.
class MinSupport final : public StateInputConstraintCppAd {
 public:
  MinSupport(const PinocchioInterface& pinocchioInterface, const CentroidalModelInfo& info, std::vector<ContactPoints> contacts,
             const SpringLaw& law, scalar_t fraction, const ModelSettings& settings)
      : StateInputConstraintCppAd(ConstraintOrder::Linear),
        pinocchioInterfaceCppAd_(pinocchioInterface.toCppAd()),
        infoCppAd_(info.toCppAd()),
        contacts_(std::move(contacts)),
        law_(law),
        fraction_(fraction) {
    initialize(info.stateDim + info.actuatedDofNum + N_TRAVEL, info.actuatedDofNum, LAW_SIZE + 1, codeName("min_support", info.stateDim + info.actuatedDofNum + N_TRAVEL), settings.modelFolderCppAd,
               settings.recompileLibrariesCppAd, settings.verboseCppAd);
  }
  MinSupport* clone() const override { return new MinSupport(*this); }
  size_t getNumConstraints(scalar_t) const override { return 1; }
  vector_t getParameters(scalar_t, const PreComputation&) const override { return (vector_t(LAW_SIZE + 1) << law_.vec(), fraction_).finished(); }

 private:
  MinSupport(const MinSupport& other) = default;
  ad_vector_t constraintFunction(ad_scalar_t, const ad_vector_t& state, const ad_vector_t&, const ad_vector_t& parameters) const override {
    PinocchioInterfaceCppAd pin = pinocchioInterfaceCppAd_;
    const ad_vector_t reduced = state.head(infoCppAd_.stateDim), speeds = state.segment(infoCppAd_.stateDim, infoCppAd_.actuatedDofNum);
    ad_vector_t q, v;
    ad_vector3_t com;
    updateKinematics(pin, infoCppAd_, reduced, speeds, q, v, com);
    std::vector<ad_vector6_t> wrenches;
    ad_vector3_t forceSum, momentSum;
    const ad_vector_t law = parameters.head(LAW_SIZE);
    springForces(pin.getModel(), pin.getData(), com, contacts_, law, wrenches, forceSum, momentSum);
    ad_vector_t h(1);
    h(0) = forceSum(2) / (infoCppAd_.robotMass * ad_scalar_t(9.81)) - parameters(LAW_SIZE);
    return h;
  }

  PinocchioInterfaceCppAd pinocchioInterfaceCppAd_;
  CentroidalModelInfoCppAd infoCppAd_;
  std::vector<ContactPoints> contacts_;
  SpringLaw law_;
  scalar_t fraction_;
};

// Limit on the creep of loaded points. The friction model needs a little sliding to push sideways (force = ct x sliding
// speed at low speed), so a loaded point may creep, but no faster than the limit. One row per point, >= 0 when
// satisfied:
//   limit - sqrt(load) x sliding speed,   load = fn / (fn + f0), near 1 for a point that carries weight, 0 in the air.
// The limit is shared with the caller, who keeps it out of reach in the first stage of a cold solve, because the
// starting guess slides its feet.
class NoTravel final : public StateInputConstraintCppAd {
 public:
  NoTravel(const PinocchioInterface& pinocchioInterface, const CentroidalModelInfo& info, std::vector<ContactPoints> contacts,
           const SpringLaw& law, std::shared_ptr<scalar_t> limit, scalar_t f0, const ModelSettings& settings)
      : StateInputConstraintCppAd(ConstraintOrder::Linear),
        pinocchioInterfaceCppAd_(pinocchioInterface.toCppAd()),
        infoCppAd_(info.toCppAd()),
        contacts_(std::move(contacts)),
        law_(law),
        limit_(std::move(limit)),
        f0_(f0) {
    for (const auto& c : contacts_) rows_ += c.points.size();
    initialize(info.stateDim + info.actuatedDofNum + N_TRAVEL, info.actuatedDofNum, LAW_SIZE + 2, codeName("no_travel", info.stateDim + info.actuatedDofNum + N_TRAVEL), settings.modelFolderCppAd,
               settings.recompileLibrariesCppAd, settings.verboseCppAd);
  }
  NoTravel* clone() const override { return new NoTravel(*this); }
  size_t getNumConstraints(scalar_t) const override { return rows_; }
  vector_t getParameters(scalar_t, const PreComputation&) const override { return (vector_t(LAW_SIZE + 2) << law_.vec(), *limit_, f0_).finished(); }

 private:
  NoTravel(const NoTravel& other) = default;
  ad_vector_t constraintFunction(ad_scalar_t, const ad_vector_t& state, const ad_vector_t&, const ad_vector_t& parameters) const override {
    PinocchioInterfaceCppAd pin = pinocchioInterfaceCppAd_;
    const ad_vector_t reduced = state.head(infoCppAd_.stateDim), speeds = state.segment(infoCppAd_.stateDim, infoCppAd_.actuatedDofNum);
    ad_vector_t q, v;
    ad_vector3_t com;
    updateKinematics(pin, infoCppAd_, reduced, speeds, q, v, com);
    std::vector<ad_vector6_t> wrenches;
    ad_vector3_t forceSum, momentSum;
    std::vector<ad_scalar_t> depths, normals, slides2;
    const ad_vector_t law = parameters.head(LAW_SIZE);
    springForces(pin.getModel(), pin.getData(), com, contacts_, law, wrenches, forceSum, momentSum, &depths, &normals, &slides2);
    const ad_scalar_t limit = parameters(LAW_SIZE), f0 = parameters(LAW_SIZE + 1);
    ad_vector_t h(rows_);
    for (size_t i = 0; i < rows_; ++i) h(i) = limit - sqrt(normals[i] / (normals[i] + f0) * slides2[i] + ad_scalar_t(1e-8));
    return h;
  }

  PinocchioInterfaceCppAd pinocchioInterfaceCppAd_;
  CentroidalModelInfoCppAd infoCppAd_;
  std::vector<ContactPoints> contacts_;
  SpringLaw law_;
  std::shared_ptr<scalar_t> limit_;
  scalar_t f0_;
  size_t rows_ = 0;
};

// Limit on how far a contact slides while it carries weight: each contact's travel state (its points' sliding weighted
// by the force they carry) stays within a budget. The soft friction needs some sliding to push sideways, about
// (sideways impulse) / (points x ct) of travel; the budget allows that and stops skating. Rows >= 0 when satisfied:
// budget - travel, one per contact. The budget is shared with the caller, who keeps it out of reach in the first stage
// of a cold solve, because the starting guess slides its feet.
class TravelBudget final : public StateConstraint {
 public:
  TravelBudget(size_t stateDim, std::shared_ptr<scalar_t> budget) : StateConstraint(ConstraintOrder::Linear), stateDim_(stateDim), budget_(std::move(budget)) {}
  TravelBudget* clone() const override { return new TravelBudget(*this); }
  size_t getNumConstraints(scalar_t) const override { return N_TRAVEL; }
  vector_t getValue(scalar_t, const vector_t& x, const PreComputation&) const override {
    return vector_t::Constant(N_TRAVEL, *budget_) - x.tail(N_TRAVEL);
  }
  VectorFunctionLinearApproximation getLinearApproximation(scalar_t, const vector_t& x, const PreComputation&) const override {
    VectorFunctionLinearApproximation h;
    h.f = vector_t::Constant(N_TRAVEL, *budget_) - x.tail(N_TRAVEL);
    h.dfdx = matrix_t::Zero(N_TRAVEL, stateDim_);
    h.dfdx.rightCols(N_TRAVEL) = -matrix_t::Identity(N_TRAVEL, N_TRAVEL);
    return h;
  }

 private:
  TravelBudget(const TravelBudget& other) = default;
  size_t stateDim_;
  std::shared_ptr<scalar_t> budget_;
};

// The root frame stays within tiltMax of upright: cos(pitch) x cos(roll) >= cos(tiltMax), the height of the frame's own
// up-axis. Unlike a pitch limit it also stops a roll-over. The root frame is the pelvis only in the chart with
// PLANNER_TILT = 0. Optional (G1_TILT_MAX, off by default).
class TiltLimit final : public StateConstraint {
 public:
  TiltLimit(size_t stateDim, scalar_t tiltMax) : StateConstraint(ConstraintOrder::Linear), stateDim_(stateDim), cosMax_(std::cos(tiltMax)) {}
  TiltLimit* clone() const override { return new TiltLimit(*this); }
  size_t getNumConstraints(scalar_t) const override { return 1; }
  vector_t getValue(scalar_t, const vector_t& x, const PreComputation&) const override {
    return vector_t::Constant(1, std::cos(x(10)) * std::cos(x(11)) - cosMax_);
  }
  VectorFunctionLinearApproximation getLinearApproximation(scalar_t, const vector_t& x, const PreComputation&) const override {
    VectorFunctionLinearApproximation h;
    h.f = vector_t::Constant(1, std::cos(x(10)) * std::cos(x(11)) - cosMax_);
    h.dfdx = matrix_t::Zero(1, stateDim_);
    h.dfdx(0, 10) = -std::sin(x(10)) * std::cos(x(11));
    h.dfdx(0, 11) = -std::cos(x(10)) * std::sin(x(11));
    return h;
  }

 private:
  TiltLimit(const TiltLimit& other) = default;
  size_t stateDim_;
  scalar_t cosMax_;
};

// 0 <= v <= 1, for doubles and for CppAD types.
template <typename S>
S clamp01(const S& v) {
  const S zero(0.0), one(1.0);
  return selectGe(zero, v, zero, selectGe(v, one, one, v));
}

// The distance between two segments, p1 q1 and p2 q2 (Ericson, Real-Time Collision Detection, section 5.1.9), written
// with selections instead of branches so that CppAD can differentiate it. Both segments must have length.
template <typename S>
S segmentDistance(const Eigen::Matrix<S, 3, 1>& p1, const Eigen::Matrix<S, 3, 1>& q1, const Eigen::Matrix<S, 3, 1>& p2,
                  const Eigen::Matrix<S, 3, 1>& q2) {
  using std::sqrt;
  using vec3 = Eigen::Matrix<S, 3, 1>;
  const vec3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
  const S a = d1.dot(d1), e = d2.dot(d2), f = d2.dot(r), c = d1.dot(r), b = d1.dot(d2);
  const S zero(0.0), one(1.0), tiny(1e-10);
  const S denom = a * e - b * b;  // zero when the segments are parallel: then any point of the first will do, take its start
  const S sFree = selectGe(denom, tiny, S((b * f - c * e) / selectGe(denom, tiny, denom, one)), zero);
  const S s0 = clamp01(sFree);
  const S t0 = (b * s0 + f) / e;
  const S s = selectGe(zero, t0, clamp01(S(-c / a)), selectGe(t0, one, clamp01(S((b - c) / a)), s0));
  const S t = clamp01(t0);
  const vec3 gap = (p1 + d1 * s) - (p2 + d2 * t);
  return sqrt(gap.dot(gap) + S(1e-10));
}

// Reads the simulator's collision shapes (PLANNER_SHAPES) and ties each to its link's frame in the model.
std::vector<Shape> loadShapes(const std::string& file, const pinocchio::Model& model) {
  std::vector<Shape> shapes;
  std::ifstream in(file);
  if (!in) throw std::runtime_error("shapes: cannot read " + file);
  std::string line;
  std::getline(in, line);  // the header
  while (std::getline(in, line)) {
    std::vector<std::string> cell;
    for (std::stringstream ss(line); ss.good();) { std::string item; std::getline(ss, item, ','); cell.push_back(item); }
    if (cell.size() < 14) continue;
    Shape s;
    s.name = cell[0]; s.link = cell[1]; s.group = cell[2]; s.side = cell[3];
    s.radius = std::stod(cell[4]);
    s.a << std::stod(cell[5]), std::stod(cell[6]), std::stod(cell[7]);
    s.b << std::stod(cell[8]), std::stod(cell[9]), std::stod(cell[10]);
    s.floor = std::stoi(cell[11]) != 0; s.pair = std::stoi(cell[12]) != 0; s.palm = std::stoi(cell[13]) != 0;
    if (!model.existFrame(s.link)) throw std::runtime_error("shapes: the robot file has no link " + s.link);
    s.frameId = model.getFrameId(s.link);
    shapes.push_back(s);
  }
  if (shapes.empty()) throw std::runtime_error("shapes: nothing in " + file);
  return shapes;
}

// Bodies do not pass through the floor or each other, checked on the simulator's collision shapes.
//   floor rows  every shape but the feet and the right hand stays above the floor's surface: one row per end ball of
//               each capsule, its lowest point's height. The soles and the right hand may touch: they are the contacts.
//   pair rows   each arm shape against each leg and foot shape (both sides), and each left leg and foot shape against
//               each right one: the distance between the two capsules' axes minus the two radii.
// Rows >= 0 when clear.
class ShapeClear final : public StateConstraintCppAd {
 public:
  ShapeClear(const PinocchioInterface& pinocchioInterface, size_t stateDim, size_t generalizedCoordinatesNum, std::vector<Shape> shapes, scalar_t floor,
             const ModelSettings& settings)
      : StateConstraintCppAd(ConstraintOrder::Linear), pinocchioInterfaceCppAd_(pinocchioInterface.toCppAd()), nq_(generalizedCoordinatesNum),
        shapes_(std::move(shapes)), floor_(floor) {
    for (size_t i = 0; i < shapes_.size(); ++i) {
      if (!shapes_[i].floor) continue;
      floorShapes_.push_back(i);
      names_.push_back("floor:" + shapes_[i].name);
      if (!shapes_[i].ball()) names_.push_back("floor:" + shapes_[i].name + ":b");
    }
    auto limb = [&](size_t i) { return shapes_[i].pair && (shapes_[i].group == "leg" || shapes_[i].group == "foot"); };
    for (size_t i = 0; i < shapes_.size(); ++i) {
      for (size_t j = 0; j < shapes_.size(); ++j) {
        const bool armLeg = shapes_[i].pair && shapes_[i].group == "arm" && limb(j);
        const bool legLeg = limb(i) && limb(j) && shapes_[i].side == "left" && shapes_[j].side == "right";
        if (!armLeg && !legLeg) continue;
        if (shapes_[i].ball() || shapes_[j].ball()) throw std::runtime_error("ShapeClear: the pair rule is written for capsules");
        pairs_.emplace_back(i, j);
        names_.push_back(shapes_[i].name + "|" + shapes_[j].name);
      }
    }
    initialize(stateDim, 1, codeName("shape_clear", stateDim), settings.modelFolderCppAd, settings.recompileLibrariesCppAd, settings.verboseCppAd);
  }
  ShapeClear* clone() const override { return new ShapeClear(*this); }
  size_t getNumConstraints(scalar_t) const override { return names_.size(); }
  vector_t getParameters(scalar_t, const PreComputation&) const override { return vector_t::Constant(1, floor_); }
  const std::string& rowName(size_t row) const { return names_[row]; }
  size_t floorRows() const { return names_.size() - pairs_.size(); }
  size_t pairRows() const { return pairs_.size(); }

 private:
  ShapeClear(const ShapeClear& other) = default;
  ad_vector_t constraintFunction(ad_scalar_t, const ad_vector_t& state, const ad_vector_t& parameters) const override {
    const auto& model = pinocchioInterfaceCppAd_.getModel();
    auto data = pinocchioInterfaceCppAd_.getData();
    const ad_vector_t q = state.segment(6, nq_);
    pinocchio::forwardKinematics(model, data, q);
    std::vector<ad_vector3_t> A(shapes_.size()), B(shapes_.size());
    for (size_t i = 0; i < shapes_.size(); ++i) {
      if (!shapes_[i].floor && !shapes_[i].pair) continue;
      const auto& pose = pinocchio::updateFramePlacement(model, data, shapes_[i].frameId);
      A[i] = pose.translation() + pose.rotation() * shapes_[i].a.cast<ad_scalar_t>();
      B[i] = pose.translation() + pose.rotation() * shapes_[i].b.cast<ad_scalar_t>();
    }
    ad_vector_t clear(names_.size());
    size_t row = 0;
    for (size_t i : floorShapes_) {
      clear(row++) = A[i](2) - ad_scalar_t(shapes_[i].radius) - parameters(0);
      if (!shapes_[i].ball()) clear(row++) = B[i](2) - ad_scalar_t(shapes_[i].radius) - parameters(0);
    }
    for (const auto& pr : pairs_) {
      clear(row++) = segmentDistance(A[pr.first], B[pr.first], A[pr.second], B[pr.second]) - ad_scalar_t(shapes_[pr.first].radius + shapes_[pr.second].radius);
    }
    return clear;
  }

  PinocchioInterfaceCppAd pinocchioInterfaceCppAd_;
  size_t nq_;
  std::vector<Shape> shapes_;
  scalar_t floor_;
  std::vector<size_t> floorShapes_;
  std::vector<std::pair<size_t, size_t>> pairs_;
  std::vector<std::string> names_;
};

// The plan ends at rest: from fromTime on, each momentum number changes at a rate within tol. The rate is the first six
// rows of the problem's own dynamics, so the rule says that the spring forces balance the weight. Rows >= 0 when
// satisfied: tol - rate and tol + rate.
class RestAtEnd final : public StateInputConstraint {
 public:
  RestAtEnd(const SystemDynamicsBase& dynamics, scalar_t fromTime, scalar_t tol)
      : StateInputConstraint(ConstraintOrder::Linear), dynamicsPtr_(dynamics.clone()), fromTime_(fromTime), tol_(tol) {}
  RestAtEnd* clone() const override { return new RestAtEnd(*dynamicsPtr_, fromTime_, tol_); }
  bool isActive(scalar_t time) const override { return time >= fromTime_; }
  size_t getNumConstraints(scalar_t) const override { return 12; }
  vector_t getValue(scalar_t t, const vector_t& x, const vector_t& u, const PreComputation& preComp) const override {
    const vector_t rate = dynamicsPtr_->computeFlowMap(t, x, u, preComp).head(6);
    vector_t h(12);
    h.head(6) = (tol_ - rate.array()).matrix();
    h.tail(6) = (tol_ + rate.array()).matrix();
    return h;
  }
  VectorFunctionLinearApproximation getLinearApproximation(scalar_t t, const vector_t& x, const vector_t& u,
                                                           const PreComputation& preComp) const override {
    const VectorFunctionLinearApproximation dyn = dynamicsPtr_->linearApproximation(t, x, u, preComp);
    VectorFunctionLinearApproximation h;
    h.f.resize(12);
    h.f.head(6) = (tol_ - dyn.f.head(6).array()).matrix();
    h.f.tail(6) = (tol_ + dyn.f.head(6).array()).matrix();
    h.dfdx.resize(12, x.size());
    h.dfdx.topRows(6) = -dyn.dfdx.topRows(6);
    h.dfdx.bottomRows(6) = dyn.dfdx.topRows(6);
    h.dfdu.resize(12, u.size());
    h.dfdu.topRows(6) = -dyn.dfdu.topRows(6);
    h.dfdu.bottomRows(6) = dyn.dfdu.topRows(6);
    return h;
  }

 private:
  std::unique_ptr<SystemDynamicsBase> dynamicsPtr_;
  scalar_t fromTime_, tol_;
};

// The options of StanceInitializer (described there).
struct StanceWalkOptions {
  vector_t via;
  scalar_t viaTime = 0.0;
  scalar_t seedTime = -1.0;
  std::function<Eigen::Vector2d(const vector_t&)> feet;
  std::function<vector_t(const vector_t&, const vector_t&)> momentum;
};

// The starting guess of a cold solve. OCS2's default guess holds the start state still; the hand then stays far outside
// the reach of the floor's springs and nothing pulls it down. This guess walks the pose toward a seed stance over the
// horizon: base height, pitch, roll and the joints straight toward the seed's, the momentum toward zero, base x, y and
// yaw kept. The joint speeds are those of that walk. The guess does not obey the dynamics; the solver repairs that.
class StanceInitializer final : public Initializer {
 public:
  using Options = StanceWalkOptions;
  // seed: the 35-number stance. nj: the number of joints. lift: how far a pose (the 35 numbers) must rise so that
  // nothing is under the floor; with it the walk rides on the floor instead of passing through it.
  //
  // Options, all off unless set:
  //   via, viaTime   the walk goes to this pose first and reaches it at viaTime, then goes on to the seed;
  //   seedTime       when it reaches the seed; it then holds the seed to the end (default: the final time, no hold);
  //   feet           where the feet are over the floor (the midpoint of the two soles): the walk keeps them there, by
  //                  moving the pelvis sideways, instead of leaving the pelvis in place and sliding the feet;
  //   momentum       the momentum a pose has when it moves at a given rate: the walk carries the momentum of its own
  //                  motion, instead of a momentum that fades to zero while the body moves.
  StanceInitializer(vector_t seed, scalar_t finalTime, size_t nj, std::function<scalar_t(const vector_t&)> lift = nullptr, Options options = Options())
      : seed_(std::move(seed)), finalTime_(finalTime), nj_(nj), lift_(std::move(lift)), opt_(std::move(options)) {}
  StanceInitializer* clone() const override { return new StanceInitializer(*this); }
  void compute(scalar_t time, const vector_t& state, scalar_t nextTime, vector_t& input, vector_t& nextState) override {
    const scalar_t dt = nextTime - time;
    const bool toVia = opt_.via.size() > 0 && time < opt_.viaTime - 1e-9;
    const vector_t& target = toVia ? opt_.via : seed_;
    const scalar_t reach = toVia ? opt_.viaTime : (opt_.seedTime > 0.0 ? opt_.seedTime : finalTime_);
    const scalar_t a = std::min(dt / std::max(reach - time, dt), 1.0);
    const int n35 = seed_.size(), nj = nj_;
    nextState = state;
    for (int i = 0; i < 6; ++i) nextState(i) -= a * state(i);                      // momentum toward zero (replaced below with the momentum option)
    for (int i : {8, 10, 11}) nextState(i) += a * (target(i) - state(i));           // base height, pitch, roll toward the target pose
    for (int i = 12; i < n35; ++i) nextState(i) += a * (target(i) - state(i));      // joints toward it
    if (opt_.feet) nextState.segment(6, 2) += opt_.feet(state.head(n35)) - opt_.feet(nextState.head(n35));  // the feet stay where they are
    if (lift_) nextState(8) += lift_(nextState.head(n35));                         // and up, where something would be under the floor
    if (opt_.momentum) nextState.head(6) = opt_.momentum(nextState.head(n35), (nextState.segment(6, n35 - 6) - state.segment(6, n35 - 6)) / dt);
    nextState.segment(n35, nj) = (nextState.segment(n35 - nj, nj) - state.segment(n35 - nj, nj)) / dt;  // the speeds of that walk
    input = (nextState.segment(n35, nj) - state.segment(n35, nj)) / dt;                    // and their changes
  }

 private:
  vector_t seed_;
  scalar_t finalTime_;
  size_t nj_;
  std::function<scalar_t(const vector_t&)> lift_;
  Options opt_;
};

// The starting guess as a simulation: a spring-damper on each joint drives it toward the seed stance (speed change = kp
// x angle error - kd x speed, within aMax), and the model's own dynamics do the rest, with the solver's own step. This
// guess obeys the dynamics exactly.
class RolloutInitializer final : public Initializer {
 public:
  RolloutInitializer(const SystemDynamicsBase& dynamics, vector_t seed, size_t nj, scalar_t kp, scalar_t kd, scalar_t aMax)
      : dynamicsPtr_(dynamics.clone()), seed_(std::move(seed)), nj_(nj), kp_(kp), kd_(kd), aMax_(aMax) {}
  RolloutInitializer* clone() const override { return new RolloutInitializer(*dynamicsPtr_, seed_, nj_, kp_, kd_, aMax_); }
  void compute(scalar_t time, const vector_t& state, scalar_t nextTime, vector_t& input, vector_t& nextState) override {
    const int n35 = seed_.size(), nj = nj_;
    const vector_t error = seed_.tail(nj) - state.segment(n35 - nj, nj);
    input = (kp_ * error - kd_ * state.segment(n35, nj)).cwiseMax(-aMax_).cwiseMin(aMax_);
    nextState = state + (nextTime - time) * dynamicsPtr_->computeFlowMap(time, state, input, preComputation_);
  }

 private:
  std::unique_ptr<SystemDynamicsBase> dynamicsPtr_;
  PreComputation preComputation_;
  vector_t seed_;
  size_t nj_;
  scalar_t kp_, kd_, aMax_;
};

std::unique_ptr<PenaltyBase> relaxedBarrier(double mu, double delta) {
  return std::unique_ptr<PenaltyBase>(new RelaxedBarrierPenalty(RelaxedBarrierPenalty::Config(mu, delta)));
}
// A penalty that is exactly zero once the rule holds by the margin delta, and grows like mu x (excess)^2 / 2 beyond the
// limit (OCS2's PieceWisePolynomialBarrierPenalty). With h the room left, it is
//   zero                                                              for h >= delta,
//   mu x (-h^3 / (6 delta) + h^2 / 2 - delta h / 2 + delta^2 / 6)     for 0 < h < delta,
//   mu x (h^2 / 2 - delta h / 2 + delta^2 / 6)                        for h <= 0.
// At the limit itself it costs mu delta^2 / 6 and its slope has size mu delta / 2, so the margin also sets how
// expensive the limit is. The solver integrates costs over time, so a row counts its price times the step at each
// moment. Unlike a log barrier it pays nothing for extra margin: a log barrier rewards lifting the feet (more room over
// the sink limit) and unloading the legs (more torque margin), which leads to jumps.
std::unique_ptr<PenaltyBase> flat(double mu, double delta) {
  return std::unique_ptr<PenaltyBase>(new PieceWisePolynomialBarrierPenalty(PieceWisePolynomialBarrierPenalty::Config(mu, delta)));
}
// A penalty times a factor that can change between the stages of a solve. The limb-against-limb rows of ShapeClear
// start a cold solve cheap and end at their full price (see the solve loop). The starting guess is a straight walk of
// the joints and may bring limbs through each other; at full price the solver's first step would answer with extreme
// speed changes. The floor rows are not ramped, because a plan that falls through the floor early cannot be repaired
// later; the starting guess rides on the floor instead (StanceInitializer's lift).
class ScaledPenalty final : public PenaltyBase {
 public:
  ScaledPenalty(std::unique_ptr<PenaltyBase> inner, std::shared_ptr<scalar_t> scale) : inner_(std::move(inner)), scale_(std::move(scale)) {}
  ScaledPenalty* clone() const override { return new ScaledPenalty(std::unique_ptr<PenaltyBase>(inner_->clone()), scale_); }
  std::string name() const override { return "ScaledPenalty"; }
  scalar_t getValue(scalar_t t, scalar_t h) const override { return *scale_ * inner_->getValue(t, h); }
  scalar_t getDerivative(scalar_t t, scalar_t h) const override { return *scale_ * inner_->getDerivative(t, h); }
  scalar_t getSecondDerivative(scalar_t t, scalar_t h) const override { return *scale_ * inner_->getSecondDerivative(t, h); }

 private:
  std::unique_ptr<PenaltyBase> inner_;
  std::shared_ptr<scalar_t> scale_;
};

// A penalty that holds only from time `from` on. It frees the first moment, which belongs to the given start state: the
// first change of the joint speeds (G1_DV_FREE_FIRST) and the motor rule there (G1_TORQUE_FREE_FIRST).
class FromTimePenalty final : public PenaltyBase {
 public:
  FromTimePenalty(std::unique_ptr<PenaltyBase> inner, scalar_t from) : inner_(std::move(inner)), from_(from) {}
  FromTimePenalty* clone() const override { return new FromTimePenalty(std::unique_ptr<PenaltyBase>(inner_->clone()), from_); }
  std::string name() const override { return "FromTimePenalty"; }
  scalar_t getValue(scalar_t t, scalar_t h) const override { return t < from_ ? 0.0 : inner_->getValue(t, h); }
  scalar_t getDerivative(scalar_t t, scalar_t h) const override { return t < from_ ? 0.0 : inner_->getDerivative(t, h); }
  scalar_t getSecondDerivative(scalar_t t, scalar_t h) const override { return t < from_ ? 0.0 : inner_->getSecondDerivative(t, h); }

 private:
  std::unique_ptr<PenaltyBase> inner_;
  scalar_t from_;
};
// The penalty of a rule: flat (default) or, with G1_FLAT=0, the relaxed log barrier.
std::unique_ptr<PenaltyBase> price(double flatMu, double flatDelta, double logMu, double logDelta) {
  return envOn("G1_FLAT", true) ? flat(flatMu, flatDelta) : relaxedBarrier(logMu, logDelta);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "usage: recovery_planner task.info robot.urdf reference.info starts.csv [iterations=50] [threads=1] [dump.csv]\n";
    return 1;
  }
  const std::string taskFile = argv[1];
  const std::string urdfFile = argv[2];
  const std::string referenceFile = argv[3];
  // The start states: one per row (the 35 numbers, or 58 with the joint speeds; an index column in front is allowed, a
  // header line is skipped). Only a .csv file is accepted, so the branch below for a plain list of numbers is not
  // reached.
  std::vector<std::string> pushText;
  std::vector<double> pushes;
  std::vector<std::vector<double>> startRows;
  const std::string arg4 = argv[4];
  const bool rayFile = arg4.size() > 4 && arg4.substr(arg4.size() - 4) == ".csv";
  if (!rayFile) { std::cerr << "recovery_planner takes a file of start states (.csv)\n"; return 1; }
  TILT = envOr("PLANNER_TILT", 0.0) * M_PI / 180.0;
  if (rayFile) {
    std::ifstream in(arg4);
    std::string line;
    while (std::getline(in, line)) {
      std::vector<double> row;
      for (std::stringstream ss(line); ss.good();) {
        std::string item;
        std::getline(ss, item, ',');
        try { row.push_back(std::stod(item)); } catch (...) { row.clear(); break; }  // a header line
      }
      if (!row.empty()) { startRows.push_back(row); pushText.push_back(std::to_string(startRows.size() - 1)); }
    }
    if (startRows.empty()) { std::cerr << "no states read from " << arg4 << "\n"; return 1; }
  } else {
    for (std::stringstream ss(arg4); ss.good();) {
      std::string item;
      std::getline(ss, item, ',');
      if (!item.empty()) { pushText.push_back(item); pushes.push_back(std::stod(item)); }
    }
  }
  const int iterations = argc > 5 ? std::stoi(argv[5]) : 50;
  const int threads = argc > 6 ? std::stoi(argv[6]) : 1;
  const std::string dumpFile = argc > 7 ? argv[7] : "";

  // wb_humanoid_mpc's interface builds the robot (locked wrists, contact frames from the task file), loads the settings
  // and the standing pose. Its own optimal control problem is not built; ours follows below.
  CentroidalMpcInterface interface(taskFile, urdfFile, referenceFile, false);
  // G1_HANDS=2 makes the left hand a fourth contact. The library is built with three contact frames, so the left hand's
  // frame is added here, to a copy of its robot: on the left elbow joint, at the mirror image of the right hand's place
  // (the task file's contact_frame_translation_2, y flipped). The shapes file names only the right hand as a contact,
  // so the option is refused below.
  const bool leftPalm = envOr("G1_HANDS", 1.0) >= 2.0;
  std::unique_ptr<PinocchioInterface> pinWithLeftPalm;
  if (leftPalm) {
    pinocchio::Model model = interface.getPinocchioInterface().getModel();
    vector3_t palm = vector3_t::Zero();
    loadData::loadCppDataType(taskFile, "contacts.contact_frame_translation_2.x", palm(0));
    loadData::loadCppDataType(taskFile, "contacts.contact_frame_translation_2.y", palm(1));
    loadData::loadCppDataType(taskFile, "contacts.contact_frame_translation_2.z", palm(2));
    palm(1) = -palm(1);
    model.addFrame(pinocchio::Frame("hand_l_contact", model.getJointId("left_elbow_joint"), model.getFrameId("left_elbow_joint"),
                                    pinocchio::SE3(Eigen::Matrix3d::Identity(), palm), pinocchio::FIXED_JOINT));
    pinWithLeftPalm.reset(new PinocchioInterface(model));
    std::cerr << "left palm: a fourth contact at (" << palm.transpose() << ") in the left elbow joint's frame\n";
  }
  PinocchioInterface& pin = leftPalm ? *pinWithLeftPalm : interface.getPinocchioInterface();
  const auto& pinModel = pin.getModel();
  const CentroidalModelInfo& infoFull = interface.getCentroidalModelInfo();
  // The same model with no contact wrenches in the input: the inputs are the 23 joint speeds, the state stays the 35
  // numbers.
  const CentroidalModelInfo info = centroidal_model::createCentroidalModelInfo(
      pin, infoFull.centroidalModelType, infoFull.qPinocchioNominal.tail(infoFull.actuatedDofNum), {}, {});
  if (info.inputDim != info.actuatedDofNum || info.stateDim != infoFull.stateDim) { std::cerr << "unexpected model sizes\n"; return 1; }
  const ModelSettings& modelSettings = interface.modelSettings();
  const size_t NJ = info.actuatedDofNum;       // 23 joints
  const size_t N35 = info.stateDim;            // the centroidal model's state
  N_TRAVEL = leftPalm ? 4 : 3;                       // one travel count per contact
  const size_t NX = N35 + NJ + N_TRAVEL, NU = NJ;  // the sizes of the planner's state and input
  // The chart: the robot file's root frame must be the pelvis frame turned by -TILT about y, as PLANNER_TILT says.
  {
    const Eigen::Matrix3d pelvisInRoot = pinModel.frames[pinModel.getFrameId("pelvis")].placement.rotation();
    const Eigen::Matrix3d expected = Eigen::AngleAxisd(TILT, Eigen::Vector3d::UnitY()).toRotationMatrix();
    if ((pelvisInRoot - expected).cwiseAbs().maxCoeff() > 1e-9) {
      std::cerr << "PLANNER_TILT is " << TILT * 180.0 / M_PI << " degrees but the robot file's root frame does not match it\n";
      return 1;
    }
    std::cerr << "chart: the root frame is the pelvis frame pitched back by " << TILT * 180.0 / M_PI << " degrees; robot mass " << info.robotMass << " kg\n";
  }
  // The rotor inertias seen at the joints, by joint name, from the motor table (PLANNER_MOTORS: joint, motor, peak
  // torque, top speed, rotor inertia). The table's torque and speed must be the robot file's.
  vector_t rotor = vector_t::Zero(NJ);
  if (const char* motorFile = std::getenv("PLANNER_MOTORS")) {
    std::ifstream in(motorFile);
    std::string line;
    size_t found = 0;
    while (std::getline(in, line)) {
      std::vector<std::string> cell;
      for (std::stringstream ss(line); ss.good();) { std::string item; std::getline(ss, item, ','); cell.push_back(item); }
      if (cell.size() < 5 || !pinModel.existJointName(cell[0])) continue;
      const size_t j = pinModel.getJointId(cell[0]) - (pinModel.njoints - NJ);
      if (j >= NJ) continue;
      rotor(j) = std::stod(cell[4]);
      const size_t iv = pinModel.nv - NJ + j;
      if (std::abs(std::stod(cell[2]) - pinModel.effortLimit(iv)) > 1e-9 || std::abs(std::stod(cell[3]) - pinModel.velocityLimit(iv)) > 1e-9) {
        std::cerr << "motor table and robot file disagree on " << cell[0] << "\n";
        return 1;
      }
      ++found;
    }
    if (found != NJ) { std::cerr << "motor table: " << found << " of " << NJ << " joints found in " << motorFile << "\n"; return 1; }
    std::cerr << "rotor inertias from " << motorFile << ": " << rotor.minCoeff() << " to " << rotor.maxCoeff() << " kg m^2\n";
  } else {
    std::cerr << "PLANNER_MOTORS is not set: the motor rule counts no rotor inertia\n";
  }
  // Optional: a cap on each joint's change of speed (rad/s^2), from a table by joint name (PLANNER_DV_CAPS), read from
  // the column G1_DV_COLUMN. Without the table, G1_AMAX gives one cap for every joint.
  vector_t dvCap = vector_t::Zero(NJ);
  if (const char* capFile = std::getenv("PLANNER_DV_CAPS")) {
    const std::string column = std::getenv("G1_DV_COLUMN") ? std::getenv("G1_DV_COLUMN") : "cap_rad_s2";
    std::ifstream in(capFile);
    std::string line;
    std::getline(in, line);
    std::vector<std::string> head;
    for (std::stringstream ss(line); ss.good();) { std::string item; std::getline(ss, item, ','); head.push_back(item); }
    const size_t col = std::find(head.begin(), head.end(), column) - head.begin();
    if (col >= head.size()) { std::cerr << "speed-change caps: no column " << column << " in " << capFile << "\n"; return 1; }
    size_t found = 0;
    while (std::getline(in, line)) {
      std::vector<std::string> cell;
      for (std::stringstream ss(line); ss.good();) { std::string item; std::getline(ss, item, ','); cell.push_back(item); }
      if (cell.size() <= col || !pinModel.existJointName(cell[0])) continue;
      const size_t j = pinModel.getJointId(cell[0]) - (pinModel.njoints - NJ);
      if (j >= NJ) continue;
      dvCap(j) = std::stod(cell[col]);
      ++found;
    }
    if (found != NJ) { std::cerr << "speed-change caps: " << found << " of " << NJ << " joints found in " << capFile << "\n"; return 1; }
    std::cerr << "speed-change caps per joint from " << capFile << " (" << column << "): " << dvCap.minCoeff() << " to " << dvCap.maxCoeff() << " rad/s^2\n";
  }

  // The contact points: four corners under each sole (the task file's contact rectangle) and the right hand's (below).
  const char* const HAND_FRAME = "hand_r_contact";
  if (!pinModel.existFrame(HAND_FRAME)) { std::cerr << "recovery_planner needs the three-contact task file (hand_r_contact)\n"; return 1; }
  double xMax = 0.0, yMax = 0.0;
  loadData::loadCppDataType(taskFile, "contacts.contact_rectangle.x_max", xMax);
  loadData::loadCppDataType(taskFile, "contacts.contact_rectangle.y_max", yMax);
  std::vector<ContactPoints> contacts;
  for (const char* foot : {"foot_l_contact", "foot_r_contact"}) {
    ContactPoints c{foot, pinModel.getFrameId(foot), {}};
    for (const double sx : {-1.0, 1.0}) for (const double sy : {-1.0, 1.0}) c.points.push_back(vector3_t(sx * xMax, sy * yMax, 0.0));
    contacts.push_back(c);
  }
  // The collision shapes (PLANNER_SHAPES). The shape marked as the palm gives the right hand's contact points: the
  // center of a ball hand, or the two end balls of a capsule. The contact frame (the task file's
  // contact_frame_translation_2) must sit at the center of the ball, or of the capsule's far end ball.
  const char* shapesFile = std::getenv("PLANNER_SHAPES");
  if (!shapesFile) { std::cerr << "PLANNER_SHAPES is not set (planner/model/shapes_ball.csv)\n"; return 1; }
  if (leftPalm) { std::cerr << "G1_HANDS=2 is not wired to the simulator's shapes\n"; return 1; }
  const std::vector<Shape> shapes = loadShapes(shapesFile, pinModel);
  {
    const Shape* hand = nullptr;
    for (const auto& s : shapes) if (s.palm) hand = &s;
    if (!hand || hand->ball()) { std::cerr << "shapes: no palm capsule in " << shapesFile << "\n"; return 1; }
    pinocchio::Data data(pinModel);
    const vector_t qAny = vector_t::LinSpaced(pinModel.nq, -0.3, 0.4);  // any pose: the hand shape and the contact frame move with the same joint
    pinocchio::forwardKinematics(pinModel, data, qAny);
    const auto link = pinocchio::updateFramePlacement(pinModel, data, hand->frameId);
    const auto frame = pinocchio::updateFramePlacement(pinModel, data, pinModel.getFrameId(HAND_FRAME));
    vector3_t farEnd = link.act(hand->a), nearEnd = link.act(hand->b);
    // The ball hand is written as a capsule 1 mm long. It has one spring, under its center.
    const bool ballHand = (farEnd - nearEnd).norm() < 2e-3;
    if (ballHand) farEnd = nearEnd = 0.5 * (farEnd + nearEnd);
    if ((farEnd - frame.translation()).norm() > 1e-6) {
      std::cerr << "the task file's palm frame is not at " << (ballHand ? "the centre of the hand's ball" : "the far end of the simulator's hand shape") << " (off by "
                << (farEnd - frame.translation()).norm() << " m)\n";
      return 1;
    }
    if (ballHand) {
      contacts.push_back(ContactPoints{HAND_FRAME, pinModel.getFrameId(HAND_FRAME), {vector3_t::Zero()}, hand->radius});
      std::cerr << "palm: one ball of radius " << hand->radius << " m on the forearm's end (the ball hand)\n";
    } else {
      contacts.push_back(ContactPoints{HAND_FRAME, pinModel.getFrameId(HAND_FRAME), {vector3_t::Zero(), vector3_t(frame.rotation().transpose() * (nearEnd - farEnd))}, hand->radius});
      std::cerr << "palm: the simulator's hand shape, two balls of radius " << hand->radius << " m, " << (nearEnd - farEnd).norm() << " m apart\n";
    }
  }
  const size_t HAND = 2, LEFT_HAND = 3;  // the contacts' indices; the left hand exists only with G1_HANDS=2
  // The optional table of locked wrist joints (PLANNER_WRISTS). With it the motor rule also holds them within their
  // motors' peak torque; without it the wrists are not checked. Its 29 columns: joint, parent joint, peak torque,
  // contact; the joint's place (3), rotation (9, row by row) and axis (3); and, for everything beyond the joint, the
  // mass, the center of mass (3) and the inertia (xx, xy, xz, yy, yz, zz).
  const bool speedLine = envOn("G1_TORQUE_SPEED", false);  // the motor rule holds the torque-speed line (see SpringTorque)
  std::vector<WristJoint> wrists;
  if (const char* wristFile = std::getenv("PLANNER_WRISTS")) {
    std::ifstream in(wristFile);
    std::string line;
    std::getline(in, line);  // the header
    while (std::getline(in, line)) {
      std::vector<std::string> cell;
      for (std::stringstream ss(line); ss.good();) { std::string item; std::getline(ss, item, ','); cell.push_back(item); }
      if (cell.size() != 29) continue;
      WristJoint w;
      w.name = cell[0];
      if (!pinModel.existJointName(cell[1])) { std::cerr << "wrists: the robot has no joint " << cell[1] << "\n"; return 1; }
      if (pinModel.existJointName(cell[0])) { std::cerr << "wrists: " << cell[0] << " is not locked in this robot\n"; return 1; }
      w.parent = pinModel.getJointId(cell[1]);
      w.limit = std::stod(cell[2]);
      for (size_t c = 0; c < contacts.size(); ++c) if (contacts[c].name == cell[3]) w.contact = static_cast<int>(c);
      if (!cell[3].empty() && w.contact < 0) { std::cerr << "wrists: no contact " << cell[3] << "\n"; return 1; }
      auto num = [&](size_t i) { return std::stod(cell[i]); };
      Eigen::Matrix3d R, I;
      R << num(7), num(8), num(9), num(10), num(11), num(12), num(13), num(14), num(15);
      w.placement = pinocchio::SE3(R, Eigen::Vector3d(num(4), num(5), num(6)));
      w.axis = Eigen::Vector3d(num(16), num(17), num(18));
      I << num(23), num(24), num(25), num(24), num(26), num(27), num(25), num(27), num(28);
      w.distal = pinocchio::Inertia(num(19), Eigen::Vector3d(num(20), num(21), num(22)), I);
      wrists.push_back(w);
    }
    if (wrists.empty()) { std::cerr << "wrists: nothing read from " << wristFile << "\n"; return 1; }
    std::cerr << "wrists: " << wrists.size() << " locked wrist joints in the motor rule (" << wristFile << ")\n";
  }
  if (leftPalm) contacts.push_back(ContactPoints{"hand_l_contact", pinModel.getFrameId("hand_l_contact"), {vector3_t::Zero()}});
  size_t nPoints = 0;
  for (const auto& c : contacts) nPoints += c.points.size();

  SpringLaw law;
  law.k = envOr("G1_K", law.k);
  law.dn = envOr("G1_DN", law.dn);
  law.mu = envOr("G1_MU", law.mu);
  law.ct = envOr("G1_CT", law.ct);
  law.w = envOr("G1_W", law.w);
  law.d0 = envOr("G1_D0", law.d0);
  law.dt = envOr("G1_DT", interface.sqpSettings().dt);  // the solver's step (the task file's unless G1_DT is set)
  // The floor's height. "auto" (default): where the standing pose rests on its springs, so that a start from standing
  // does not begin with a drop. A number sets it directly.
  {
    const char* f = std::getenv("G1_FLOOR");
    if (f && std::string(f) != "auto") {
      law.floor = std::stod(f);
    } else {
      pinocchio::Data data(pinModel);
      vector_t xStand = interface.getInitialState();
      toChart(xStand);  // the same standing pose, in this chart's angles
      const vector_t qStand = xStand.tail(info.generalizedCoordinatesNum);
      pinocchio::forwardKinematics(pinModel, data, qStand);
      std::vector<double> heights;
      for (const auto& c : contacts) {
        const auto& pose = pinocchio::updateFramePlacement(pinModel, data, c.frameId);
        for (const vector3_t& o : c.points) heights.push_back((pose.translation() + pose.rotation() * o)(2) - c.radius);
      }
      const double weight = info.robotMass * 9.81;
      auto carried = [&](double floor) {
        double sum = 0.0;
        for (double z : heights) sum += clipPositive(law.k * sinkDepth(z - floor, law.w), law.wf);  // at rest: the springs alone
        return sum;
      };
      double lo = -0.05, hi = 0.05;  // the carried weight grows with the floor's height
      for (int i = 0; i < 60; ++i) { const double mid = 0.5 * (lo + hi); (carried(mid) < weight ? lo : hi) = mid; }
      law.floor = 0.5 * (lo + hi);
    }
  }
  const double ruleK = envOr("G1_RULE_K", 1000.0);  // strength of the flat penalties, per unit of (excess / limit)^2
  const double minSupport = envOr("G1_MIN_SUPPORT", 0.0);  // the springs always carry this fraction of the weight; 0: no such rule
  const double slideMax = envOr("G1_SLIDE_MAX", 0.1);     // m/s: a loaded point creeps no faster than this; 0: no such rule
  const std::shared_ptr<scalar_t> slideLimit(new scalar_t(1e3));  // the limit the rule uses right now (out of reach: off)
  const double travelMax = envOr("G1_TRAVEL_MAX", 0.04);  // m: a loaded contact slides no farther than this over the plan; 0: no such rule
  const std::shared_ptr<scalar_t> travelBudget(new scalar_t(1e3));  // the budget the rule uses right now (out of reach: off)
  const double tiltMax = envOr("G1_TILT_MAX", 0.0);       // rad: the root frame stays within this of upright; 0: no such rule
  const double sinkMax = envOr("G1_SINK_MAX", 0.03);
  const bool endStance = envOn("G1_END_STANCE", true);
  const double horizon = envOr("G1_HORIZON", interface.mpcSettings().timeHorizon_);
  const double aMax = envOr("G1_AMAX", 0.0);      // rad/s^2: one cap on every joint's change of speed; 0: none
  const double rAcc = envOr("G1_R_ACC", 1e-5);    // cost weight on the speed changes
  std::cerr << "springs: k " << law.k << " N/m per point, damper " << law.dn << " N s/m fading in over " << law.d0 << " m, mu " << law.mu
            << ", sliding viscosity " << law.ct << " N s/m, w " << law.w << " m, floor at " << law.floor << " m, step " << law.dt << " s; "
            << nPoints << " points; sink limit " << sinkMax << " m; horizon " << horizon
            << " s; speed change " << (aMax > 0.0 ? "within " + std::to_string(aMax) + " rad/s^2" : std::string("not capped")) << "; rule prices " << (envOn("G1_FLAT", true) ? "flat, strength " : "log barriers, flat strength unused ")
            << ruleK << "; least support " << minSupport << "\n";

  // The task file's solver settings, except that the solver iterates until the plan converges.
  sqp::Settings settings = interface.sqpSettings();
  settings.dt = law.dt;
  // When the solver accepts a step. Its dynamics gap g is the root of the summed squared gaps. Above g_max a step must
  // shrink g; below g_min it must lower the cost (Armijo); in between it may do either. The plans here settle near g =
  // 1e-3, so g_min is set above that: a plan whose dynamics are nearly closed then only moves downhill. With a g_min
  // below it, any step that shrinks the gap a little is taken, whatever it does to the cost.
  settings.g_min = envOr("G1_G_MIN", 1e-2);
  settings.g_max = std::max(envOr("G1_G_MAX", 1e-1), settings.g_min);
  settings.sqpIteration = iterations;
  settings.nThreads = threads;
  settings.printSolverStatistics = false;
  settings.printSolverStatus = std::getenv("G1_STATUS") != nullptr;
  settings.printLinesearch = std::getenv("G1_LINESEARCH") != nullptr;
  settings.enableLogging = false;
  // The step is integrated with Euler unless G1_INTEGRATOR says RK2 or RK4. Runge-Kutta also evaluates the flow between
  // the nodes, where a foot can dip into the floor and get a push that no node, and so no rule, sees. With Euler the
  // force at the node is the force the step uses. The spring and friction settings keep Euler stable at the solver's
  // step.
  {
    const std::string name = std::getenv("G1_INTEGRATOR") ? std::getenv("G1_INTEGRATOR") : "EULER";
    settings.integratorType = name == "RK4" ? SensitivityIntegratorType::RK4 : name == "RK2" ? SensitivityIntegratorType::RK2 : SensitivityIntegratorType::EULER;
    std::cerr << "step integration: " << name << "\n";
  }

  // ---- the problem --------------------------------------------------------------------------------------------------
  OptimalControlProblem problem;
  problem.dynamicsPtr.reset(new SpringDynamics(pin, info, contacts, law, modelSettings));

  // Costs: the task file's Q on the 35 numbers, its R on the joint speeds (a state cost here, and at the end too),
  // Q_final scaled by terminalCostScaling, and a small weight on the speed changes.
  {
    matrix_t Q35(N35, N35), Rfull(infoFull.inputDim, infoFull.inputDim), Qf35(N35, N35);
    loadData::loadEigenMatrix(taskFile, "Q", Q35);
    loadData::loadEigenMatrix(taskFile, "R", Rfull);
    loadData::loadEigenMatrix(taskFile, "Q_final", Qf35);
    double terminalScaling = 1.0;
    loadData::loadCppDataType(taskFile, "terminalCostScaling", terminalScaling);
    const matrix_t Rspeed = Rfull.bottomRightCorner(NJ, NJ);
    matrix_t Q = matrix_t::Zero(NX, NX), Qf = matrix_t::Zero(NX, NX);
    Q.topLeftCorner(N35, N35) = Q35;
    Q.block(N35, N35, NJ, NJ) = Rspeed;
    Qf.topLeftCorner(N35, N35) = Qf35 * terminalScaling;
    // G1_END_POSE: a factor on the end cost's pull of the pose (base height, pitch, roll and the joints) toward the
    // stance seed. With the task file's weights alone that pull is faint: a joint one radian off at the end costs about
    // 0.04.
    const double endPose = envOr("G1_END_POSE", 1.0);
    for (size_t i = 8; i < N35; ++i) if (i != 9) Qf(i, i) *= endPose;
    // G1_RUN_POSE: a factor on the same pull along the plan (every moment before the end). The running pull pays the
    // solver for reaching the stance early, which favors fast drops. 0 leaves only the end's pull.
    const double runPose = envOr("G1_RUN_POSE", 1.0);
    for (size_t i = 8; i < N35; ++i) if (i != 9) Q(i, i) *= runPose;
    if (runPose != 1.0) std::cerr << "running cost: the pose's pull toward the stance times " << runPose << "\n";
    if (endPose != 1.0) std::cerr << "end cost: the pose's pull toward the stance times " << endPose << "\n";
    Qf.block(N35, N35, NJ, NJ) = Rspeed * terminalScaling;
    const matrix_t R = rAcc * matrix_t::Identity(NU, NU);
    problem.costPtr->add("tracking", std::unique_ptr<StateInputCost>(new QuadraticStateInputCost(Q, R)));
    problem.finalCostPtr->add("terminal", std::unique_ptr<StateCost>(new QuadraticStateCost(Qf)));
  }
  // G1_SHARE_HOLD=1: the holding torque is computed once per moment (HoldingTorque) and read by the motor rule and the
  // smooth-torque cost (SharedMotorRule, SharedTorqueRate). Only with G1_TORQUE_HOLD=1 and without wrist rows.
  const bool shareHold = envOn("G1_SHARE_HOLD", false) && envOn("G1_TORQUE_HOLD", false) && wrists.empty();
  if (shareHold) {
    problem.preComputationPtr.reset(new HoldingTorque(pin, info, contacts, law, modelSettings));
    std::cerr << "holding torque: computed once a moment, shared by the motor rule and the smooth-torque cost\n";
  }
  // Smooth torques: see TorqueRate. G1_R_TAU is its weight; 0 leaves it out.
  const double rTau = envOr("G1_R_TAU", 0.0);
  std::unique_ptr<StateInputCost> torqueRate;
  if (rTau > 0.0) {
    if (shareHold) torqueRate.reset(new SharedTorqueRate(pin, info, contacts, law, rTau, modelSettings));
    else torqueRate.reset(new TorqueRate(pin, info, contacts, law, rTau, modelSettings));
    problem.costPtr->add("torqueRate", std::unique_ptr<StateInputCost>(torqueRate->clone()));
    std::cerr << "smooth torques: a cost of " << rTau << " / 2 x (change of static torque per second / limit)^2, summed over the joints\n";
  }

  const double vScale = envOr("G1_VMAX_SCALE", 0.95);
  const double ruleMu = envOr("G1_RULE_MU", 1.0);
  const double ruleDelta = envOr("G1_RULE_DELTA", 0.25);
  const vector_t vMaxUrdf = pinModel.velocityLimit.tail(NJ);
  const vector_t qLo = pinModel.lowerPositionLimit.tail(NJ);
  const vector_t qHi = pinModel.upperPositionLimit.tail(NJ);
  std::unique_ptr<ShapeClear> bodyClear;
  const std::shared_ptr<scalar_t> clearScale(new scalar_t(1.0));  // the limb-against-limb rows' current price, as a fraction of the full price
  const std::shared_ptr<scalar_t> floorScale(new scalar_t(1.0));  // the same for the floor rows (1 except while tightening)
  std::unique_ptr<PointHeights> sinkRule;
  {
    // Joint limits: the task file's penalty settings (jointLimits.mu, .delta) on the joint angles, at every moment and,
    // with G1_FINAL_LIMITS, at the final one too. Rows >= 0 when satisfied: q - qLo and qHi - q for each joint.
    PieceWisePolynomialBarrierPenalty::Config jointCfg(1e5, 0.05);
    loadData::loadCppDataType(taskFile, "jointLimits.mu", jointCfg.mu);
    loadData::loadCppDataType(taskFile, "jointLimits.delta", jointCfg.delta);
    {
      matrix_t C = matrix_t::Zero(2 * NJ, NX);
      vector_t e(2 * NJ);
      for (size_t j = 0; j < NJ; ++j) {
        C(j, 12 + j) = 1.0;       e(j) = -qLo(j);
        C(NJ + j, 12 + j) = -1.0; e(NJ + j) = qHi(j);
      }
      const LinearStateConstraint limits(e, C);
      for (StateCostCollection* rules : {problem.stateSoftConstraintPtr.get(), envOn("G1_FINAL_LIMITS", false) ? problem.finalSoftConstraintPtr.get() : nullptr}) {
        if (rules == nullptr) continue;
        rules->add("jointLimits", std::unique_ptr<StateCost>(new StateSoftConstraint(
                                      std::unique_ptr<StateConstraint>(limits.clone()),
                                      std::unique_ptr<PenaltyBase>(new PieceWisePolynomialBarrierPenalty(jointCfg)))));
      }
    }
    // Joint speeds within vScale x the motors' top speeds (states) and their changes within a cap, if there is one
    // (inputs). Priced from 10% before the limit.
    {
      std::vector<StateInputSoftBoxConstraint::BoxConstraint> stateBoxes, inputBoxes;
      for (size_t j = 0; j < NJ; ++j) {
        if (vScale > 0.0) {
          StateInputSoftBoxConstraint::BoxConstraint box;
          box.index = N35 + j;
          box.lowerBound = -vScale * vMaxUrdf(j);
          box.upperBound = vScale * vMaxUrdf(j);
          box.penaltyPtr = price(ruleK / (box.upperBound * box.upperBound), 0.1 * box.upperBound, ruleMu, ruleDelta);
          stateBoxes.push_back(std::move(box));
        }
        // Each joint's own cap (PLANNER_DV_CAPS) times G1_DV_SCALE, else G1_AMAX. With the table, the first step's
        // change is free unless G1_DV_FREE_FIRST=0 (FromTimePenalty).
        const double capJ = dvCap(j) > 0.0 ? envOr("G1_DV_SCALE", 0.95) * dvCap(j) : aMax;
        if (capJ > 0.0) {
          StateInputSoftBoxConstraint::BoxConstraint box;
          box.index = j;
          box.lowerBound = -capJ;
          box.upperBound = capJ;
          box.penaltyPtr = price(ruleK / (capJ * capJ), 0.1 * capJ, ruleMu, 0.1 * capJ);
          if (dvCap(j) > 0.0 && envOn("G1_DV_FREE_FIRST", true)) box.penaltyPtr.reset(new FromTimePenalty(std::move(box.penaltyPtr), 0.5 * law.dt));
          inputBoxes.push_back(std::move(box));
        }
      }
      if (dvCap.maxCoeff() > 0.0)
        std::cerr << "speed change: each joint within " << envOr("G1_DV_SCALE", 0.95) << " x its own cap"
                  << (envOn("G1_DV_FREE_FIRST", true) ? ", free over the first step" : ", from the first step on") << "\n";
      problem.softConstraintPtr->add("jointSpeedLimits", std::unique_ptr<StateInputCost>(new StateInputSoftBoxConstraint(
                                                            std::move(stateBoxes), std::move(inputBoxes))));
    }
    // Motors: torque within torqueScale x the peak torque (G1_TORQUE_SCALE; 0 leaves the rule out; see SpringTorque).
    const double torqueScale = envOr("G1_TORQUE_SCALE", 1.0);
    if (torqueScale > 0.0) {
      if (speedLine) std::cerr << "motor rule: with the torque-speed line (torque / peak + driving speed / top speed within " << torqueScale << ")\n";
      // G1_TORQUE_FREE_FIRST=1: no motor rule at the first moment, which belongs to the given start state.
      std::unique_ptr<PenaltyBase> torquePrice = price(ruleK, 0.1, envOr("G1_TORQUE_MU", 1.0), 0.05);
      if (envOn("G1_TORQUE_FREE_FIRST", false)) {
        torquePrice.reset(new FromTimePenalty(std::move(torquePrice), 0.5 * law.dt));
        std::cerr << "motor rule: free at the first moment\n";
      }
      std::unique_ptr<StateInputConstraint> motorRule;
      if (shareHold) motorRule.reset(new SharedMotorRule(pin, info, torqueScale, speedLine));
      else motorRule.reset(new SpringTorque(pin, info, contacts, law, torqueScale, rotor, wrists, speedLine, modelSettings, envOn("G1_TORQUE_HOLD", false)));
      problem.softConstraintPtr->add("springTorque", std::unique_ptr<StateInputCost>(new StateInputSoftConstraint(std::move(motorRule), std::move(torquePrice))));
      if (envOn("G1_TORQUE_HOLD", false))
        std::cerr << "motor rule: holding torque only, against gravity and the floor, within " << torqueScale << " x peak torque\n";
      else
        std::cerr << "motor rule: holding torque + limb acceleration + rotor acceleration within " << torqueScale << " x peak torque"
                  << (wrists.empty() ? "" : "; the locked wrists' torque too") << "\n";
    }
    // Bodies stay clear of the floor and of each other (G1_CLEAR, on by default; see ShapeClear).
    if (envOn("G1_CLEAR", true)) {
      bodyClear.reset(new ShapeClear(pin, NX, info.generalizedCoordinatesNum, shapes, law.floor, modelSettings));
      // The floor rows are priced in full from the first round, from G1_CLEAR_MARGIN before touching. The limb rows are
      // priced from G1_PAIR_MARGIN before touching (default: the same margin), and in a cold solve their price climbs
      // in steps (clearScale, see the solve loop).
      const double clearMu = envOr("G1_CLEAR_MU", 1e5), floorMargin = envOr("G1_CLEAR_MARGIN", 0.02), pairMargin = envOr("G1_PAIR_MARGIN", floorMargin);
      const double pairMu = envOr("G1_PAIR_MU", clearMu);  // the limb rows' own price strength (default: the floor rows')
      for (StateCostCollection* rules : {problem.stateSoftConstraintPtr.get(), problem.finalSoftConstraintPtr.get()}) {
        std::vector<std::unique_ptr<PenaltyBase>> prices;
        for (size_t r = 0; r < bodyClear->floorRows(); ++r) prices.push_back(std::unique_ptr<PenaltyBase>(new ScaledPenalty(flat(clearMu, floorMargin), floorScale)));
        for (size_t r = 0; r < bodyClear->pairRows(); ++r) prices.push_back(std::unique_ptr<PenaltyBase>(new ScaledPenalty(flat(pairMu, pairMargin), clearScale)));
        rules->add("bodyClear", std::unique_ptr<StateCost>(new StateSoftConstraint(std::unique_ptr<StateConstraint>(bodyClear->clone()), std::move(prices))));
      }
      std::cerr << "bodies clear: " << bodyClear->floorRows() << " rows against the floor (priced from " << floorMargin << " m before touching, strength " << clearMu << "), "
                << bodyClear->pairRows() << " limb against limb (from " << pairMargin << " m, strength " << pairMu << "), on the simulator's shapes\n";
    }
    // No contact point sinks more than sinkMax into the floor, at every moment and at the end. Priced from 1 cm before
    // the limit.
    if (sinkMax > 0.0) {
      sinkRule.reset(new PointHeights(pin, info, contacts, 1.0, vector_t::Constant(nPoints, sinkMax), law.floor, "sink_limit", modelSettings));
      for (StateCostCollection* rules : {problem.stateSoftConstraintPtr.get(), problem.finalSoftConstraintPtr.get()}) {
        rules->add("sinkLimit", std::unique_ptr<StateCost>(new StateSoftConstraint(std::unique_ptr<StateConstraint>(sinkRule->clone()),
                                                                                   price(200.0 * ruleK, 0.01, 1.0, 0.005))));
      }
    }
    // A loaded point creeps no faster than slideMax (G1_SLIDE_MAX, m/s; see NoTravel). Priced from 70% of the limit.
    // The limit starts out of reach; the solve loop below brings it to slideMax for the second stage.
    if (slideMax > 0.0) {
      problem.softConstraintPtr->add("noTravel", std::unique_ptr<StateInputCost>(new StateInputSoftConstraint(
                                                    std::unique_ptr<StateInputConstraint>(new NoTravel(pin, info, contacts, law, slideLimit, 10.0, modelSettings)),
                                                    flat(ruleK / (slideMax * slideMax), 0.3 * slideMax))));
      std::cerr << "no travel: a point that carries weight slides no faster than " << slideMax << " m/s (second stage of a cold solve, and warm solves)\n";
    }
    // A loaded contact's travel stays within its budget (G1_TRAVEL_MAX, m; see TravelBudget). Priced from 75% of the
    // budget.
    if (travelMax > 0.0) {
      for (StateCostCollection* rules : {problem.stateSoftConstraintPtr.get(), problem.finalSoftConstraintPtr.get()}) {
        rules->add("travelBudget", std::unique_ptr<StateCost>(new StateSoftConstraint(std::unique_ptr<StateConstraint>(new TravelBudget(NX, travelBudget)),
                                                                                      flat(ruleK / (travelMax * travelMax), 0.25 * travelMax))));
      }
      std::cerr << "travel budget: a contact slides no farther than " << travelMax << " m while it carries weight (second stage of a cold solve, and warm solves)\n";
    }
    // The root frame stays within tiltMax of upright (G1_TILT_MAX, rad; see TiltLimit).
    if (tiltMax > 0.0) {
      for (StateCostCollection* rules : {problem.stateSoftConstraintPtr.get(), problem.finalSoftConstraintPtr.get()}) {
        rules->add("tiltLimit", std::unique_ptr<StateCost>(new StateSoftConstraint(std::unique_ptr<StateConstraint>(new TiltLimit(NX, tiltMax)),
                                                                                   price(ruleK, 0.05, 1.0, 0.05))));
      }
      std::cerr << "tilt limit: the pelvis stays within " << tiltMax << " rad of upright\n";
    }
    // Something always carries weight (G1_MIN_SUPPORT = fraction of the body's weight; see MinSupport).
    if (minSupport > 0.0) {
      problem.softConstraintPtr->add("minSupport", std::unique_ptr<StateInputCost>(new StateInputSoftConstraint(
                                                      std::unique_ptr<StateInputConstraint>(new MinSupport(pin, info, contacts, law, minSupport, modelSettings)),
                                                      price(ruleK, 0.05, 1.0, 0.05))));
      std::cerr << "least support: the springs carry at least " << minSupport << " of the weight at every moment\n";
    }
    // The plan ends in the three-point stance: each sole's center and the hand at or below a set height, over the last
    // G1_END_WINDOW seconds and at the final moment. Asked of the final moment alone, the rule would invite a slam in
    // the last step.
    const double endWindow = envOr("G1_END_WINDOW", 0.2);
    if (endStance) {
      // the centers of the soles and of the right hand; with G1_HANDS=2 the soles only, and LowestHand below asks for
      // at least one hand
      const size_t nCentres = leftPalm ? 2 : 3;
      std::vector<ContactPoints> centres;
      for (size_t c = 0; c < nCentres; ++c) centres.push_back(ContactPoints{contacts[c].name, contacts[c].frameId, {vector3_t::Zero()}, contacts[c].radius});
      // G1_END_SOLE, G1_END_PALM: these heights (m) above the floor's surface. The defaults, 0.002 and 0, mean
      // touching. Negative heights ask for weight on the springs: 2 mm under the surface is about 100 N on a flat sole,
      // 3 mm about 34 N on the ball hand.
      const double endSole = envOr("G1_END_SOLE", 0.002), endPalm = envOr("G1_END_PALM", 0.0);
      vector_t tol(nCentres);
      tol(0) = endSole + 0.003;  // the price starts 3 mm before the limit
      tol(1) = endSole + 0.003;
      if (nCentres == 3) tol(2) = endPalm + 0.003;
      PointHeights stance(pin, info, centres, -1.0, tol, law.floor, "end_stance", modelSettings);
      stance.activeFrom(horizon - endWindow - 1e-6);
      for (StateCostCollection* rules : {problem.stateSoftConstraintPtr.get(), problem.finalSoftConstraintPtr.get()}) {
        rules->add("endStance", std::unique_ptr<StateCost>(new StateSoftConstraint(std::unique_ptr<StateConstraint>(stance.clone()),
                                                                                   price(300.0 * ruleK, 0.003, 1.0, 0.01))));
      }
      if (leftPalm) {
        const double softness = envOr("G1_HAND_SOFTMIN", law.w);
        LowestHand hands(pin, info, contacts[HAND].frameId, contacts[LEFT_HAND].frameId, endPalm + 0.003, softness, law.floor, modelSettings);
        hands.activeFrom(horizon - endWindow - 1e-6);
        for (StateCostCollection* rules : {problem.stateSoftConstraintPtr.get(), problem.finalSoftConstraintPtr.get()}) {
          rules->add("endHand", std::unique_ptr<StateCost>(new StateSoftConstraint(std::unique_ptr<StateConstraint>(hands.clone()),
                                                                                   price(300.0 * ruleK, 0.003, 1.0, 0.01))));
        }
        std::cerr << "end stance: over the last " << endWindow << " s each sole's centre at or below " << endSole
                  << " m and the lower palm (soft minimum, smoothing " << softness << " m) at or below " << endPalm << " m from the floor's surface\n";
      } else {
        std::cerr << "end stance: over the last " << endWindow << " s each sole's centre at or below " << endSole << " m and the palm at or below " << endPalm << " m from the floor's surface\n";
      }
    }
    // The root frame's pitch stays within G1_PITCH_MAX (rad), which keeps the plan inside its chart; 0 or unset leaves
    // it out. No rule limits the landing itself: the motor rule and the sink limit price a hard one.
    const double pitchMax = envOr("G1_PITCH_MAX", 0.0);
    if (pitchMax > 0.0) {
      matrix_t C = matrix_t::Zero(2, NX);
      C(0, 10) = -1.0;
      C(1, 10) = 1.0;
      for (StateCostCollection* rules : {problem.stateSoftConstraintPtr.get(), problem.finalSoftConstraintPtr.get()}) {
        rules->add("pelvisPitch", std::unique_ptr<StateCost>(new StateSoftConstraint(
                                      std::unique_ptr<StateConstraint>(new LinearStateConstraint(vector_t::Constant(2, pitchMax), C)),
                                      price(ruleK, 0.1, 1.0, 0.05))));
      }
    }
    // The hold zone at the end: each momentum number within G1_HOLD_MOMENTUM. Two optional sets of rows, both off by
    // default, ask for a standing pose (G1_HOLD_POSE) and for the base over the feet (G1_HOLD_COM).
    const bool holdZone = envOn("G1_HOLD_ZONE", true);
    const double holdMom = envOr("G1_HOLD_MOMENTUM", 0.02);
    const bool holdCom = envOn("G1_HOLD_COM", false);
    const bool holdPose = envOn("G1_HOLD_POSE", false);
    if (holdZone) {
      const size_t poseRow = 12, comRow = 12 + (holdPose ? 6 : 0);
      const size_t rows = comRow + (holdCom ? 4 : 0);
      matrix_t C = matrix_t::Zero(rows, NX);
      vector_t e = vector_t::Zero(rows);
      if (holdCom) {
        const double comAhead = 0.023, margin = 0.03;
        const double xLo = -0.053 + margin - comAhead, xHi = 0.127 - margin - comAhead;
        const double yLo = -0.149 + margin, yHi = 0.149 - margin;
        C(comRow, 6) = 1.0;      e(comRow) = -xLo;
        C(comRow + 1, 6) = -1.0; e(comRow + 1) = xHi;
        C(comRow + 2, 7) = 1.0;  e(comRow + 2) = -yLo;
        C(comRow + 3, 7) = -1.0; e(comRow + 3) = yHi;
      }
      for (size_t i = 0; i < 6; ++i) {
        C(2 * i, i) = -1.0;     e(2 * i) = holdMom;
        C(2 * i + 1, i) = 1.0;  e(2 * i + 1) = holdMom;
      }
      if (holdPose) {
        C(poseRow, 8) = 1.0;       e(poseRow) = -0.70;
        C(poseRow + 1, 8) = -1.0;  e(poseRow + 1) = 0.85;
        C(poseRow + 2, 10) = -1.0; e(poseRow + 2) = 0.10;
        C(poseRow + 3, 10) = 1.0;  e(poseRow + 3) = 0.10;
        C(poseRow + 4, 11) = -1.0; e(poseRow + 4) = 0.10;
        C(poseRow + 5, 11) = 1.0;  e(poseRow + 5) = 0.10;
      }
      problem.finalSoftConstraintPtr->add("holdZone", std::unique_ptr<StateCost>(new StateSoftConstraint(
                                                         std::unique_ptr<StateConstraint>(new LinearStateConstraint(e, C)), price(50.0 * ruleK, 0.005, 1.0, 0.005))));
    }
    // Rest at the end (G1_HOLD_REST = tol > 0): each momentum number changes at a rate within tol, over the whole end
    // window, because a body on springs can have zero speed for a moment and still be bouncing.
    const double holdRest = envOr("G1_HOLD_REST", 0.1);
    if (holdRest > 0.0) {
      problem.softConstraintPtr->add("restAtEnd", std::unique_ptr<StateInputCost>(new StateInputSoftConstraint(
                                                     std::unique_ptr<StateInputConstraint>(new RestAtEnd(*problem.dynamicsPtr, horizon - endWindow - 1e-6, holdRest)),
                                                     price(3.0 * ruleK, 0.2 * holdRest, 1.0, 0.2 * holdRest))));
    }
    std::cerr << "rules: joint speeds within " << vScale << " x URDF, barrier mu " << ruleMu << " delta " << ruleDelta
              << "; pitch max " << pitchMax << "; hold momentum " << holdMom << "; rest tol " << holdRest << "\n";
  }

  // Target of the cost: the three-point stance the plan must end in (G1_SEED), at rest, held for the horizon; without a
  // seed file, the standing pose. The task file gives base x, y and yaw no weight. There is no contact schedule: one
  // mode for the whole plan.
  vector_t xTarget35 = interface.getInitialState();
  toChart(xTarget35);
  if (const char* seedFile = std::getenv("G1_SEED")) {
    std::ifstream in(seedFile);
    std::string line;
    while (std::getline(in, line)) {
      std::vector<double> row;
      for (std::stringstream ss(line); ss.good();) {
        std::string item;
        std::getline(ss, item, ',');
        try { row.push_back(std::stod(item)); } catch (...) { row.clear(); break; }
      }
      if (row.size() == N35) {
        xTarget35 = Eigen::Map<vector_t>(row.data(), row.size());
        toChart(xTarget35);
        xTarget35.head(6).setZero();  // at rest
        std::cerr << "the cost pulls toward the stance in " << seedFile << "\n";
        break;
      }
    }
  }
  vector_t xTarget = vector_t::Zero(NX);
  xTarget.head(N35) = xTarget35;
  const vector_t uZero = vector_t::Zero(NU);
  auto referenceManager = std::make_shared<ReferenceManager>(TargetTrajectories({0.0}, {xTarget}, {uZero}), ModeSchedule());
  // G1_SEED: a file with one 35-number state (a header line is skipped), the three-point stance the starting guess of a
  // cold solve leans toward. Without it the guess holds the start state still.
  std::unique_ptr<Initializer> initializer(new DefaultInitializer(NU));
  if (const char* seedFile = std::getenv("G1_SEED")) {
    std::ifstream in(seedFile);
    std::string line;
    vector_t seed;
    while (std::getline(in, line) && seed.size() == 0) {
      std::vector<double> row;
      for (std::stringstream ss(line); ss.good();) {
        std::string item;
        std::getline(ss, item, ',');
        try { row.push_back(std::stod(item)); } catch (...) { row.clear(); break; }
      }
      if (row.size() == N35) seed = Eigen::Map<vector_t>(row.data(), row.size());
    }
    if (seed.size() > 0) toChart(seed);
    if (seed.size() == 0) { std::cerr << "no 35-number state found in " << seedFile << "\n"; return 1; }
    // G1_INIT: "walk" (default) walks the pose straight toward the seed stance (StanceInitializer); "rollout" simulates
    // a crouch toward it (RolloutInitializer).
    const std::string how = std::getenv("G1_INIT") ? std::getenv("G1_INIT") : "walk";
    if (how == "walk") {
      // How far a pose must rise so that nothing is under the floor: every shape of the floor rule clear of it by the
      // rule's margin, every contact point no deeper than 3 mm.
      const double liftMargin = envOr("G1_CLEAR_MARGIN", 0.02), restDepth = 0.003, floorZ = law.floor;
      const size_t nq = info.generalizedCoordinatesNum;
      auto lift = [pinModel, shapes, contacts, liftMargin, restDepth, floorZ, nq](const vector_t& x35) {
        pinocchio::Data data(pinModel);
        const vector_t q = x35.tail(nq);
        pinocchio::forwardKinematics(pinModel, data, q);
        double need = 0.0;
        for (const auto& sh : shapes) {
          if (!sh.floor) continue;
          const auto& pose = pinocchio::updateFramePlacement(pinModel, data, sh.frameId);
          const double low = std::min(pose.act(sh.a)(2), pose.act(sh.b)(2)) - sh.radius;
          need = std::max(need, floorZ + liftMargin - low);
        }
        for (const auto& c : contacts) {
          const auto& pose = pinocchio::updateFramePlacement(pinModel, data, c.frameId);
          for (const vector3_t& o : c.points) need = std::max(need, floorZ - restDepth - (pose.act(o)(2) - c.radius));
        }
        return need;
      };
      // G1_VIA: a file with one 35-number pose the walk passes through first (for example a low squat), reached at
      // G1_VIA_T (0.9 s). G1_SEED_T: when the walk reaches the stance, which it then holds (default: the plan's end).
      // G1_INIT_ANCHOR: the walk keeps the feet where they are (default: on with a via pose). G1_INIT_MOMENTUM: the
      // walk carries its own motion's momentum (default: on with a via pose). See StanceInitializer.
      StanceInitializer::Options options;
      if (const char* viaFile = std::getenv("G1_VIA")) {
        std::ifstream viaIn(viaFile);
        while (std::getline(viaIn, line) && options.via.size() == 0) {
          std::vector<double> row;
          for (std::stringstream ss(line); ss.good();) {
            std::string item;
            std::getline(ss, item, ',');
            try { row.push_back(std::stod(item)); } catch (...) { row.clear(); break; }
          }
          if (row.size() == N35) options.via = Eigen::Map<vector_t>(row.data(), row.size());
        }
        if (options.via.size() == 0) { std::cerr << "no 35-number pose found in " << viaFile << "\n"; return 1; }
        toChart(options.via);
        options.viaTime = envOr("G1_VIA_T", 0.9);
      }
      options.seedTime = envOr("G1_SEED_T", -1.0);
      const bool haveVia = options.via.size() > 0;
      if (envOn("G1_INIT_ANCHOR", haveVia)) {
        options.feet = [pinModel, contacts, nq](const vector_t& x35) {
          pinocchio::Data data(pinModel);
          pinocchio::forwardKinematics(pinModel, data, vector_t(x35.tail(nq)));
          Eigen::Vector2d mid = Eigen::Vector2d::Zero();
          for (size_t c = 0; c < 2; ++c) mid += 0.5 * pinocchio::updateFramePlacement(pinModel, data, contacts[c].frameId).translation().head<2>();
          return mid;
        };
      }
      if (envOn("G1_INIT_MOMENTUM", haveVia)) {
        options.momentum = [pin, info, nq](const vector_t& x35, const vector_t& rate) {
          PinocchioInterface pinG = pin;
          updateCentroidalDynamics(pinG, info, vector_t(x35.tail(nq)));
          const matrix_t A = getCentroidalMomentumMatrix(pinG);
          return vector_t(A * rate / info.robotMass);
        };
      }
      initializer.reset(new StanceInitializer(seed, horizon, NJ, envOn("G1_INIT_LIFT", true) ? std::function<scalar_t(const vector_t&)>(lift) : nullptr, options));
      std::cerr << "cold starts walk the pose toward the stance in " << seedFile << (envOn("G1_INIT_LIFT", true) ? ", riding on the floor" : "")
                << (haveVia ? ", through the pose in " + std::string(std::getenv("G1_VIA")) + " at " + std::to_string(options.viaTime) + " s" : "")
                << (options.seedTime > 0.0 ? ", reaching the stance at " + std::to_string(options.seedTime) + " s" : "")
                << (options.feet ? ", feet kept in place" : "") << (options.momentum ? ", with its own motion's momentum" : "") << "\n";
    } else {
      const double kp = envOr("G1_INIT_KP", 30.0), kd = envOr("G1_INIT_KD", 11.0);
      initializer.reset(new RolloutInitializer(*problem.dynamicsPtr, seed, NJ, kp, kd, aMax > 0.0 ? aMax : 1e4));
      std::cerr << "cold starts simulate a crouch toward the stance in " << seedFile << " (joint spring " << kp << " /s^2, damper " << kd << " /s)\n";
    }
  }
  // Two stages. A cold solve first runs without the travel rules (stage A), because the starting guess slides its feet,
  // then again from that plan with them on (stage B). A warm solve, from a plan that already obeys them, is stage B
  // only. The round limit on the command line is stage A's; G1_ROUNDS_B is stage B's (default: the same).
  //
  // Each stage runs in chunks of G1_CHUNK rounds (25) and keeps the best plan seen at a chunk's end, because the
  // solver's cost is not monotone. "Best" is the lowest cost among plans whose dynamics close (gap within G1_DYN_TOL,
  // see below); if none closes, the smallest gap. A stage stops early after G1_PATIENCE chunks (6) without a better
  // plan. A plan is priced by a second solver that linearizes it once and takes no step (see the pricer below).
  //
  // G1_CLEAR_RAMP: the steps in which the price of the limb-against-limb rows climbs in a cold solve, as fractions of
  // the full price, each for G1_RAMP_ROUNDS rounds; then the full price. "0" or "none": no ramp.
  std::vector<double> clearRamp;
  {
    const std::string text = std::getenv("G1_CLEAR_RAMP") ? std::getenv("G1_CLEAR_RAMP") : "0.0001,0.001,0.01,0.1";
    if (text != "0" && text != "none") {
      for (std::stringstream ss(text); ss.good();) { std::string item; std::getline(ss, item, ','); if (!item.empty()) clearRamp.push_back(std::stod(item)); }
    }
  }
  const int rampRounds = static_cast<int>(envOr("G1_RAMP_ROUNDS", 50));
  // Tightening. With soft penalties a finished plan can still have shapes slightly inside each other, because that
  // costs it little. When a finished plan breaks a row of ShapeClear, the solve goes on from that plan with the rule's
  // price times G1_TIGHTEN_FACTOR (10) for G1_TIGHTEN_ROUNDS rounds, up to G1_TIGHTEN times (2), until no row is
  // broken.
  const int tightenMax = static_cast<int>(envOr("G1_TIGHTEN", 2));
  const int tightenRounds = static_cast<int>(envOr("G1_TIGHTEN_ROUNDS", 100));
  const double tightenFactor = envOr("G1_TIGHTEN_FACTOR", 10.0);
  const int chunk = std::max(1, static_cast<int>(envOr("G1_CHUNK", 25)));
  const int roundsB = static_cast<int>(envOr("G1_ROUNDS_B", iterations));
  const int patience = static_cast<int>(envOr("G1_PATIENCE", 6));
  const double dynTol = envOr("G1_DYN_TOL", 2e-5);
  sqp::Settings chunkSettings = settings;
  chunkSettings.sqpIteration = chunk;
  SqpSolver solver(chunkSettings, problem, *initializer);
  solver.setReferenceManager(referenceManager);
  // The pricer: a solver that evaluates a plan and does not move it. The solver's log holds the performance after each
  // step, so a one-round solver with the normal step test would report the plan one step later. With a step test that
  // rejects every step, and a line search that tries only the full step, the round ends with "no step" and the log
  // holds the plan's own numbers.
  sqp::Settings pricingSettings = settings;
  pricingSettings.sqpIteration = 1;
  pricingSettings.alpha_min = 0.9;       // only the full step is tried
  pricingSettings.alpha_decay = 0.5;
  pricingSettings.g_min = 1e30;          // every step is judged by the Armijo test ...
  pricingSettings.g_max = 1e30;
  pricingSettings.armijoFactor = 1e30;   // ... which nothing passes
  pricingSettings.gamma_c = 1e30;
  SqpSolver pricer(pricingSettings, problem, *initializer);
  pricer.setReferenceManager(referenceManager);
  // Dynamics gaps. A plan is a chain of moments; the gap of a step is the difference between where the dynamics take
  // one moment and where the plan's next moment is. The solver's measure of it (dynamicsViolationSSE) is the step
  // length times the sum of squared gaps, and its step test stops looking at the gaps once that measure's root is under
  // G1_G_MIN. With 1e-2 a finished plan can keep gaps of 1 to 3 cm/s in the momentum, which act as small free pushes.
  // So every kept plan is checked by a replay, and two options try to close the gaps during the solve:
  //   replay            From the start state, step by step, with the plan's own speed changes. A replay has no gaps. If
  //                     the body ends where the plan has it, the gaps were harmless; if it drifts or falls, the plan
  //                     relied on them. The RESULT line carries the best replay's numbers (bestReplay below):
  //                     replay_far and replay_end (m), replay_fix (rad/s^2), replay_strength.
  //   G1_CLOSE_ROUNDS   (0: off) After each chunk, once the measure is under G1_CLOSE_FROM, this many rounds of a third
  //                     solver whose step test accepts a step only when the gap shrinks. The next chunk continues from
  //                     the closed plan.
  //   G1_REPLAY_LOOP    (0: off) Replays each chunk's plan open loop and continues from the replay.
  // "Closes" for picking a chunk's plan (G1_DYN_TOL, 2e-5 in the solver's measure) only weeds out unfinished plans.
  const bool replayLoop = envOn("G1_REPLAY_LOOP", false);
  const double replayCap = aMax > 0.0 ? 1.1 * aMax : 1e4;  // a tracked replay's speed changes: within the cap if there is one
  auto openReplay = [&](const vector_t& x0, const PrimalSolution& plan, PrimalSolution& out, double& movedMax, double& movedEnd) {
    const size_t N = plan.timeTrajectory_.size();
    movedMax = movedEnd = std::nan("");
    if (N < 2 || plan.inputTrajectory_.size() + 1 < N) return false;
    out = plan;
    out.controllerPtr_.reset();
    vector_t x = x0;
    double far = 0.0;  // the pelvis's distance from where the plan has it (m)
    for (size_t k = 0; k + 1 < N; ++k) {
      far = std::max(far, (x - plan.stateTrajectory_[k]).segment(6, 3).norm());
      out.stateTrajectory_[k] = x;
      const scalar_t t = plan.timeTrajectory_[k];
      x += (plan.timeTrajectory_[k + 1] - t) * problem.dynamicsPtr->computeFlowMap(t, x, plan.inputTrajectory_[k], *problem.preComputationPtr);
      if (!x.allFinite() || x.cwiseAbs().maxCoeff() > 1e3) return false;  // it flew apart
    }
    movedEnd = (x - plan.stateTrajectory_[N - 1]).segment(6, 3).norm();
    movedMax = std::max(far, movedEnd);
    out.stateTrajectory_[N - 1] = x;
    return true;
  };
  // The tracked replay: the same replay with a tracking controller, u = u_plan - K (x - x_plan), where K is the gain of
  // the time-varying linear-quadratic regulator along the plan (dynamics linearized at each moment, weights below).
  // Open loop, a small gap early in a plan that balances on one foot can grow into a fall, which would judge the plan
  // too harshly. The corrected speed changes stay within replayCap. The tracked replay obeys the dynamics exactly, so
  // it is a plan in its own right.
  // Weights: G1_TRACK_Q_POSE (per m^2 and rad^2), G1_TRACK_Q_MOMENTUM, G1_TRACK_Q_SPEED, G1_TRACK_R.
  const double trackQPose = envOr("G1_TRACK_Q_POSE", 100.0), trackQMomentum = envOr("G1_TRACK_Q_MOMENTUM", 10.0);
  const double trackQSpeed = envOr("G1_TRACK_Q_SPEED", 1.0), trackR = envOr("G1_TRACK_R", 1e-4);
  struct ReplayNote {
    bool ok = false;            // a replay stayed finite
    double far = std::nan("");  // the pelvis's largest distance from the plan (m)
    double end = std::nan("");  // and its distance at the end
    double fix = std::nan("");  // the largest correction of a speed change (rad/s^2)
    double strength = std::nan("");  // the share of the regulator's gains used (0: open loop)
  };
  auto trackingGains = [&](const PrimalSolution& plan, std::vector<matrix_t>& gains) {
    const size_t N = plan.timeTrajectory_.size();
    vector_t qDiag = vector_t::Zero(NX);
    qDiag.head(6).setConstant(trackQMomentum);
    qDiag.segment(6, N35 - 6).setConstant(trackQPose);
    qDiag.segment(N35, NJ).setConstant(trackQSpeed);
    const matrix_t Q = qDiag.asDiagonal();
    const matrix_t R = matrix_t::Identity(NU, NU) * trackR;
    gains.assign(N - 1, matrix_t());
    matrix_t P = Q;
    for (size_t k = N - 1; k-- > 0;) {  // backward: the regulator's gains along the plan
      const scalar_t t = plan.timeTrajectory_[k], step = plan.timeTrajectory_[k + 1] - t;
      const auto lin = problem.dynamicsPtr->linearApproximation(t, plan.stateTrajectory_[k], plan.inputTrajectory_[k], *problem.preComputationPtr);
      const matrix_t A = matrix_t::Identity(NX, NX) + step * lin.dfdx;
      const matrix_t B = step * lin.dfdu;
      const matrix_t PB = P * B;
      const matrix_t H = R + B.transpose() * PB;
      gains[k] = H.ldlt().solve(PB.transpose() * A);
      P = Q + A.transpose() * P * (A - B * gains[k]);
      P = 0.5 * (P + P.transpose()).eval();
      if (!P.allFinite()) return false;
    }
    return true;
  };
  auto rollout = [&](const vector_t& x0, const PrimalSolution& plan, const std::vector<matrix_t>& gains, double strength, PrimalSolution& out) {
    ReplayNote note;
    note.strength = strength;
    const size_t N = plan.timeTrajectory_.size();
    out = plan;
    out.controllerPtr_.reset();
    vector_t x = x0;
    double far = 0.0, most = 0.0;
    for (size_t k = 0; k + 1 < N; ++k) {
      far = std::max(far, (x - plan.stateTrajectory_[k]).segment(6, 3).norm());
      out.stateTrajectory_[k] = x;
      const scalar_t t = plan.timeTrajectory_[k];
      vector_t u = plan.inputTrajectory_[k];
      if (strength > 0.0) u = (u - strength * (gains[k] * (x - plan.stateTrajectory_[k]))).cwiseMax(-replayCap).cwiseMin(replayCap);
      most = std::max(most, (u - plan.inputTrajectory_[k]).cwiseAbs().maxCoeff());
      out.inputTrajectory_[k] = u;
      x += (plan.timeTrajectory_[k + 1] - t) * problem.dynamicsPtr->computeFlowMap(t, x, u, *problem.preComputationPtr);
      if (!x.allFinite() || x.cwiseAbs().maxCoeff() > 1e3) return note;  // it flew apart
    }
    note.end = (x - plan.stateTrajectory_[N - 1]).segment(6, 3).norm();
    note.far = std::max(far, note.end);
    note.fix = most;
    out.stateTrajectory_[N - 1] = x;
    if (out.inputTrajectory_.size() == N) out.inputTrajectory_[N - 1] = out.inputTrajectory_[N - 2];
    note.ok = true;
    return note;
  };
  // The best replay of a plan: the regulator at full strength, at 0.3, at 0.1, and none (open loop); the one whose
  // pelvis stays nearest the plan over the whole motion. The weaker tries matter when full strength runs into
  // replayCap.
  auto bestReplay = [&](const vector_t& x0, const PrimalSolution& plan, PrimalSolution& out) {
    ReplayNote best;
    const size_t N = plan.timeTrajectory_.size();
    if (N < 2 || plan.inputTrajectory_.size() + 1 < N) return best;
    std::vector<matrix_t> gains;
    const bool haveGains = trackingGains(plan, gains);
    for (const double strength : {1.0, 0.3, 0.1, 0.0}) {
      if (strength > 0.0 && !haveGains) continue;
      PrimalSolution tried;
      const ReplayNote note = rollout(x0, plan, gains, strength, tried);
      if (note.ok && (!best.ok || note.far < best.far)) {
        best = note;
        out = tried;
      }
    }
    return best;
  };
  const int closeRounds = static_cast<int>(envOr("G1_CLOSE_ROUNDS", 0));
  const double closeFrom = envOr("G1_CLOSE_FROM", 1e-4);
  const bool closeTalk = std::getenv("G1_CLOSE_TALK") != nullptr;
  sqp::Settings closingSettings = settings;
  closingSettings.sqpIteration = std::max(1, closeRounds);
  closingSettings.g_min = 0.0;  // every step is judged by the gap alone
  closingSettings.g_max = 0.0;
  SqpSolver closer(closingSettings, problem, *initializer);
  closer.setReferenceManager(referenceManager);
  const bool twoStages = slideMax > 0.0 || travelMax > 0.0;
  PrimalSolution previousPlan;
  // G1_GUESS: a plan dumped by this program (for example planner/seeds/stand.csv, the standing robot's descent into the
  // stance), used as the first start state's starting plan instead of a cold start. The stored plan already obeys the
  // travel rules, so the first state is solved in one stage like every later one.
  bool haveGuess = false;
  if (const char* guessFile = std::getenv("G1_GUESS")) {
    std::ifstream in(guessFile);
    std::string line;
    std::vector<std::string> names;
    if (std::getline(in, line)) {
      for (std::stringstream ss(line); ss.good();) { std::string item; std::getline(ss, item, ','); names.push_back(item); }
    }
    auto column = [&](const std::string& name) {
      const auto it = std::find(names.begin(), names.end(), name);
      if (it == names.end()) throw std::runtime_error("G1_GUESS: no column " + name);
      return static_cast<size_t>(it - names.begin());
    };
    const size_t cT = column("t"), cX = column("x0"), cV = column("u" + std::to_string(infoFull.inputDim - NJ)), cA = column("a0");
    std::vector<int> cTravel;  // each contact's travel column; -1 when the file has none, which reads as zero
    for (size_t i = 0; i < N_TRAVEL; ++i) {
      const auto it = std::find(names.begin(), names.end(), "travel" + std::to_string(i));
      cTravel.push_back(it == names.end() ? -1 : static_cast<int>(it - names.begin()));
    }
    if (cTravel[0] < 0) throw std::runtime_error("G1_GUESS: no column travel0");
    vector_t endSpeeds = vector_t::Zero(NJ);  // the joint speeds the row before ended with
    while (std::getline(in, line)) {
      std::vector<double> row;
      for (std::stringstream ss(line); ss.good();) { std::string item; std::getline(ss, item, ','); row.push_back(std::stod(item)); }
      if (row.size() != names.size()) continue;
      vector_t x(NX), u(NU);
      for (size_t i = 0; i < N35; ++i) x(i) = row[cX + i];
      toChart(x);  // files hold the pelvis's angles
      for (size_t i = 0; i < NU; ++i) u(i) = row[cA + i];
      // The dump holds the speeds each step ends with, so a row's own speeds are those of the row before.
      const bool first = previousPlan.timeTrajectory_.empty();
      for (size_t i = 0; i < NJ; ++i) x(N35 + i) = first ? row[cV + i] - law.dt * u(i) : endSpeeds(i);
      for (size_t i = 0; i < NJ; ++i) endSpeeds(i) = row[cV + i];
      for (size_t i = 0; i < N_TRAVEL; ++i) x(N35 + NJ + i) = cTravel[i] < 0 ? 0.0 : row[cTravel[i]];
      previousPlan.timeTrajectory_.push_back(row[cT]);
      previousPlan.stateTrajectory_.push_back(x);
      previousPlan.inputTrajectory_.push_back(u);
    }
    if (previousPlan.timeTrajectory_.size() < 2) { std::cerr << "G1_GUESS: no plan read from " << guessFile << "\n"; return 1; }
    haveGuess = true;
    std::cerr << "the first state starts from the plan in " << guessFile << " (" << previousPlan.timeTrajectory_.size() << " moments)\n";
  }

  // Fitting a plan to another start state (G1_HANDOVER: the blend time in seconds, default 0.4; 0: the plan as it is).
  // A warm start uses the plan of another state as the first guess. When the new start is far from the plan's first
  // moment, the guess would begin with a jump from one pose to another in one step, and the solve can diverge. So the
  // plan is first fitted to the new start:
  //   1. moved over the floor as one piece: turned about the vertical by the difference in yaw and shifted, so that it
  //      starts where the new state is (the floor is flat: a plan moved like this is the same plan);
  //   2. the rest of the difference (height, pitch, roll, joint angles, momentum) is added at the start and faded out
  //      over the blend time (a smooth step), and the joint angles leave the start with the start's own speeds;
  //   3. joint speeds and their changes are recomputed from the blended joint angles, so the joint rows have no gap.
  // The first guess then starts exactly at the new state and joins the old plan after the blend time.
  const double handOver = envOr("G1_HANDOVER", 0.4);
  auto handed = [&](const PrimalSolution& plan, const vector_t& x0) {
    PrimalSolution out = plan;
    out.controllerPtr_.reset();
    const size_t N = out.timeTrajectory_.size();
    if (handOver <= 0.0 || N < 3 || out.inputTrajectory_.size() + 1 < N) return out;
    const vector_t first = plan.stateTrajectory_[0];
    const double turn = x0(9) - first(9), c = std::cos(turn), sn = std::sin(turn);
    auto spin = [&](double& a, double& b) { const double u = c * a - sn * b, v = sn * a + c * b; a = u; b = v; };
    for (size_t k = 0; k < N; ++k) {
      vector_t& x = out.stateTrajectory_[k];
      double px = x(6) - first(6), py = x(7) - first(7);
      spin(px, py);
      x(6) = x0(6) + px;
      x(7) = x0(7) + py;
      spin(x(0), x(1));  // the linear momentum
      spin(x(3), x(4));  // the angular momentum
      x(9) += turn;
    }
    const vector_t start = out.stateTrajectory_[0];
    vector_t dPose = (x0 - start).head(N35);
    dPose(6) = dPose(7) = dPose(9) = 0.0;  // already there
    const vector_t dSpeed = (x0 - start).segment(N35, NJ);
    const double t0 = out.timeTrajectory_[0];
    size_t last = 0;  // the last moment the blend touched
    for (size_t k = 0; k < N; ++k) {
      const double t = out.timeTrajectory_[k] - t0;
      if (t >= handOver) break;
      const double tau = t / handOver, w = 1.0 - 3.0 * tau * tau + 2.0 * tau * tau * tau;
      out.stateTrajectory_[k].head(N35) += w * dPose;
      out.stateTrajectory_[k].segment(N35 - NJ, NJ) += w * t * dSpeed;
      last = k;
    }
    out.stateTrajectory_[0].segment(N35, NJ) = x0.segment(N35, NJ);
    for (size_t k = 0; k <= last && k + 1 < N; ++k) {  // the joints are integrators: angle(k+1) = angle(k) + dt x speed(k+1)
      const double dt = out.timeTrajectory_[k + 1] - out.timeTrajectory_[k];
      if (dt <= 0.0) continue;
      const vector_t speedNext = (out.stateTrajectory_[k + 1].segment(N35 - NJ, NJ) - out.stateTrajectory_[k].segment(N35 - NJ, NJ)) / dt;
      out.inputTrajectory_[k] = (speedNext - out.stateTrajectory_[k].segment(N35, NJ)) / dt;
      out.stateTrajectory_[k + 1].segment(N35, NJ) = speedNext;
    }
    if (last + 2 < N) {  // and one more change of speed, to rejoin the plan's own speeds
      const double dt = out.timeTrajectory_[last + 2] - out.timeTrajectory_[last + 1];
      if (dt > 0.0) out.inputTrajectory_[last + 1] = (out.stateTrajectory_[last + 2].segment(N35, NJ) - out.stateTrajectory_[last + 1].segment(N35, NJ)) / dt;
    }
    return out;
  };

  // A chain hands on good plans only (G1_CHAIN_GOOD, on by default), so that one failed state does not spoil the states
  // after it. A plan is good by the planner's own numbers: the exact replay within 2 cm, joints inside their ranges,
  // speeds, motors, wrists and speed changes within their limits, nothing more than 3 mm inside anything, no point
  // deeper than 3.5 cm. Otherwise the next state starts from the last good plan of the chain (at first: the plan given
  // with G1_GUESS).
  const bool chainGood = envOn("G1_CHAIN_GOOD", true);
  PrimalSolution lastGood;
  bool haveGood = haveGuess;
  if (haveGuess) lastGood = previousPlan;
  // Two tries (G1_TWO_TRIES=1, needs G1_GUESS). Every state's first try starts from the plan given with G1_GUESS,
  // fitted to the state. Only if that try is not good, and an earlier state of this file has a good plan, a second try
  // starts from the last such plan. Each try prints its own RESULT line (try=1, try=2) and dumps its own plan (the
  // second with _t2 in its name). Without the setting the states form a chain.
  const bool twoTries = envOn("G1_TWO_TRIES", false) && haveGuess;
  const PrimalSolution guessPlan = haveGuess ? previousPlan : PrimalSolution();
  bool haveNeighbour = false, lastTryGood = false;

  struct StageResult {
    PrimalSolution plan;      // the best plan
    PerformanceIndex perf;    // its performance
    size_t rounds = 0;        // rounds used
    int bestChunk = -1;       // the chunk it came from
    std::string trace;        // the cost at each chunk's end
  };
  // One stage from x0: from a given plan, or cold (the solver's own starting guess) when from is null.
  auto runStage = [&](const vector_t& x0, const PrimalSolution* from, int rounds) {
    StageResult out;
    if (rounds <= 0 && from != nullptr) {  // no solve: the given plan as it is, priced (to check a stored plan)
      pricer.run(0.0, x0, 0, horizon, *from);
      out.plan = *from;
      out.plan.controllerPtr_.reset();
      out.perf = pricer.getIterationsLog().front();
      out.bestChunk = 0;
      return out;
    }
    PrimalSolution current;
    bool have = from != nullptr, bestCloses = false;
    if (have) current = *from;
    int sinceBest = 0;
    for (int done = 0, c = 0; done < rounds; done += chunk, ++c) {
      if (have) solver.run(0.0, x0, 0, horizon, current); else solver.run(0.0, x0, 0, horizon);
      solver.getPrimalSolution(horizon, &current);
      have = true;
      out.rounds += solver.getIterationsLog().size();
      pricer.run(0.0, x0, 0, horizon, current);
      PerformanceIndex perf = pricer.getIterationsLog().front();
      std::ostringstream item;
      if (replayLoop && perf.dynamicsViolationSSE > 1e-12 && perf.dynamicsViolationSSE <= closeFrom) {
        PrimalSolution replayed;
        double moved = 0.0, movedEnd = 0.0;
        const bool ok = openReplay(x0, current, replayed, moved, movedEnd);
        if (ok) {
          pricer.run(0.0, x0, 0, horizon, replayed);
          const PerformanceIndex after = pricer.getIterationsLog().front();
          if (closeTalk) {
            std::cerr << "REPLAY chunk " << c << ": cost " << perf.cost << " -> " << after.cost << ", gap measure " << perf.dynamicsViolationSSE << " -> "
                      << after.dynamicsViolationSSE << ", moved " << moved << "\n";
          }
          if (std::isfinite(after.cost) && after.dynamicsViolationSSE <= 1e-12) {
            item << perf.cost << ">";  // the trace shows the cost before and after the replay
            current = replayed;
            perf = after;
          }
        } else if (closeTalk) {
          std::cerr << "REPLAY chunk " << c << ": flew apart\n";
        }
      }
      if (closeRounds > 0 && perf.dynamicsViolationSSE > dynTol && perf.dynamicsViolationSSE <= closeFrom) {
        closer.run(0.0, x0, 0, horizon, current);
        PrimalSolution closed;
        closer.getPrimalSolution(horizon, &closed);
        out.rounds += closer.getIterationsLog().size();
        pricer.run(0.0, x0, 0, horizon, closed);
        const PerformanceIndex after = pricer.getIterationsLog().front();
        if (closeTalk) {
          std::cerr << "CLOSE chunk " << c << ": cost " << perf.cost << " -> " << after.cost << ", gap measure " << perf.dynamicsViolationSSE << " -> "
                    << after.dynamicsViolationSSE << "; by round (cost, gap measure):";
          for (const auto& round : closer.getIterationsLog()) std::cerr << " " << round.cost << "," << round.dynamicsViolationSSE;
          std::cerr << "\n";
        }
        if (std::isfinite(after.cost) && after.dynamicsViolationSSE < perf.dynamicsViolationSSE) {
          item << perf.cost << ">";  // the trace shows the cost before and after the closing
          current = closed;
          perf = after;
        }
      }
      const bool closes = perf.dynamicsViolationSSE <= dynTol;
      const bool better = out.bestChunk < 0 || (closes && (!bestCloses || perf.cost < out.perf.cost * (1.0 - 1e-3) - 1e-6)) ||
                          (!closes && !bestCloses && perf.dynamicsViolationSSE < out.perf.dynamicsViolationSSE);
      item << perf.cost << (closes ? "" : "!");
      out.trace += (out.trace.empty() ? "" : "/") + item.str();
      if (better) {
        out.plan = current;
        out.perf = perf;
        out.bestChunk = c;
        bestCloses = closes;
        sinceBest = 0;
      } else if (++sinceBest >= patience) {
        break;
      }
    }
    return out;
  };

  // For the numbers reported about each plan: a double-precision copy of the robot.
  PinocchioInterface pinD = pin;
  const vector_t effortMax = pinModel.effortLimit.tail(NJ);
  const vector_t lawVec = law.vec();
  const double weight = info.robotMass * 9.81;
  const double loadedForce = 5.0;  // N: a contact counts as loaded above this normal force

  // The joint speeds of a start state whose row gives only the 35 numbers (G1_PLANTED_START): the smallest ones that
  // keep every loaded contact at rest while the body moves with the given momentum. With zero joint speeds the loaded
  // feet would start out sliding at the body's speed.
  auto plantedSpeeds = [&](const vector_t& x35) {
    PinocchioInterface pinS = pin;
    const auto& model = pinS.getModel();
    auto& data = pinS.getData();
    const vector_t q = x35.tail(info.generalizedCoordinatesNum);
    updateCentroidalDynamics(pinS, info, q);  // the momentum matrix
    const matrix_t A = getCentroidalMomentumMatrix(pinS);
    const Eigen::Matrix<scalar_t, 6, 6> Ab = A.leftCols<6>();
    const Eigen::Matrix<scalar_t, 6, 6> AbInv = computeFloatingBaseCentroidalMomentumMatrixInverse(Ab);
    const vector_t baseAlone = AbInv * (info.robotMass * x35.head(6));  // the base's velocity with the joints still
    const matrix_t basePerJoint = -AbInv * A.rightCols(NJ);            // its change per unit of joint speed
    std::vector<matrix_t> blocks;
    std::vector<vector_t> offsets;
    size_t rows = 0;
    pinocchio::Data::Matrix6x J(6, model.nv);
    for (size_t c = 0; c < contacts.size(); ++c) {
      const auto& pose = pinocchio::updateFramePlacement(model, data, contacts[c].frameId);
      double load = 0.0;  // what its springs carry at rest in this pose
      for (const vector3_t& o : contacts[c].points) load += clipPositive(law.k * sinkDepth((pose.translation() + pose.rotation() * o)(2) - contacts[c].radius - law.floor, law.w), law.wf);
      if (load <= 5.0) continue;
      J.setZero();
      pinocchio::computeFrameJacobian(model, data, q, contacts[c].frameId, pinocchio::LOCAL_WORLD_ALIGNED, J);
      const size_t n = contacts[c].points.size() > 2 ? 6 : 3;  // a sole stays put and level; the hand only stays put
      const matrix_t perJoint = J.leftCols(6) * basePerJoint + J.rightCols(NJ);  // the frame's velocity per unit of joint speed
      const vector_t alone = J.leftCols(6) * baseAlone;                          // and with the joints still
      blocks.push_back(perJoint.topRows(n));
      offsets.push_back(alone.head(n));
      rows += n;
    }
    if (rows == 0) return vector_t(vector_t::Zero(NJ));
    matrix_t M(rows, NJ);
    vector_t b(rows);
    for (size_t i = 0, r = 0; i < blocks.size(); r += blocks[i].rows(), ++i) {
      M.middleRows(r, blocks[i].rows()) = blocks[i];
      b.segment(r, blocks[i].rows()) = offsets[i];
    }
    return vector_t(M.completeOrthogonalDecomposition().solve(-b));  // the least-norm solution of M qd = -b
  };

  // Start states: rows of 35 numbers (the joint speeds are then filled in, see above) or of 58 (with the speeds); an
  // index column in front is allowed.
  std::vector<vector_t> starts;
  if (rayFile) {
    for (const auto& row : startRows) {
      const size_t n58 = N35 + NJ;
      const size_t n = row.size() == N35 || row.size() == N35 + 1 ? N35 : row.size() == n58 || row.size() == n58 + 1 ? n58 : 0;
      if (n == 0) { std::cerr << "a row has " << row.size() << " numbers, expected " << N35 << " or " << n58 << "\n"; return 1; }
      vector_t x0 = vector_t::Zero(NX);
      for (size_t i = 0; i < n; ++i) x0(i) = row[row.size() - n + i];
      toChart(x0);  // files hold the pelvis's angles
      if (n == N35 && envOn("G1_PLANTED_START", true)) x0.segment(N35, NJ) = plantedSpeeds(x0.head(N35));
      // G1_ZERO_START_SPEEDS=1: every state starts from zero joint speeds, whatever the file says, so that the result
      // depends on the 35 numbers alone.
      if (envOn("G1_ZERO_START_SPEEDS", false)) x0.segment(N35, NJ).setZero();
      starts.push_back(x0);
    }
  }
  if (!starts.empty()) {
    std::cerr << "first start state: largest joint speed " << starts[0].segment(N35, NJ).cwiseAbs().maxCoeff() << " rad/s"
              << (envOn("G1_PLANTED_START", true) ? " (filled in so that the loaded contacts start at rest)" : "") << "\n";
  }

  // G1_CHECK_CLEAR=1: check ShapeClear's derivatives against finite differences, at the first start state and at nine
  // poses near it (joints and pelvis angles moved by up to 0.4 rad), then stop. Prints the largest derivative and the
  // largest disagreement, with the row it is in.
  if (envOn("G1_CHECK_CLEAR", false) && bodyClear && !starts.empty()) {
    std::srand(1);
    for (int trial = 0; trial < 10; ++trial) {
      vector_t x = starts[0];
      if (trial > 0) for (size_t i = 9; i < N35; ++i) x(i) += 0.4 * (2.0 * std::rand() / RAND_MAX - 1.0);
      const auto lin = bodyClear->getLinearApproximation(0.0, x, *problem.preComputationPtr);
      const double eps = 1e-6;
      double worst = 0.0, big = 0.0;
      Eigen::Index worstRow = 0, worstCol = 0, bigRow = 0, bigCol = 0;
      double worstFd = 0.0, worstAd = 0.0;
      for (Eigen::Index i = 0; i < x.size(); ++i) {
        vector_t xp = x, xm = x;
        xp(i) += eps;
        xm(i) -= eps;
        const vector_t fd = (bodyClear->getValue(0.0, xp, *problem.preComputationPtr) - bodyClear->getValue(0.0, xm, *problem.preComputationPtr)) / (2.0 * eps);
        for (Eigen::Index r = 0; r < fd.size(); ++r) {
          const double err = std::abs(fd(r) - lin.dfdx(r, i));
          if (err > worst) { worst = err; worstRow = r; worstCol = i; worstFd = fd(r); worstAd = lin.dfdx(r, i); }
          if (std::abs(lin.dfdx(r, i)) > big) { big = std::abs(lin.dfdx(r, i)); bigRow = r; bigCol = i; }
        }
      }
      std::cout << "CHECK_CLEAR pose " << trial << ": rows " << lin.dfdx.rows() << ", least clearance " << lin.f.minCoeff() << " m, largest derivative " << big << " (" << bodyClear->rowName(bigRow)
                << ", state " << bigCol << "), largest disagreement with finite differences " << worst << " (" << bodyClear->rowName(worstRow) << ", state " << worstCol
                << ": derivative " << worstAd << ", finite difference " << worstFd << "), finite " << (lin.dfdx.allFinite() ? "yes" : "NO") << "\n";
    }
    return 0;
  }

  // G1_CHECK_SHARE=1: compare the shared holding torque (HoldingTorque, SharedMotorRule, SharedTorqueRate) with the
  // terms it stands in for (SpringTorque with hold, TorqueRate), values and derivatives, then stop. Uses the first
  // start state and nine states near it (pelvis angles and joints moved up to 0.3 rad, joint speeds up to 3 rad/s,
  // speed changes up to 100 rad/s^2).
  if (envOn("G1_CHECK_SHARE", false) && !starts.empty()) {
    const double scale = envOr("G1_TORQUE_SCALE", 1.0), weight = envOr("G1_R_TAU", 0.01);
    SpringTorque oldRule(pin, info, contacts, law, scale, rotor, wrists, speedLine, modelSettings, true);
    SharedMotorRule newRule(pin, info, scale, speedLine);
    TorqueRate oldRate(pin, info, contacts, law, weight, modelSettings);
    SharedTorqueRate newRate(pin, info, contacts, law, weight, modelSettings);
    HoldingTorque hold(pin, info, contacts, law, modelSettings);
    PreComputation none;
    auto worst = [](const matrix_t& a, const matrix_t& b) { return (a - b).cwiseAbs().maxCoeff(); };
    double rule[3] = {0, 0, 0}, ruleBig[2] = {0, 0}, rate[5] = {0, 0, 0, 0, 0}, rateBig[3] = {0, 0, 0};
    std::srand(2);
    auto r = []() { return 2.0 * std::rand() / RAND_MAX - 1.0; };
    for (int trial = 0; trial < 10; ++trial) {
      vector_t x = starts[0], u = vector_t::Zero(NU);
      if (trial > 0) {
        for (size_t i = 9; i < N35; ++i) x(i) += 0.3 * r();
        for (size_t i = N35; i < N35 + NJ; ++i) x(i) = 3.0 * r();
        for (size_t i = 0; i < NU; ++i) u(i) = 100.0 * r();
      }
      hold.request(Request::Cost + Request::SoftConstraint + Request::Approximation, 0.0, x, u);
      const auto a = oldRule.getLinearApproximation(0.0, x, u, none), b = newRule.getLinearApproximation(0.0, x, u, hold);
      rule[0] = std::max(rule[0], worst(a.f, b.f));
      rule[1] = std::max(rule[1], worst(a.dfdx, b.dfdx));
      rule[2] = std::max(rule[2], worst(a.dfdu, b.dfdu));
      ruleBig[0] = std::max(ruleBig[0], a.f.cwiseAbs().maxCoeff());
      ruleBig[1] = std::max(ruleBig[1], a.dfdx.cwiseAbs().maxCoeff());
      const auto qa = oldRate.getQuadraticApproximation(0.0, x, u, TargetTrajectories(), none);
      const auto qb = newRate.getQuadraticApproximation(0.0, x, u, TargetTrajectories(), hold);
      rate[0] = std::max(rate[0], std::abs(qa.f - qb.f));
      rate[1] = std::max(rate[1], std::max(worst(qa.dfdx, qb.dfdx), worst(qa.dfdu, qb.dfdu)));
      rate[2] = std::max(rate[2], worst(qa.dfdxx, qb.dfdxx));
      rate[3] = std::max(rate[3], worst(qa.dfdux, qb.dfdux));
      rate[4] = std::max(rate[4], worst(qa.dfduu, qb.dfduu));
      rateBig[0] = std::max(rateBig[0], std::abs(qa.f));
      rateBig[1] = std::max(rateBig[1], std::max(qa.dfdx.cwiseAbs().maxCoeff(), qa.dfdu.cwiseAbs().maxCoeff()));
      rateBig[2] = std::max(rateBig[2], std::max(qa.dfdxx.cwiseAbs().maxCoeff(), qa.dfduu.cwiseAbs().maxCoeff()));
    }
    std::cout << "CHECK_SHARE motor rule, largest difference (largest value): rows " << rule[0] << " (" << ruleBig[0] << "), along the state " << rule[1] << " ("
              << ruleBig[1] << "), along the input " << rule[2] << "\n";
    std::cout << "CHECK_SHARE smooth torques, largest difference (largest value): cost " << rate[0] << " (" << rateBig[0] << "), gradient " << rate[1] << " ("
              << rateBig[1] << "), curvature xx " << rate[2] << ", ux " << rate[3] << ", uu " << rate[4] << " (" << rateBig[2] << ")\n";
    return 0;
  }

  for (size_t n = 0; n < starts.size(); ++n) {
    const vector_t& x0 = starts[n];
   for (int attempt = 0; attempt < (twoTries ? 2 : 1); ++attempt) {
    if (twoTries) {
      if (attempt == 1 && (lastTryGood || !haveNeighbour)) break;  // the first try was good, or there is no neighbor to start from
      previousPlan = attempt == 0 ? guessPlan : lastGood;
    }
    const std::string push = pushText[n];
    const std::string fileTag = pushText[n] + (attempt == 1 ? "_t2" : "");

    const auto tic = std::chrono::steady_clock::now();
    size_t roundsA = 0;
    double costA = std::nan("");
    std::string rampTrace;  // each ramp step's price fraction and the cost it ended with
    StageResult result;
    if (!twoStages) {
      const PrimalSolution from = n == 0 && !haveGuess ? PrimalSolution() : handed(previousPlan, x0);
      result = runStage(x0, n == 0 && !haveGuess ? nullptr : &from, iterations);
    } else {
      if (n == 0 && !haveGuess) {  // cold: stage A without the travel rules
        *slideLimit = 1e3;
        *travelBudget = 1e3;
        // The limb-against-limb rows' price climbs to its full value over the ramp's steps (G1_CLEAR_RAMP,
        // G1_RAMP_ROUNDS). Each step starts from the plan of the one before.
        const PrimalSolution* from = nullptr;
        PrimalSolution ramped;
        for (const double fraction : clearRamp) {
          *clearScale = fraction;
          StageResult r = runStage(x0, from, rampRounds);
          ramped = r.plan;
          from = &ramped;
          roundsA += r.rounds;
          rampTrace += (rampTrace.empty() ? "" : "/") + std::to_string(fraction) + ":" + std::to_string(r.perf.cost);
        }
        *clearScale = 1.0;
        StageResult a = runStage(x0, from, iterations);
        previousPlan = a.plan;
        roundsA += a.rounds;
        costA = a.perf.cost;
      }
      *clearScale = 1.0;
      *slideLimit = slideMax > 0.0 ? slideMax : 1e3;  // stage B: the rules on, from stage A's plan or from the previous state's plan
      *travelBudget = travelMax > 0.0 ? travelMax : 1e3;
      const PrimalSolution from = handed(previousPlan, x0);  // fitted to this start (a no-op when the plan already starts here)
      result = runStage(x0, &from, roundsB);
    }
    // Tightening (see the settings above): while the plan breaks a row of ShapeClear, go on at a higher price.
    int tightened = 0;
    std::string tightenTrace;
    if (bodyClear) {
      auto leastClear = [&](const PrimalSolution& plan) {
        double least = 1e9;
        for (size_t k = 0; k < plan.timeTrajectory_.size(); ++k) {
          least = std::min(least, bodyClear->getValue(plan.timeTrajectory_[k], plan.stateTrajectory_[k], *problem.preComputationPtr).minCoeff());
        }
        return least;
      };
      double least = leastClear(result.plan), price = 1.0;
      while (tightened < tightenMax && least < 0.0) {
        price *= tightenFactor;
        *clearScale = price;
        *floorScale = price;
        StageResult t = runStage(x0, &result.plan, tightenRounds);
        const double leastT = leastClear(t.plan);
        ++tightened;
        tightenTrace += (tightenTrace.empty() ? "" : "/") + std::to_string(least) + ">" + std::to_string(leastT);
        t.rounds += result.rounds;
        result = t;
        least = leastT;
      }
      *clearScale = 1.0;
      *floorScale = 1.0;
    }
    // Every kept plan is checked against the dynamics by its best replay (see bestReplay), a motion without gaps made
    // from the plan's own speed changes with at most a tracking correction. replay_far on the RESULT line is the
    // pelvis's largest distance between that replay and the plan (m). A plan whose replay stays within a centimeter or
    // two is a physical motion to that accuracy; one whose replay drifts or falls relied on its gaps. The plan itself
    // is kept, because the rules were priced on it.
    // G1_KEEP_EXACT=1 keeps the replay instead (exact=1 on the RESULT line) and, with G1_POLISH cycles, solves again
    // from the replay for G1_POLISH_ROUNDS rounds and replays again, keeping the replay with the lowest cost.
    const bool keepExact = envOn("G1_KEEP_EXACT", false);
    const int polishCycles = keepExact ? static_cast<int>(envOr("G1_POLISH", 0)) : 0;
    const int polishRounds = static_cast<int>(envOr("G1_POLISH_ROUNDS", 50));
    const double polishNear = envOr("G1_POLISH_NEAR", 0.05);
    bool exact = false;
    ReplayNote replayNote;      // of the stage's own plan (the first replay)
    int polishDone = 0;
    {
      PrimalSolution seed = result.plan, exactPlan;
      PerformanceIndex exactPerf;
      for (int cycle = 0; cycle <= polishCycles; ++cycle) {
        PrimalSolution replayedPlan;
        const ReplayNote note = bestReplay(x0, seed, replayedPlan);
        if (cycle == 0) replayNote = note;
        if (!note.ok || note.far > polishNear) break;
        pricer.run(0.0, x0, 0, horizon, replayedPlan);
        const PerformanceIndex perf = pricer.getIterationsLog().front();
        if (std::isfinite(perf.cost) && (!exact || perf.cost < exactPerf.cost)) {
          exactPlan = replayedPlan;
          exactPerf = perf;
          exact = true;
        }
        if (keepExact) {
          std::ostringstream item;
          item << "|replay:" << perf.cost;
          result.trace += item.str();
        }
        if (cycle == polishCycles || polishRounds <= 0) break;
        const StageResult more = runStage(x0, &replayedPlan, polishRounds);
        result.rounds += more.rounds;
        result.trace += "|polish:" + more.trace;
        seed = more.plan;
        ++polishDone;
      }
      if (exact && keepExact) {
        result.plan = exactPlan;
        result.perf = exactPerf;
      } else {
        exact = false;
      }
    }
    // (which plan the next state starts from is decided below, once this plan's numbers are known)
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - tic).count();
    const bool showReplay = false;
    PrimalSolution replayed;
    PerformanceIndex replayPerf;
    for (int pass = 0; pass < (showReplay ? 2 : 1); ++pass) {
    const PrimalSolution& plan = pass == 0 ? result.plan : replayed;
    const PerformanceIndex& last = pass == 0 ? result.perf : replayPerf;
    const auto bench = solver.getBenchmarks();
    const size_t rowsN = plan.timeTrajectory_.size();
    const size_t inputsN = plan.inputTrajectory_.size();

    // The plan's own gaps, step by step: the largest one among the 35 numbers, and the velocity the plan gained for
    // free (the sum of the linear-momentum gaps, m/s). A plan that obeys the dynamics has neither.
    double gapMax = 0.0;
    vector3_t freeVelocity = vector3_t::Zero();
    for (size_t k = 0; k + 1 < rowsN && k < inputsN; ++k) {
      const double step = plan.timeTrajectory_[k + 1] - plan.timeTrajectory_[k];
      if (step <= 0.0) continue;
      const vector_t gap = plan.stateTrajectory_[k] +
                           step * problem.dynamicsPtr->computeFlowMap(plan.timeTrajectory_[k], plan.stateTrajectory_[k], plan.inputTrajectory_[k], *problem.preComputationPtr) -
                           plan.stateTrajectory_[k + 1];
      gapMax = std::max(gapMax, gap.head(N35).cwiseAbs().maxCoeff());
      freeVelocity += gap.head<3>();
    }

    // The springs' wrenches and depths along the plan, and the numbers about it.
    std::vector<std::vector<vector6_t>> wrenchRows(rowsN, std::vector<vector6_t>(contacts.size(), vector6_t::Zero()));
    std::vector<std::array<bool, 4>> loaded(rowsN, {false, false, false, false});  // the fourth: the left hand (G1_HANDS=2)
    double sink = 0.0, torque = 0.0, joint = -1e9, speed = 0.0, accel = 0.0, clearMin = std::nan("");
    std::string clearRow = "none";  // the tightest row of the bodies-clear rule over the plan, and when
    double clearT = std::nan("");
    double motor = 0.0, baseRes = 0.0, tiltPeak = 0.0;  // the motor rule's torque / peak; its base rows (N, N m); the pelvis's largest tilt from upright (rad)
    double wristPeak = wrists.empty() ? std::nan("") : 0.0;  // the locked wrists' torque / their motors' peak
    std::string wristJoint = "none";
    double linePeak = 0.0;  // the largest torque / peak + driving speed / top speed (the torque-speed line: at most 1)
    double liftL = 0.0, liftR = 0.0, handLow = 1e9, handForce = 0.0, feetForceEnd = 0.0, handForceEnd = 0.0;
    double handDownT = std::nan(""), landSpeed = std::nan(""), handSpeedBefore = std::nan("");
    double handLowL = 1e9, handForceL = 0.0, handForceEndL = 0.0, handDownTL = std::nan("");  // the left hand (G1_HANDS=2)
    double flight = 0.0, peakForce = 0.0;  // seconds with no loaded contact; the largest total vertical force, in body weights
    double slide = 0.0;                    // the fastest sliding of a point that carries more than the loaded mark (m/s)
    // smooth torques: the fastest change of a joint's static torque from one moment to the next (fraction of its peak
    // per second), the steps where some joint changes faster than 20/s, and the smooth-torque cost's total along the
    // plan with the largest relative difference between its generated code and the same number in double precision
    double tauRate = 0.0, tauCost = 0.0, tauCheck = 0.0, tauBeforeT = 0.0;
    int tauJumps = 0;
    // with G1_TORQUE_HOLD=1 the motor rule's torque is the holding torque; with G1_DV_FREE_FIRST the first step's
    // change of speed has no cap
    const bool holdRule = envOn("G1_TORQUE_HOLD", false), dvFreeFirst = envOn("G1_DV_FREE_FIRST", true);
    // The motor rule is free at the first moment under G1_TORQUE_FREE_FIRST, so its peaks (motor=, line=, and the good
    // check that hands plans on) skip that moment too, as planner/python/score.py does.
    const bool torqueFreeFirst = envOn("G1_TORQUE_FREE_FIRST", false);
    double dvPeak = 0.0;  // the largest change of a joint's speed over its cap (at most 1)
    vector_t tauBefore;
    std::vector<double> centreZ(contacts.size(), 0.0), centreZEnd(contacts.size(), 0.0);
    pinocchio::Data::Matrix6x J(6, pinModel.nv);
    for (size_t k = 0; k < rowsN; ++k) {
      const vector_t& x = plan.stateTrajectory_[k];
      const vector_t x35 = x.head(N35), vj = x.segment(N35, NJ);
      const vector_t u = k < inputsN ? plan.inputTrajectory_[k] : uZero;  // the speed changes
      vector_t q, v;
      vector3_t com;
      updateKinematics(pinD, info, x35, vj, q, v, com);
      auto& data = pinD.getData();
      std::vector<double> depths, normals, slides2;
      vector3_t forceSum, momentSum;
      springForces(pinModel, data, com, contacts, lawVec, wrenchRows[k], forceSum, momentSum, &depths, &normals, &slides2);
      for (double d : depths) sink = std::max(sink, d);
      for (size_t i = 0; i < normals.size(); ++i) if (normals[i] > loadedForce) slide = std::max(slide, std::sqrt(slides2[i]));
      for (size_t c = 0; c < contacts.size(); ++c) {
        loaded[k][c] = wrenchRows[k][c](2) > loadedForce;
        centreZ[c] = pinocchio::updateFramePlacement(pinModel, data, contacts[c].frameId).translation()(2) - contacts[c].radius - law.floor;  // above the floor's surface
      }
      const double handSpeed = pinocchio::getFrameVelocity(pinModel, data, contacts[HAND].frameId, pinocchio::LOCAL_WORLD_ALIGNED).linear().norm();
      liftL = std::max(liftL, centreZ[0]);
      liftR = std::max(liftR, centreZ[1]);
      handLow = std::min(handLow, centreZ[2]);
      if (leftPalm) {
        handLowL = std::min(handLowL, centreZ[LEFT_HAND]);
        if (k < inputsN) {
          handForceL = std::max(handForceL, wrenchRows[k][LEFT_HAND](2));
          if (std::isnan(handDownTL) && loaded[k][LEFT_HAND]) handDownTL = plan.timeTrajectory_[k];
        }
      }
      if (k < inputsN) {
        handForce = std::max(handForce, wrenchRows[k][HAND](2));
        if (std::isnan(handDownT) && loaded[k][HAND]) {
          handDownT = plan.timeTrajectory_[k];
          landSpeed = handSpeedBefore;  // the hand's speed at the moment before its spring took load
        }
        const double step = k + 1 < rowsN ? plan.timeTrajectory_[k + 1] - plan.timeTrajectory_[k] : 0.0;
        if (!loaded[k][0] && !loaded[k][1] && !loaded[k][2] && !loaded[k][3]) flight += step;
        peakForce = std::max(peakForce, forceSum(2) / weight);
        // static torque with the spring wrenches, as the motor rule sees it
        vector_t tau = pinocchio::computeGeneralizedGravity(pinModel, data, q);
        for (size_t c = 0; c < contacts.size(); ++c) {
          J.setZero();
          pinocchio::computeFrameJacobian(pinModel, data, q, contacts[c].frameId, pinocchio::LOCAL_WORLD_ALIGNED, J);
          tau -= J.transpose() * wrenchRows[k][c];
        }
        torque = std::max(torque, tau.tail(NJ).cwiseAbs().cwiseQuotient(effortMax).maxCoeff());
        if (tauBefore.size() > 0 && plan.timeTrajectory_[k] > tauBeforeT) {
          const double r = (tau.tail(NJ) - tauBefore).cwiseAbs().cwiseQuotient(effortMax).maxCoeff() / (plan.timeTrajectory_[k] - tauBeforeT);
          tauRate = std::max(tauRate, r);
          if (r > 20.0) ++tauJumps;
        }
        tauBefore = tau.tail(NJ);
        tauBeforeT = plan.timeTrajectory_[k];
        if (torqueRate) {
          problem.preComputationPtr->request(Request::Cost, plan.timeTrajectory_[k], x, u);   // the shared holding torque, at this moment
          const double c = torqueRate->getValue(plan.timeTrajectory_[k], x, u, TargetTrajectories(), *problem.preComputationPtr);
          const vector_t xNext = x + law.dt * problem.dynamicsPtr->computeFlowMap(plan.timeTrajectory_[k], x, u, *problem.preComputationPtr);
          PinocchioInterface pinNow = pinD, pinNext = pinD;
          const vector_t r = (staticTorque(pinNext, info, contacts, lawVec, xNext) - staticTorque(pinNow, info, contacts, lawVec, x)).tail(NJ).cwiseQuotient(effortMax) / law.dt;
          const double cd = 0.5 * rTau * r.squaredNorm();
          tauCost += step * c;
          tauCheck = std::max(tauCheck, std::abs(c - cd) / std::max(cd, 1e-9));
        }
        accel = std::max(accel, u.cwiseAbs().maxCoeff());  // the largest change of a joint speed, rad/s^2
        if (dvCap.maxCoeff() > 0.0 && (k > 0 || !dvFreeFirst)) dvPeak = std::max(dvPeak, u.cwiseAbs().cwiseQuotient(dvCap).maxCoeff());
        {  // the motor rule's own torque, as a fraction of each motor's peak; and the base rows, which must vanish
          PinocchioInterface pinM = pinD;
          vector_t tauW;
          const vector_t tauM = holdRule ? staticTorque(pinM, info, contacts, lawVec, x)
                                         : motorTorque(pinM, info, contacts, lawVec, x, u, rotor, wrists.empty() ? nullptr : &wrists, &tauW);
          if (k > 0 || !torqueFreeFirst) {
            motor = std::max(motor, tauM.tail(NJ).cwiseAbs().cwiseQuotient(effortMax).maxCoeff());
            for (size_t j = 0; j < NJ; ++j) {
              const double t = tauM(6 + j), pace = vj(j) / vMaxUrdf(j);
              linePeak = std::max(linePeak, std::abs(t) / effortMax(j) + std::max(0.0, (t > 0.0 ? 1.0 : -1.0) * pace));
            }
          }
          if (!holdRule) baseRes = std::max(baseRes, tauM.head(6).cwiseAbs().maxCoeff());  // the holding torque's base rows are not the momentum equation
          for (size_t i = 0; i < wrists.size() && !holdRule; ++i) {
            if (std::abs(tauW(i)) / wrists[i].limit > wristPeak) { wristPeak = std::abs(tauW(i)) / wrists[i].limit; wristJoint = wrists[i].name; }
          }
        }
      }
      handSpeedBefore = handSpeed;
      if (k + 1 == rowsN) {
        centreZEnd = centreZ;
        const size_t kk = std::min(k, inputsN - 1);
        feetForceEnd = wrenchRows[kk][0](2) + wrenchRows[kk][1](2);
        handForceEnd = wrenchRows[kk][HAND](2);
        if (leftPalm) handForceEndL = wrenchRows[kk][LEFT_HAND](2);
      }
      const vector_t qj = centroidal_model::getJointAngles(x35, info);
      joint = std::max({joint, (qLo - qj).maxCoeff(), (qj - qHi).maxCoeff()});
      speed = std::max(speed, vj.cwiseAbs().cwiseQuotient(vMaxUrdf).maxCoeff());
      if (bodyClear) {
        Eigen::Index worstRow = 0;
        const double cl = bodyClear->getValue(plan.timeTrajectory_[k], x, *problem.preComputationPtr).minCoeff(&worstRow);
        if (std::isnan(clearMin) || cl < clearMin) { clearMin = cl; clearRow = bodyClear->rowName(worstRow); clearT = plan.timeTrajectory_[k]; }
      }
    }
    // The contact pattern, one group per 0.1 s: L, R, H for a loaded left foot, right foot, right hand, and h for the
    // left hand (G1_HANDS=2); a dot when not loaded.
    std::string pattern;
    for (size_t k = 0; k < inputsN; ++k) {
      const double t = plan.timeTrajectory_[k];
      if (k > 0 && std::floor(t / 0.1 + 1e-6) == std::floor(plan.timeTrajectory_[k - 1] / 0.1 + 1e-6)) continue;
      if (!pattern.empty()) pattern += "|";
      pattern += loaded[k][0] ? "L" : ".";
      pattern += loaded[k][1] ? "R" : ".";
      pattern += loaded[k][2] ? "H" : ".";
      if (leftPalm) pattern += loaded[k][3] ? "h" : ".";
    }

    const vector_t& xEnd = plan.stateTrajectory_.back();
    const double endSpeed = xEnd.head(3).norm();
    const double endSpin = xEnd.segment(3, 3).norm();
    const double endHeight = xEnd(8) - xTarget(8);
    const double endPitch = xEnd(10);
    double pitchPeak = 0.0;
    for (const vector_t& x : plan.stateTrajectory_) { pitchPeak = std::max(pitchPeak, std::abs(x(10))); tiltPeak = std::max(tiltPeak, pelvisTilt(x)); }
    const vector_t xEnd35 = xEnd.head(N35);
    const double endJoints = (centroidal_model::getJointAngles(xEnd35, info) - centroidal_model::getJointAngles(xTarget35, info)).norm();
    const double endJointSpeed = xEnd.segment(N35, NJ).cwiseAbs().maxCoeff();
    const double travelled = xEnd.tail(N_TRAVEL).maxCoeff();  // the farthest any contact slid while loaded (m)
    const std::string& trace = result.trace;  // the cost at each chunk's end of the last stage ("!": the dynamics did not close)

    std::cout << (pass == 0 ? "RESULT " : "REPLAY ") << (rayFile ? "row=" : "push=") << push << " exact=" << (exact ? 1 : 0) << " polish=" << polishDone << " replay_far=" << replayNote.far << " replay_end=" << replayNote.end << " replay_fix=" << replayNote.fix
              << " replay_strength=" << replayNote.strength << " warm=" << (n > 0 || haveGuess ? 1 : 0) << " iters=" << result.rounds + roundsA << " ramp=" << (rampTrace.empty() ? "none" : rampTrace) << " tighten=" << tightened << " tighten_clear=" << (tightenTrace.empty() ? "none" : tightenTrace) << " rounds_a=" << roundsA
              << " cost_a=" << costA << " best_chunk=" << result.bestChunk << " wall_s=" << wall
              << " qp_avg_ms=" << bench.solveQpTime << " lin_avg_ms=" << bench.linearQuadraticApproximationTime
              << " cost=" << last.cost << " eq_sse=" << last.equalityConstraintsSSE << " dyn_sse=" << last.dynamicsViolationSSE
              << " joint=" << joint << " speed=" << speed << " accel_peak=" << accel << " dv_peak=" << dvPeak << " motor=" << motor << " line=" << linePeak << " wrist=" << wristPeak << " wrist_joint=" << wristJoint << " base_res=" << baseRes << " torque_static=" << torque << " tilt_deg=" << TILT * 180.0 / M_PI << " tilt_max=" << tiltPeak << " tau_rate=" << tauRate << " tau_jumps=" << tauJumps << " tau_cost=" << tauCost << " tau_check=" << tauCheck << " chart_pitch_max=" << pitchPeak << " clear=" << clearMin << " clear_row=" << clearRow << " clear_t=" << clearT
              << " sink=" << sink << " lift_l=" << liftL << " lift_r=" << liftR << " hand_low=" << handLow << " hand_f=" << handForce
              << " hand_t=" << handDownT << " land_v=" << landSpeed
              << " end_speed=" << endSpeed << " end_spin=" << endSpin << " end_height=" << endHeight << " end_pitch=" << endPitch
              << " end_joints=" << endJoints << " end_zl=" << centreZEnd[0] << " end_zr=" << centreZEnd[1] << " end_zh=" << centreZEnd[2]
              << " end_feet_f=" << feetForceEnd << " end_hand_f=" << handForceEnd << " end_qd=" << endJointSpeed
              << " gap_max=" << gapMax << " free_v=" << freeVelocity.norm() << " flight_s=" << flight << " peak_f=" << peakForce << " slide=" << slide << " travel=" << travelled;
    if (leftPalm) {
      std::cout << " hand_l_low=" << handLowL << " hand_l_f=" << handForceL << " hand_l_t=" << handDownTL << " end_zhl=" << centreZEnd[LEFT_HAND]
                << " end_hand_lf=" << handForceEndL;
    }
    if (pass == 0) {
      const bool good = replayNote.ok && replayNote.far <= 0.02 && joint <= 1e-6 && speed <= 1.0 && (speedLine ? linePeak : motor) <= 1.0 && !(wristPeak > 1.0) &&
                        !(clearMin < -0.003) && sink <= 0.035 && dvPeak <= 1.0;
      if (good) {
        lastGood = result.plan;
        haveGood = true;
        haveNeighbour = true;
      }
      lastTryGood = good;
      previousPlan = (good || !chainGood || !haveGood) ? result.plan : lastGood;
      std::cout << " good=" << (good ? 1 : 0) << " try=" << attempt + 1;
    }
    std::cout << " trace=" << trace << " pattern=" << pattern << std::endl;

    if (!dumpFile.empty()) {
      std::string file = dumpFile;
      if (pass == 1) {  // the replay goes beside the plan
        const auto slash = file.rfind('/');
        file = (slash == std::string::npos ? "" : file.substr(0, slash + 1)) + "replay_" + (slash == std::string::npos ? file : file.substr(slash + 1));
      }
      if (starts.size() > 1 || rayFile) {  // a start file always gets the row suffix, even with one row
        const auto dot = file.rfind(".csv");
        file = (dot == std::string::npos ? file : file.substr(0, dot)) + "_" + fileTag + ".csv";
      }
      std::ofstream out(file);
      out << "t";
      for (size_t i = 0; i < N35; ++i) out << ",x" << i;
      for (size_t i = 0; i < infoFull.inputDim; ++i) out << ",u" << i;  // 3 wrenches, then the 23 joint speeds
      for (size_t c = 0; c < contacts.size(); ++c) out << ",c" << c;    // 1: this contact is loaded while the row's input acts
      for (size_t i = 0; i < NU; ++i) out << ",a" << i;                 // the speed changes (the planner's inputs)
      out << ",floor";                                                  // the height of the floor's surface
      for (size_t c = 0; c < N_TRAVEL; ++c) out << ",travel" << c;      // how far each contact has slid while loaded
      if (leftPalm) for (size_t i = 0; i < 6; ++i) out << ",lh" << i;  // the left hand's wrench (G1_HANDS=2), as u12..u17 for the right
      out << ",tilt";                                                   // the chart the solver used (deg); the x columns hold the pelvis's own angles
      out << "\n" << std::setprecision(12);
      for (size_t k = 0; k < rowsN; ++k) {
        out << plan.timeTrajectory_[k];
        vector_t xOut = plan.stateTrajectory_[k].head(N35);
        fromChart(xOut);
        for (size_t i = 0; i < N35; ++i) out << "," << xOut(i);
        const bool hasInput = k < inputsN;
        for (size_t c = 0; c < 3; ++c) {  // the feet and the right hand; the left hand's wrench goes last
          for (size_t i = 0; i < 6; ++i) out << "," << (hasInput ? wrenchRows[k][c](i) : 0.0);
        }
        // the joint speeds the pose advances with over this step: the ones the step ends with (semi-implicit Euler)
        for (size_t i = 0; i < NJ; ++i) out << "," << (hasInput ? plan.stateTrajectory_[k](N35 + i) + law.dt * plan.inputTrajectory_[k](i) : 0.0);
        for (size_t c = 0; c < contacts.size(); ++c) out << "," << (hasInput && loaded[k][c] ? 1 : 0);
        for (size_t i = 0; i < NU; ++i) out << "," << (hasInput ? plan.inputTrajectory_[k](i) : 0.0);
        out << "," << law.floor;
        for (size_t c = 0; c < N_TRAVEL; ++c) out << "," << plan.stateTrajectory_[k](N35 + NJ + c);
        if (leftPalm) for (size_t i = 0; i < 6; ++i) out << "," << (hasInput ? wrenchRows[k][LEFT_HAND](i) : 0.0);
        out << "," << TILT * 180.0 / M_PI;
        out << "\n";
      }
    }
    }  // plan, then its replay
   }  // tries
  }
  return 0;
}
