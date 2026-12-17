/****************************************************************
  MimicObs_: one teleoperation command on DDS topic rt/mimic_obs, in the layout of TWIST2's 35-number mimic frame.
  The C++ type of MimicObs_.idl, in the form the Cyclone DDS IDL-to-C++ translator (v0.10.2) generates. Regenerate it
  with `idlc -l cxx MimicObs_.idl` if your Cyclone DDS installation has the C++ back end.
    timestamp_us  microseconds when the message was sent; 0 means stale or invalid
    action_mimic  [vx, vy, z, roll, pitch, yaw_vel, 29 joint angles in motor order]
    valid         not used on the robot (timestamp_us carries validity)
*****************************************************************/
#ifndef DDSCXX_MIMIC_OBS_MIMICOBS__HPP
#define DDSCXX_MIMIC_OBS_MIMICOBS__HPP

#include <cstdint>
#include <array>
#include <atomic>
#include <mutex>

class MimicObs_
{
private:
 int64_t timestamp_us_ = 0;
 std::array<float, 35> action_mimic_ = { };
 bool valid_ = false;

public:
  MimicObs_() = default;

  explicit MimicObs_(
    int64_t timestamp_us,
    const std::array<float, 35>& action_mimic,
    bool valid) :
    timestamp_us_(timestamp_us),
    action_mimic_(action_mimic),
    valid_(valid) { }

  int64_t timestamp_us() const { return this->timestamp_us_; }
  int64_t& timestamp_us() { return this->timestamp_us_; }
  void timestamp_us(int64_t _val_) { this->timestamp_us_ = _val_; }
  const std::array<float, 35>& action_mimic() const { return this->action_mimic_; }
  std::array<float, 35>& action_mimic() { return this->action_mimic_; }
  void action_mimic(const std::array<float, 35>& _val_) { this->action_mimic_ = _val_; }
  void action_mimic(std::array<float, 35>&& _val_) { this->action_mimic_ = _val_; }
  bool valid() const { return this->valid_; }
  bool& valid() { return this->valid_; }
  void valid(bool _val_) { this->valid_ = _val_; }

  bool operator==(const MimicObs_& _other) const
  {
    return timestamp_us_ == _other.timestamp_us_ &&
      action_mimic_ == _other.action_mimic_ &&
      valid_ == _other.valid_;
  }

  bool operator!=(const MimicObs_& _other) const
  {
    return !(*this == _other);
  }
};

#include "dds/topic/TopicTraits.hpp"
#include "org/eclipse/cyclonedds/topic/datatopic.hpp"

namespace org {
namespace eclipse {
namespace cyclonedds {
namespace topic {

template <> constexpr const char* TopicTraits<::MimicObs_>::getTypeName()
{
  return "MimicObs_";
}

template <> constexpr bool TopicTraits<::MimicObs_>::isKeyless()
{
  return true;
}

#ifdef DDSCXX_HAS_TYPE_DISCOVERY
template<> constexpr unsigned int TopicTraits<::MimicObs_>::type_map_blob_sz() { return 310; }
template<> constexpr unsigned int TopicTraits<::MimicObs_>::type_info_blob_sz() { return 100; }
template<> inline const uint8_t * TopicTraits<::MimicObs_>::type_map_blob() {
  static const uint8_t blob[] = {
 0x67, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xf1, 0x6f, 0xc3, 0x60, 0x84, 0x20, 0x61, 0x91,
 0x28, 0xbd, 0xf6, 0x00, 0xea, 0x38, 0x3d, 0x00, 0x4f, 0x00, 0x00, 0x00, 0xf1, 0x51, 0x01, 0x00,
 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3f, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
 0x0b, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x05, 0x11, 0x10, 0x28, 0xec, 0x00,
 0x16, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x90, 0xf3, 0x01, 0x00, 0x00, 0x00,
 0x01, 0x00, 0x00, 0x00, 0x23, 0x09, 0x0a, 0x36, 0x0a, 0x23, 0x00, 0x00, 0x0b, 0x00, 0x00, 0x00,
 0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x9f, 0x7d, 0x0e, 0xe8, 0x00, 0xa0, 0x00, 0x00, 0x00,
 0x01, 0x00, 0x00, 0x00, 0xf2, 0xac, 0xba, 0xdb, 0x85, 0xb2, 0xef, 0xfb, 0x00, 0xfa, 0xdc, 0x5a,
 0x86, 0x65, 0x7f, 0x00, 0x88, 0x00, 0x00, 0x00, 0xf2, 0x51, 0x01, 0x00, 0x12, 0x00, 0x00, 0x00,
 0x00, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x4d, 0x69, 0x6d, 0x69, 0x63, 0x4f, 0x62, 0x73,
 0x5f, 0x00, 0x00, 0x00, 0x68, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x1b, 0x00, 0x00, 0x00,
 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x05, 0x00, 0x0d, 0x00, 0x00, 0x00, 0x74, 0x69, 0x6d, 0x65,
 0x73, 0x74, 0x61, 0x6d, 0x70, 0x5f, 0x75, 0x73, 0x00, 0x00, 0x00, 0x00, 0x27, 0x00, 0x00, 0x00,
 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x90, 0xf3, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
 0x23, 0x09, 0x00, 0x00, 0x0d, 0x00, 0x00, 0x00, 0x61, 0x63, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x6d,
 0x69, 0x6d, 0x69, 0x63, 0x00, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
 0x01, 0x00, 0x01, 0x00, 0x06, 0x00, 0x00, 0x00, 0x76, 0x61, 0x6c, 0x69, 0x64, 0x00, 0x00, 0x00,
 0x22, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xf2, 0xac, 0xba, 0xdb, 0x85, 0xb2, 0xef, 0xfb,
 0x00, 0xfa, 0xdc, 0x5a, 0x86, 0x65, 0x7f, 0xf1, 0x6f, 0xc3, 0x60, 0x84, 0x20, 0x61, 0x91, 0x28,
 0xbd, 0xf6, 0x00, 0xea, 0x38, 0x3d,
  };
  return blob;
}
template<> inline const uint8_t * TopicTraits<::MimicObs_>::type_info_blob() {
  static const uint8_t blob[] = {
 0x60, 0x00, 0x00, 0x00, 0x01, 0x10, 0x00, 0x40, 0x28, 0x00, 0x00, 0x00, 0x24, 0x00, 0x00, 0x00,
 0x14, 0x00, 0x00, 0x00, 0xf1, 0x6f, 0xc3, 0x60, 0x84, 0x20, 0x61, 0x91, 0x28, 0xbd, 0xf6, 0x00,
 0xea, 0x38, 0x3d, 0x00, 0x53, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
 0x00, 0x00, 0x00, 0x00, 0x02, 0x10, 0x00, 0x40, 0x28, 0x00, 0x00, 0x00, 0x24, 0x00, 0x00, 0x00,
 0x14, 0x00, 0x00, 0x00, 0xf2, 0xac, 0xba, 0xdb, 0x85, 0xb2, 0xef, 0xfb, 0x00, 0xfa, 0xdc, 0x5a,
 0x86, 0x65, 0x7f, 0x00, 0x8c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
 0x00, 0x00, 0x00, 0x00,
  };
  return blob;
}
#endif //DDSCXX_HAS_TYPE_DISCOVERY

} //namespace topic
} //namespace cyclonedds
} //namespace eclipse
} //namespace org

namespace dds {
namespace topic {

template <>
struct topic_type_name<::MimicObs_>
{
    static std::string value()
    {
      return org::eclipse::cyclonedds::topic::TopicTraits<::MimicObs_>::getTypeName();
    }
};

}
}

REGISTER_TOPIC_TYPE(::MimicObs_)

namespace org{
namespace eclipse{
namespace cyclonedds{
namespace core{
namespace cdr{

// the member list (the generator puts this in a .cpp; it is inline here so the type is one header)
template<>
inline propvec &get_type_props<::MimicObs_>() {
  static thread_local std::mutex mtx;
  static thread_local propvec props;
  static thread_local entity_properties_t *props_end = nullptr;
  static thread_local std::atomic_bool initialized {false};
  key_endpoint keylist;
  if (initialized.load(std::memory_order_relaxed)) {
    auto ptr = props.data();
    while (ptr < props_end)
      (ptr++)->is_present = false;
    return props;
  }
  std::lock_guard<std::mutex> lock(mtx);
  if (initialized.load(std::memory_order_relaxed)) {
    auto ptr = props.data();
    while (ptr < props_end)
      (ptr++)->is_present = false;
    return props;
  }
  props.clear();

  props.push_back(entity_properties_t(0, 0, false, bb_unset, extensibility::ext_final));  //root
  props.push_back(entity_properties_t(1, 0, false, get_bit_bound<int64_t>(), extensibility::ext_final, false));  //::timestamp_us
  props.push_back(entity_properties_t(1, 1, false, get_bit_bound<float>(), extensibility::ext_final, false));  //::action_mimic
  props.push_back(entity_properties_t(1, 2, false, get_bit_bound<bool>(), extensibility::ext_final, false));  //::valid

  entity_properties_t::finish(props, keylist);
  props_end = props.data() + props.size();
  initialized.store(true, std::memory_order_release);
  return props;
}

template<typename T, std::enable_if_t<std::is_base_of<cdr_stream, T>::value, bool> = true >
bool write(T& streamer, const ::MimicObs_& instance, entity_properties_t *props) {
  (void)instance;
  if (!streamer.start_struct(*props))
    return false;
  auto prop = streamer.first_entity(props);
  while (prop) {
    switch (prop->m_id) {
      case 0:
      if (!streamer.start_member(*prop))
        return false;
      if (!write(streamer, instance.timestamp_us()))
        return false;
      if (!streamer.finish_member(*prop))
        return false;
      break;
      case 1:
      if (!streamer.start_member(*prop))
        return false;
      if (!streamer.start_consecutive(true, true))
        return false;
      if (!write(streamer, instance.action_mimic()[0], instance.action_mimic().size()))
        return false;
      if (!streamer.finish_consecutive())
        return false;
      if (!streamer.finish_member(*prop))
        return false;
      break;
      case 2:
      if (!streamer.start_member(*prop))
        return false;
      if (!write(streamer, instance.valid()))
        return false;
      if (!streamer.finish_member(*prop))
        return false;
      break;
    }
    prop = streamer.next_entity(prop);
  }
  return streamer.finish_struct(*props);
}

template<typename S, std::enable_if_t<std::is_base_of<cdr_stream, S>::value, bool> = true >
bool write(S& str, const ::MimicObs_& instance, bool as_key) {
  auto &props = get_type_props<::MimicObs_>();
  str.set_mode(cdr_stream::stream_mode::write, as_key);
  return write(str, instance, props.data());
}

template<typename T, std::enable_if_t<std::is_base_of<cdr_stream, T>::value, bool> = true >
bool read(T& streamer, ::MimicObs_& instance, entity_properties_t *props) {
  (void)instance;
  if (!streamer.start_struct(*props))
    return false;
  auto prop = streamer.first_entity(props);
  while (prop) {
    switch (prop->m_id) {
      case 0:
      if (!streamer.start_member(*prop))
        return false;
      if (!read(streamer, instance.timestamp_us()))
        return false;
      if (!streamer.finish_member(*prop))
        return false;
      break;
      case 1:
      if (!streamer.start_member(*prop))
        return false;
      if (!streamer.start_consecutive(true, true))
        return false;
      if (!read(streamer, instance.action_mimic()[0], instance.action_mimic().size()))
        return false;
      if (!streamer.finish_consecutive())
        return false;
      if (!streamer.finish_member(*prop))
        return false;
      break;
      case 2:
      if (!streamer.start_member(*prop))
        return false;
      if (!read(streamer, instance.valid()))
        return false;
      if (!streamer.finish_member(*prop))
        return false;
      break;
    }
    prop = streamer.next_entity(prop);
  }
  return streamer.finish_struct(*props);
}

template<typename S, std::enable_if_t<std::is_base_of<cdr_stream, S>::value, bool> = true >
bool read(S& str, ::MimicObs_& instance, bool as_key) {
  auto &props = get_type_props<::MimicObs_>();
  str.set_mode(cdr_stream::stream_mode::read, as_key);
  return read(str, instance, props.data());
}

template<typename T, std::enable_if_t<std::is_base_of<cdr_stream, T>::value, bool> = true >
bool move(T& streamer, const ::MimicObs_& instance, entity_properties_t *props) {
  (void)instance;
  if (!streamer.start_struct(*props))
    return false;
  auto prop = streamer.first_entity(props);
  while (prop) {
    switch (prop->m_id) {
      case 0:
      if (!streamer.start_member(*prop))
        return false;
      if (!move(streamer, instance.timestamp_us()))
        return false;
      if (!streamer.finish_member(*prop))
        return false;
      break;
      case 1:
      if (!streamer.start_member(*prop))
        return false;
      if (!streamer.start_consecutive(true, true))
        return false;
      if (!move(streamer, instance.action_mimic()[0], instance.action_mimic().size()))
        return false;
      if (!streamer.finish_consecutive())
        return false;
      if (!streamer.finish_member(*prop))
        return false;
      break;
      case 2:
      if (!streamer.start_member(*prop))
        return false;
      if (!move(streamer, instance.valid()))
        return false;
      if (!streamer.finish_member(*prop))
        return false;
      break;
    }
    prop = streamer.next_entity(prop);
  }
  return streamer.finish_struct(*props);
}

template<typename S, std::enable_if_t<std::is_base_of<cdr_stream, S>::value, bool> = true >
bool move(S& str, const ::MimicObs_& instance, bool as_key) {
  auto &props = get_type_props<::MimicObs_>();
  str.set_mode(cdr_stream::stream_mode::move, as_key);
  return move(str, instance, props.data());
}

template<typename T, std::enable_if_t<std::is_base_of<cdr_stream, T>::value, bool> = true >
bool max(T& streamer, const ::MimicObs_& instance, entity_properties_t *props) {
  (void)instance;
  if (!streamer.start_struct(*props))
    return false;
  auto prop = streamer.first_entity(props);
  while (prop) {
    switch (prop->m_id) {
      case 0:
      if (!streamer.start_member(*prop))
        return false;
      if (!max(streamer, instance.timestamp_us()))
        return false;
      if (!streamer.finish_member(*prop))
        return false;
      break;
      case 1:
      if (!streamer.start_member(*prop))
        return false;
      if (!streamer.start_consecutive(true, true))
        return false;
      if (!max(streamer, instance.action_mimic()[0], instance.action_mimic().size()))
        return false;
      if (!streamer.finish_consecutive())
        return false;
      if (!streamer.finish_member(*prop))
        return false;
      break;
      case 2:
      if (!streamer.start_member(*prop))
        return false;
      if (!max(streamer, instance.valid()))
        return false;
      if (!streamer.finish_member(*prop))
        return false;
      break;
    }
    prop = streamer.next_entity(prop);
  }
  return streamer.finish_struct(*props);
}

template<typename S, std::enable_if_t<std::is_base_of<cdr_stream, S>::value, bool> = true >
bool max(S& str, const ::MimicObs_& instance, bool as_key) {
  auto &props = get_type_props<::MimicObs_>();
  str.set_mode(cdr_stream::stream_mode::max, as_key);
  return max(str, instance, props.data());
}

} //namespace cdr
} //namespace core
} //namespace cyclonedds
} //namespace eclipse
} //namespace org

#endif // DDSCXX_MIMIC_OBS_MIMICOBS__HPP
