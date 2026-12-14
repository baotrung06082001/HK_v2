#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

#include <gz/common/Console.hh>
#include <gz/math/Pose3.hh>
#include <gz/math/Quaternion.hh>
#include <gz/math/Vector3.hh>
#include <gz/plugin/Register.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/components/Pose.hh>
#include <sdf/Element.hh>

namespace drone_chase
{
class PropSpin : public gz::sim::System,
                 public gz::sim::ISystemConfigure,
                 public gz::sim::ISystemPreUpdate
{
  struct PropSpec
  {
    std::string visualName;
    gz::math::Vector3d axis{1.0, 0.0, 0.0};
    double omega{30.0};
    double angle{0.0};
    gz::sim::Entity entity{gz::sim::kNullEntity};
    gz::math::Pose3d basePose{gz::math::Pose3d::Zero};
    bool ready{false};
  };

  public: void Configure(const gz::sim::Entity &_entity,
                         const std::shared_ptr<const sdf::Element> &_sdf,
                         gz::sim::EntityComponentManager &_ecm,
                         gz::sim::EventManager &) override
  {
    this->model = gz::sim::Model(_entity);
    const std::string linkName = _sdf->HasElement("link_name")
        ? _sdf->Get<std::string>("link_name")
        : (_sdf->HasElement("link") ? _sdf->Get<std::string>("link") : std::string("body"));
    this->link = gz::sim::Link(this->model.LinkByName(_ecm, linkName));
    if (!this->link.Valid(_ecm))
    {
      gzerr << "[PropSpin] link '" << linkName << "' not found in model '"
            << this->model.Name(_ecm) << "'\n";
      return;
    }

    auto sdf = const_cast<sdf::Element *>(_sdf.get());
    for (auto elem = sdf->GetElement("prop"); elem; elem = elem->GetNextElement("prop"))
    {
      if (!elem->HasElement("visual"))
        continue;
      PropSpec spec;
      spec.visualName = elem->Get<std::string>("visual");
      if (elem->HasElement("axis"))
        spec.axis = elem->Get<gz::math::Vector3d>("axis");
      if (spec.axis.Length() < 1e-9)
        spec.axis = gz::math::Vector3d::UnitX;
      spec.axis.Normalize();
      if (elem->HasElement("omega"))
        spec.omega = elem->Get<double>("omega");
      if (elem->HasElement("phase"))
        spec.angle = elem->Get<double>("phase");

      spec.entity = this->link.VisualByName(_ecm, spec.visualName);
      if (spec.entity != gz::sim::kNullEntity)
      {
        auto poseComp = _ecm.Component<gz::sim::components::Pose>(spec.entity);
        if (poseComp)
        {
          spec.basePose = poseComp->Data();
          spec.ready = true;
        }
      }
      if (!spec.ready)
      {
        gzwarn << "[PropSpin] visual '" << spec.visualName << "' not ready yet in model '"
               << this->model.Name(_ecm) << "', will retry on first PreUpdate\n";
      }
      this->props.push_back(spec);
    }
  }

  public: void PreUpdate(const gz::sim::UpdateInfo &_info,
                         gz::sim::EntityComponentManager &_ecm) override
  {
    if (_info.paused || this->props.empty() || !this->link.Valid(_ecm))
      return;

    const double dt = std::clamp(
        std::chrono::duration<double>(_info.dt).count(), 0.0, 0.1);
    if (dt <= 0.0)
      return;

    constexpr double kTwoPi = 2.0 * M_PI;
    for (auto &p : this->props)
    {
      if (!p.ready)
      {
        p.entity = this->link.VisualByName(_ecm, p.visualName);
        if (p.entity == gz::sim::kNullEntity)
          continue;
        auto poseComp = _ecm.Component<gz::sim::components::Pose>(p.entity);
        if (!poseComp)
          continue;
        p.basePose = poseComp->Data();
        p.ready = true;
      }

      p.angle = std::fmod(p.angle + p.omega * dt, kTwoPi);
      const gz::math::Quaterniond qSpin(p.axis, p.angle);
      const gz::math::Pose3d newPose(p.basePose.Pos(), qSpin * p.basePose.Rot());

      auto poseComp = _ecm.Component<gz::sim::components::Pose>(p.entity);
      if (poseComp)
      {
        *poseComp = gz::sim::components::Pose(newPose);
        _ecm.SetChanged(p.entity, gz::sim::components::Pose::typeId,
                        gz::sim::ComponentState::PeriodicChange);
      }
    }
  }

  private: gz::sim::Model model{gz::sim::kNullEntity};
  private: gz::sim::Link link{gz::sim::kNullEntity};
  private: std::vector<PropSpec> props;
};
}  // namespace drone_chase

GZ_ADD_PLUGIN(drone_chase::PropSpin,
              gz::sim::System,
              drone_chase::PropSpin::ISystemConfigure,
              drone_chase::PropSpin::ISystemPreUpdate)
GZ_ADD_PLUGIN_ALIAS(drone_chase::PropSpin, "drone_chase::PropSpin")
