// ChaseCamera -- Gazebo GUI plugin (gz-gui 8 / Harmonic) for drone_chase: when following an entity in the Gazebo
// viewport (right-click -> Follow, or /gui/follow, /gui/track), if the entity name matches a <rule>, the camera is
// locked behind it along its horizontal flight heading (velocity yaw, 0.35 s low-pass; holds heading below 2 m/s)
// at distance <dist> m and elevation <elev_deg> deg, always looking at the entity without lag or roll/pitch coupling
// (default Gazebo Follow interpolates at 1%/frame and rotates offset with full attitude).
//
// Mechanism: CameraTracking keeps follow state (unfollow works normally); on PreRender (after scene pose updates,
// just before rendering), this plugin sets FollowPGain = TrackPGain = 0 to suppress CameraTracking interpolation
// and directly sets the camera world pose. Mouse wheel adjusts distance (x1.15 per notch, clamped to 1-500 m).
// Entities without a <rule> retain default Gazebo Follow behavior.
//
// Config (gui.config, see scripts/sim_setup/chase_gui_config.py):
//   <plugin filename="ChaseCamera" name="Chase camera">
//     <rule name="KSISR" dist="20" elev_deg="15"/> <rule name="Target" dist="20" elev_deg="15"/> ...
//   </plugin>
// Logs: gzmsg "ChaseCamera: following <name> ..." on start; /gui/camera/pose publishes the resulting camera pose.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <variant>

#include <gz/common/Console.hh>
#include <gz/common/MouseEvent.hh>
#include <gz/gui/Application.hh>
#include <gz/gui/GuiEvents.hh>
#include <gz/gui/MainWindow.hh>
#include <gz/gui/Plugin.hh>
#include <gz/math/Matrix4.hh>
#include <gz/math/Pose3.hh>
#include <gz/plugin/Register.hh>
#include <gz/rendering/Camera.hh>
#include <gz/rendering/RenderingIface.hh>
#include <gz/rendering/Scene.hh>

#include "ChaseCameraMath.hh"

namespace drone_chase
{
class ChaseCamera : public gz::gui::Plugin
{
  struct Rule
  {
    double dist = 5.0;
    double elevDeg = 15.0;
  };

public:
  ChaseCamera() = default;
  ~ChaseCamera() override = default;

  void LoadConfig(const tinyxml2::XMLElement *_pluginElem) override
  {
    if (this->title.empty())
      this->title = "Chase camera";
    if (_pluginElem)
    {
      for (auto *r = _pluginElem->FirstChildElement("rule"); r; r = r->NextSiblingElement("rule"))
      {
        const char *name = r->Attribute("name");
        if (!name)
          continue;
        Rule rule;
        r->QueryDoubleAttribute("dist", &rule.dist);
        r->QueryDoubleAttribute("elev_deg", &rule.elevDeg);
        this->rules[name] = rule;
      }
    }
    std::string s;
    for (const auto &[n, r] : this->rules)
      s += " " + n + "=" + std::to_string(r.dist).substr(0, 5) + "m";
    gzmsg << "ChaseCamera: rules" << s << std::endl;
    gz::gui::App()->findChild<gz::gui::MainWindow *>()->installEventFilter(this);
  }

protected:
  bool eventFilter(QObject *_obj, QEvent *_event) override
  {
    if (_event->type() == gz::gui::events::PreRender::kType)
      this->OnPreRender();
    else if (_event->type() == gz::gui::events::ScrollOnScene::kType && this->active)
    {
      auto *ev = static_cast<gz::gui::events::ScrollOnScene *>(_event);
      const int dy = ev->Mouse().Scroll().Y();
      if (dy != 0)
        this->dist = std::clamp(this->dist * std::pow(1.15, dy > 0 ? 1.0 : -1.0), 1.0, 500.0);
    }
    return QObject::eventFilter(_obj, _event);
  }

private:
  const Rule *FindRule(const std::string &_name) const
  {
    auto it = this->rules.find(_name);
    if (it == this->rules.end())
    {
      const auto k = _name.rfind("::");
      if (k != std::string::npos)
        it = this->rules.find(_name.substr(k + 2));
    }
    return it == this->rules.end() ? nullptr : &it->second;
  }

  void FindCamera()
  {
    if (!this->scene)
      this->scene = gz::rendering::sceneFromFirstRenderEngine();
    if (!this->scene)
      return;
    for (unsigned int i = 0; i < this->scene->NodeCount(); ++i)
    {
      auto cam = std::dynamic_pointer_cast<gz::rendering::Camera>(this->scene->NodeByIndex(i));
      if (cam && cam->HasUserData("user-camera") && std::get<bool>(cam->UserData("user-camera")))
      {
        this->camera = cam;
        return;
      }
    }
  }

  void OnPreRender()
  {
    if (!this->camera)
    {
      this->FindCamera();
      if (!this->camera)
        return;
    }
    gz::rendering::NodePtr target = this->camera->FollowTarget();
    const Rule *rule = target ? this->FindRule(target->Name()) : nullptr;
    if (!rule)
    {
      if (this->active)
        gzmsg << "ChaseCamera: stopped following " << this->name << std::endl;
      this->active = false;
      return;
    }
    if (!this->active || target->Name() != this->name)
    {
      this->active = true;
      this->name = target->Name();
      this->dist = rule->dist;
      this->elevDeg = rule->elevDeg;
      this->state = ChaseCamState();
      gzmsg << "ChaseCamera: following " << this->name << " at " << this->dist << " m, elev " << this->elevDeg
            << " deg" << std::endl;
    }
    // disable CameraTracking interpolation (it retains the follow/track target; zero P-gain prevents overrides)
    this->camera->SetFollowPGain(0.0);
    this->camera->SetTrackPGain(0.0);

    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    const gz::math::Pose3d p = target->WorldPose();
    UpdateYaw(this->state, t, p.Pos().X(), p.Pos().Y(), p.Rot().Yaw());
    double c[3];
    CameraPosition(this->state, p.Pos().X(), p.Pos().Y(), p.Pos().Z(), this->dist, this->elevDeg, c);
    const gz::math::Vector3d eye(c[0], c[1], c[2]);
    const gz::math::Pose3d look = gz::math::Matrix4d::LookAt(eye, p.Pos()).Pose();
    this->camera->SetWorldPose(gz::math::Pose3d(eye, look.Rot()));
  }

  std::map<std::string, Rule> rules;
  gz::rendering::ScenePtr scene;
  gz::rendering::CameraPtr camera;
  bool active = false;
  std::string name;
  double dist = 5.0;
  double elevDeg = 15.0;
  ChaseCamState state;
};
}  // namespace drone_chase

GZ_ADD_PLUGIN(drone_chase::ChaseCamera, gz::gui::Plugin)
