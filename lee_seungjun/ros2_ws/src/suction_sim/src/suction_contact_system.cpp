#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <string>
#include <vector>

#include <gz/msgs/boolean.pb.h>
#include <gz/msgs/contacts.pb.h>
#include <gz/msgs/pose.pb.h>
#include <gz/msgs/stringmsg.pb.h>
#include <gz/plugin/Register.hh>
#include <gz/sim/EntityComponentManager.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/DetachableJoint.hh>
#include <gz/sim/components/Model.hh>
#include <gz/sim/components/Name.hh>
#include <gz/transport/Node.hh>
#include <sdf/Element.hh>

namespace suction_sim
{
class ContactSuction :
  public gz::sim::System,
  public gz::sim::ISystemConfigure,
  public gz::sim::ISystemPreUpdate
{
public:
  void Configure(const gz::sim::Entity & entity, const std::shared_ptr<const sdf::Element> & sdf,
    gz::sim::EntityComponentManager &, gz::sim::EventManager &) override
  {
    arm = gz::sim::Model(entity);
    cupName = sdf->Get<std::string>("cup_link", "suction_tip").first;
    cupCollisionName = sdf->Get<std::string>("cup_collision", "cup_contact").first;
    node.Subscribe("/cell/suction/request", &ContactSuction::OnRequest, this);
    node.Subscribe("/cell/suction/target", &ContactSuction::OnTarget, this);
    node.Subscribe("/world/suction_cell/model/suction_surrogate/link/suction_tip/sensor/suction_contact/contact", &ContactSuction::OnContact, this);
    state = node.Advertise<gz::msgs::StringMsg>("/cell/suction/state");
    for (const std::string & name : products) {
      posePublications.push_back(node.Advertise<gz::msgs::Pose>("/cell/object/" + name + "/pose"));
    }
  }

  void PreUpdate(const gz::sim::UpdateInfo & info, gz::sim::EntityComponentManager & ecm) override
  {
    if (info.paused) {return;}
    const auto cup = arm.LinkByName(ecm, cupName);
    if (cup == gz::sim::kNullEntity) {return;}
    std::string selected;
    gz::msgs::Contacts contact;
    std::chrono::steady_clock::time_point received, commandTime;
    {
      std::lock_guard<std::mutex> lock(inputLock);
      selected = target;
      contact = lastContact;
      received = contactTime;
      commandTime = activationTime;
    }
    const bool on = enabled.load();
    if (!on && joint != gz::sim::kNullEntity) {
      ecm.RequestRemoveEntity(joint);
      joint = gz::sim::kNullEntity;
      attached.clear();
    }
    const auto parent = gz::sim::Link(cup);
    const auto cupCollision = parent.CollisionByName(ecm, cupCollisionName);
    bool actualContact = false;
    if (Allowed(selected)) {
      const auto object = FindModel(ecm, selected);
      const auto body = gz::sim::Model(object).LinkByName(ecm, "body");
      if (body != gz::sim::kNullEntity) {
        const auto objectCollision = gz::sim::Link(body).CollisionByName(ecm, "object_collision");
        const auto stamp = std::chrono::seconds(contact.header().stamp().sec()) +
          std::chrono::nanoseconds(contact.header().stamp().nsec());
        const auto age = info.simTime - stamp;
        const bool timely = std::chrono::steady_clock::now() - received <= std::chrono::milliseconds(110);
        const bool current = !contact.header().has_stamp() ||
          (age >= -std::chrono::milliseconds(4) && age <= std::chrono::milliseconds(120));
        if (timely && current && (!on || received >= commandTime)) {
          for (const auto & point : contact.contact()) {
            const auto & a = point.collision1();
            const auto & b = point.collision2();
            const bool ids = cupCollision != gz::sim::kNullEntity &&
              objectCollision != gz::sim::kNullEntity &&
              ((a.id() == cupCollision && b.id() == objectCollision) ||
              (b.id() == cupCollision && a.id() == objectCollision));
            const std::string objectSuffix = selected + "::body::object_collision";
            const bool names =
              (Contains(a.name(), cupCollisionName) && Contains(b.name(), objectSuffix)) ||
              (Contains(b.name(), cupCollisionName) && Contains(a.name(), objectSuffix));
            actualContact |= ids || names;
          }
        }
        const auto tcp = gz::sim::worldPose(cup, ecm);
        const auto targetPose = gz::sim::worldPose(body, ecm);
        const auto minusZ = -targetPose.Rot().RotateVector(gz::math::Vector3d::UnitZ);
        const auto outward = tcp.Rot().RotateVector(gz::math::Vector3d::UnitX);
        const auto offset = targetPose.Rot().RotateVectorReverse(tcp.Pos() - targetPose.Pos());
        if (on && joint == gz::sim::kNullEntity && actualContact &&
          outward.Dot(minusZ) >= 0.86 && std::hypot(offset.X(), offset.Y()) <= 0.048 &&
          offset.Z() >= 0.012 && offset.Z() <= 0.052)
        {
          joint = ecm.CreateEntity();
          ecm.CreateComponent(joint, gz::sim::components::DetachableJoint({cup, body, "fixed"}));
          attached = selected;
        }
      }
    }
    if (info.simTime - lastPublish >= std::chrono::milliseconds(33) || info.simTime < lastPublish) {
      lastPublish = info.simTime;
      gz::msgs::StringMsg msg;
      msg.set_data(attached.empty() ? (actualContact ? "contact:" + selected : "detached") :
        "attached:" + attached);
      state.Publish(msg);
      for (std::size_t i = 0; i < products.size(); ++i) {
        const auto e = FindModel(ecm, products[i]);
        if (e == gz::sim::kNullEntity) {continue;}
        const auto pose = gz::sim::worldPose(e, ecm);
        gz::msgs::Pose out;
        out.set_name(products[i]);
        out.mutable_position()->set_x(pose.Pos().X());
        out.mutable_position()->set_y(pose.Pos().Y());
        out.mutable_position()->set_z(pose.Pos().Z());
        out.mutable_orientation()->set_x(pose.Rot().X());
        out.mutable_orientation()->set_y(pose.Rot().Y());
        out.mutable_orientation()->set_z(pose.Rot().Z());
        out.mutable_orientation()->set_w(pose.Rot().W());
        posePublications[i].Publish(out);
      }
    }
  }

private:
  static bool Contains(const std::string & value, const std::string & fragment)
  {return value.find(fragment) != std::string::npos;}

  gz::sim::Entity FindModel(gz::sim::EntityComponentManager & ecm, const std::string & name)
  {return ecm.EntityByComponents(gz::sim::components::Model(), gz::sim::components::Name(name));}

  bool Allowed(const std::string & name) const
  {return name == "sample_a" || name == "sample_b" || name == "sample_c";}

  void OnRequest(const gz::msgs::Boolean & msg)
  {
    std::lock_guard<std::mutex> lock(inputLock);
    if (msg.data() && !enabled.load()) {activationTime = std::chrono::steady_clock::now();}
    enabled.store(msg.data());
  }
  void OnTarget(const gz::msgs::StringMsg & msg)
  {
    std::lock_guard<std::mutex> lock(inputLock);
    if (!enabled.load()) {target = Allowed(msg.data()) ? msg.data() : "";}
  }
  void OnContact(const gz::msgs::Contacts & msg)
  {
    std::lock_guard<std::mutex> lock(inputLock);
    lastContact = msg;
    contactTime = std::chrono::steady_clock::now();
  }

  gz::sim::Model arm{gz::sim::kNullEntity};
  gz::sim::Entity joint{gz::sim::kNullEntity};
  gz::transport::Node node;
  gz::transport::Node::Publisher state;
  std::vector<gz::transport::Node::Publisher> posePublications;
  const std::vector<std::string> products{"sample_a", "sample_b", "sample_c"};
  std::string cupName, cupCollisionName, target, attached;
  std::chrono::steady_clock::time_point contactTime{}, activationTime{};
  std::atomic<bool> enabled{false};
  std::mutex inputLock;
  gz::msgs::Contacts lastContact;
  std::chrono::steady_clock::duration lastPublish{};
};
}  // namespace suction_sim

GZ_ADD_PLUGIN(suction_sim::ContactSuction, gz::sim::System,
  suction_sim::ContactSuction::ISystemConfigure, suction_sim::ContactSuction::ISystemPreUpdate)
GZ_ADD_PLUGIN_ALIAS(suction_sim::ContactSuction, "suction_sim::ContactSuction")
