"""Generate SDF models for ownship_zephyr, rival_zephyr_1, and rival_zephyr_2 without duplicating XML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PlaneSpec:
    model_name: str
    fdm_port_in: int
    livery_rgba: str
    description: str
    has_nose_camera: bool = False
    camera_topic: str = "/uav_0/camera/image_raw"


PLANE_SPECS = [
    PlaneSpec(
        model_name="ownship_zephyr",
        fdm_port_in=9002,
        livery_rgba="0.10 0.45 0.95 1.0",
        description="Ownship fixed-wing Zephyr with nose-mounted 640x480@30fps camera and ArduPilotPlugin (port 9002).",
        has_nose_camera=True,
        camera_topic="/uav_0/camera/image_raw",
    ),
    PlaneSpec(
        model_name="rival_zephyr_1",
        fdm_port_in=9012,
        livery_rgba="0.92 0.12 0.12 1.0",
        description="Rival fixed-wing Zephyr 1 (crimson livery) with ArduPilotPlugin (port 9012).",
    ),
    PlaneSpec(
        model_name="rival_zephyr_2",
        fdm_port_in=9022,
        livery_rgba="0.96 0.65 0.05 1.0",
        description="Rival fixed-wing Zephyr 2 (amber livery) with ArduPilotPlugin (port 9022).",
    ),
    PlaneSpec(
        model_name="rival_zephyr_3",
        fdm_port_in=9032,
        livery_rgba="0.90 0.12 0.72 1.0",
        description="Rival fixed-wing Zephyr 3 (magenta livery) with ArduPilotPlugin (port 9032).",
    ),
    PlaneSpec(
        model_name="rival_zephyr_4",
        fdm_port_in=9042,
        livery_rgba="0.96 0.36 0.08 1.0",
        description="Rival fixed-wing Zephyr 4 (coral-orange livery) with ArduPilotPlugin (port 9042).",
    ),
    PlaneSpec(
        model_name="rival_zephyr_5",
        fdm_port_in=9052,
        livery_rgba="0.62 0.14 0.94 1.0",
        description="Rival fixed-wing Zephyr 5 (violet livery) with ArduPilotPlugin (port 9052).",
    ),
    PlaneSpec(
        model_name="rival_zephyr_6",
        fdm_port_in=9062,
        livery_rgba="0.96 0.16 0.56 1.0",
        description="Rival fixed-wing Zephyr 6 (rose-pink livery) with ArduPilotPlugin (port 9062).",
    ),
    PlaneSpec(
        model_name="rival_zephyr_7",
        fdm_port_in=9072,
        livery_rgba="0.95 0.88 0.06 1.0",
        description="Rival fixed-wing Zephyr 7 (bright-yellow livery) with ArduPilotPlugin (port 9072).",
    ),
    PlaneSpec(
        model_name="rival_zephyr_8",
        fdm_port_in=9082,
        livery_rgba="0.90 0.08 0.18 1.0",
        description="Rival fixed-wing Zephyr 8 (scarlet-ruby livery) with ArduPilotPlugin (port 9082).",
    ),
]


def _nose_camera_xml(topic: str) -> str:
    return f"""
    <link name="nose_camera_link">
      <pose degrees="true">0 -0.58 0.03 0 0 -90</pose>
      <inertial>
        <mass>0.02</mass>
        <inertia>
          <ixx>1e-5</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>1e-5</iyy><iyz>0</iyz><izz>1e-5</izz>
        </inertia>
      </inertial>
      <visual name="camera_lens">
        <geometry><box><size>0.03 0.03 0.03</size></box></geometry>
        <material>
          <ambient>0.1 0.1 0.1 1</ambient>
          <diffuse>0.1 0.1 0.1 1</diffuse>
        </material>
      </visual>
      <sensor name="nose_camera" type="camera">
        <gz_frame_id>nose_camera_link</gz_frame_id>
        <pose>0 0 0 0 0 0</pose>
        <camera>
          <horizontal_fov>0.88</horizontal_fov>
          <image>
            <width>640</width>
            <height>480</height>
            <format>R8G8B8</format>
          </image>
          <clip>
            <near>0.1</near>
            <far>3000</far>
          </clip>
        </camera>
        <always_on>1</always_on>
        <update_rate>30</update_rate>
        <visualize>false</visualize>
        <topic>{topic}</topic>
      </sensor>
    </link>
    <joint name="nose_camera_joint" type="fixed">
      <parent>wing</parent>
      <child>nose_camera_link</child>
    </joint>
"""


def _build_model_config(spec: PlaneSpec) -> str:
    return f"""<?xml version="1.0"?>
<model>
  <name>{spec.model_name}</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <author><name>Savasan IHA Team</name></author>
  <description>{spec.description}</description>
</model>
"""


def _build_model_sdf(spec: PlaneSpec) -> str:
    cam_block = _nose_camera_xml(spec.camera_topic) if spec.has_nose_camera else ""
    return f"""<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{spec.model_name}">
    <link name="wing">
      <inertial>
        <pose>0 -0.12 0 0 0 0</pose>
        <mass>1.5</mass>
        <inertia>
          <ixx>0.083137104</ixx><ixy>0</ixy><iyy>0.387382402</iyy>
          <ixz>0</ixz><iyz>0</iyz><izz>0.469845106</izz>
        </inertia>
      </inertial>
      <visual name="visual">
        <geometry>
          <mesh>
            <uri>model://zephyr/meshes/wing.dae</uri>
            <submesh><name>Wing</name><center>true</center></submesh>
          </mesh>
        </geometry>
      </visual>
      <!-- High-visibility livery fairing & twin tailfins for clear visual ID -->
      <visual name="canopy_pod_visual">
        <pose>0 -0.05 0.06 0 0 0</pose>
        <geometry><box><size>0.26 0.85 0.18</size></box></geometry>
        <material>
          <ambient>{spec.livery_rgba}</ambient>
          <diffuse>{spec.livery_rgba}</diffuse>
        </material>
      </visual>
      <visual name="left_wing_livery">
        <pose>-0.42 0.08 0.03 0 0 0</pose>
        <geometry><box><size>0.62 0.34 0.06</size></box></geometry>
        <material>
          <ambient>{spec.livery_rgba}</ambient>
          <diffuse>{spec.livery_rgba}</diffuse>
        </material>
      </visual>
      <visual name="right_wing_livery">
        <pose>0.42 0.08 0.03 0 0 0</pose>
        <geometry><box><size>0.62 0.34 0.06</size></box></geometry>
        <material>
          <ambient>{spec.livery_rgba}</ambient>
          <diffuse>{spec.livery_rgba}</diffuse>
        </material>
      </visual>
      <visual name="left_tailfin_livery">
        <pose>-0.68 0.25 0.13 0 0 0</pose>
        <geometry><box><size>0.04 0.28 0.24</size></box></geometry>
        <material>
          <ambient>{spec.livery_rgba}</ambient>
          <diffuse>{spec.livery_rgba}</diffuse>
        </material>
      </visual>
      <visual name="right_tailfin_livery">
        <pose>0.68 0.25 0.13 0 0 0</pose>
        <geometry><box><size>0.04 0.28 0.24</size></box></geometry>
        <material>
          <ambient>{spec.livery_rgba}</ambient>
          <diffuse>{spec.livery_rgba}</diffuse>
        </material>
      </visual>

      <collision name="body_collision">
        <geometry>
          <mesh>
            <uri>model://zephyr/meshes/wing.dae</uri>
            <submesh><name>Wing</name><center>true</center></submesh>
          </mesh>
        </geometry>
      </collision>
      <collision name="right_rudder_collision">
        <pose>-0.76435 0.33918 0.002 -0.03 0 0</pose>
        <geometry><box><size>.005 0.12993 .12688</size></box></geometry>
      </collision>
      <collision name="left_rudder_collision">
        <pose>0.76435 0.33918 0.002 -0.03 0 0</pose>
        <geometry><box><size>.005 0.12993 .12688</size></box></geometry>
      </collision>

      <!-- Low-friction landing skids keeping prop clear of ground for runway takeoff -->
      <collision name="skid_nose">
        <pose>0 -0.45 -0.17 0 0 0</pose>
        <geometry><sphere><radius>0.03</radius></sphere></geometry>
        <surface><friction><ode><mu>0.02</mu><mu2>0.02</mu2></ode></friction></surface>
      </collision>
      <collision name="skid_left">
        <pose>0.35 0.15 -0.17 0 0 0</pose>
        <geometry><sphere><radius>0.03</radius></sphere></geometry>
        <surface><friction><ode><mu>0.02</mu><mu2>0.02</mu2></ode></friction></surface>
      </collision>
      <collision name="skid_right">
        <pose>-0.35 0.15 -0.17 0 0 0</pose>
        <geometry><sphere><radius>0.03</radius></sphere></geometry>
        <surface><friction><ode><mu>0.02</mu><mu2>0.02</mu2></ode></friction></surface>
      </collision>
    </link>

    <link name="propeller">
      <pose degrees="true">0 0.07 0.008 0 90 0</pose>
      <inertial>
        <mass>.05</mass>
        <inertia>
          <ixx>0.000367571</ixx><ixy>0</ixy><iyy>0.00036985</iyy>
          <ixz>0</ixz><iyz>0</iyz><izz>0.000003187</izz>
        </inertia>
      </inertial>
      <visual name="visual">
        <geometry>
          <mesh>
            <uri>model://zephyr/meshes/wing.dae</uri>
            <submesh><name>Propeller</name><center>true</center></submesh>
          </mesh>
        </geometry>
      </visual>
      <collision name="blade1">
        <pose>0 0 0.074205 0 0 0.3</pose>
        <geometry><box><size>0.02561 0.00541 0.14841</size></box></geometry>
      </collision>
      <collision name="blade2">
        <pose>0 0 -0.074205 0 0 -0.3</pose>
        <geometry><box><size>0.02561 0.00541 0.14841</size></box></geometry>
      </collision>
    </link>

    <link name="flap_left">
      <pose>0.4530 .239 0.007 0 0 0</pose>
      <inertial>
        <pose>0 0 0 0 0 0.32445671</pose>
        <mass>.1</mass>
        <inertia>
          <ixx>0.000102319</ixx><ixy>0</ixy><iyy>0.00334417</iyy>
          <ixz>0</ixz><iyz>0</iyz><izz>0.003446072</izz>
        </inertia>
      </inertial>
      <visual name="visual">
        <geometry>
          <mesh>
            <uri>model://zephyr/meshes/wing.dae</uri>
            <submesh><name>Flap_Left</name><center>true</center></submesh>
          </mesh>
        </geometry>
      </visual>
      <collision name="collision">
        <pose>-0.01 0.01 0 0 0 0.32445671</pose>
        <geometry><box><size>0.633463031 0.110694312 0.005</size></box></geometry>
      </collision>
    </link>

    <link name="flap_right">
      <pose>-0.4530 .239 0.007 0 0 0</pose>
      <inertial>
        <pose>0 0 0 0 0 -0.32445671</pose>
        <mass>.1</mass>
        <inertia>
          <ixx>0.000102319</ixx><ixy>0</ixy><iyy>0.00334417</iyy>
          <ixz>0</ixz><iyz>0</iyz><izz>0.003446072</izz>
        </inertia>
      </inertial>
      <visual name="visual">
        <geometry>
          <mesh>
            <uri>model://zephyr/meshes/wing.dae</uri>
            <submesh><name>Flap_Right</name><center>true</center></submesh>
          </mesh>
        </geometry>
      </visual>
      <collision name="collision">
        <pose>0.01 0.01 0 0 0 -0.32445671</pose>
        <geometry><box><size>0.633463031 0.110694312 0.005</size></box></geometry>
      </collision>
    </link>

    <joint name="propeller_joint" type="revolute">
      <parent>wing</parent><child>propeller</child>
      <axis><xyz>0 -1 0</xyz><dynamics><damping>0.002</damping></dynamics></axis>
    </joint>
    <joint name="flap_left_joint" type="revolute">
      <parent>wing</parent><child>flap_left</child>
      <pose>0 -0.04 0 0 0 0</pose>
      <axis>
        <xyz>1 0.330321014 0</xyz>
        <limit><lower>-0.524</lower><upper>0.524</upper></limit>
        <dynamics><damping>0.1</damping></dynamics>
      </axis>
    </joint>
    <joint name="flap_right_joint" type="revolute">
      <parent>wing</parent><child>flap_right</child>
      <pose>0 -0.04 0 0 0 0</pose>
      <axis>
        <xyz>1 -0.330321014 0</xyz>
        <limit><lower>-0.524</lower><upper>0.524</upper></limit>
        <dynamics><damping>0.1</damping></dynamics>
      </axis>
    </joint>

    <link name="imu_link">
      <inertial>
        <pose>0 0 0 0 0 0</pose><mass>0.15</mass>
        <inertia>
          <ixx>0.00002</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>0.00002</iyy><iyz>0</iyz><izz>0.00002</izz>
        </inertia>
      </inertial>
      <sensor name="imu_sensor" type="imu">
        <gz_frame_id>imu_link</gz_frame_id>
        <pose degrees="true">0 0 0 180 0 -90</pose>
        <always_on>1</always_on>
        <update_rate>1000.0</update_rate>
      </sensor>
    </link>
    <joint name="imu_joint" type="revolute">
      <child>imu_link</child><parent>wing</parent>
      <axis>
        <xyz>0 0 1</xyz>
        <limit><lower>0</lower><upper>0</upper><effort>0</effort><velocity>0</velocity></limit>
        <dynamics><damping>1.0</damping></dynamics>
      </axis>
    </joint>
{cam_block}
    <plugin filename="gz-sim-joint-state-publisher-system" name="gz::sim::systems::JointStatePublisher"/>
    <!-- wing -->
    <plugin filename="gz-sim-lift-drag-system" name="gz::sim::systems::LiftDrag">
      <a0>0.13</a0><cla>3.7</cla><cda>0.06417112299</cda><cma>0.0</cma>
      <alpha_stall>0.3391428111</alpha_stall><cla_stall>-3.85</cla_stall><cda_stall>-0.9233984055</cda_stall><cma_stall>0.0</cma_stall>
      <cp>0 -0.1 0</cp><area>0.50</area><air_density>1.2041</air_density>
      <forward>0 -1 0</forward><upward>0 0 1</upward><link_name>wing</link_name>
    </plugin>
    <!-- left_wing -->
    <plugin filename="gz-sim-lift-drag-system" name="gz::sim::systems::LiftDrag">
      <a0>0.15</a0><cla>6.8</cla><cda>0.06417112299</cda><cma>0.0</cma>
      <alpha_stall>0.6391428111</alpha_stall><cla_stall>-3.85</cla_stall><cda_stall>-0.9233984055</cda_stall><cma_stall>0.0</cma_stall>
      <cp>0.7 0.20 0</cp><area>0.10</area><air_density>1.2041</air_density>
      <forward>0 -1 0</forward><upward>0 0 1</upward><link_name>wing</link_name>
      <control_joint_name>flap_left_joint</control_joint_name><control_joint_rad_to_cl>-5.0</control_joint_rad_to_cl>
    </plugin>
    <!-- right_wing -->
    <plugin filename="gz-sim-lift-drag-system" name="gz::sim::systems::LiftDrag">
      <a0>0.15</a0><cla>6.8</cla><cda>0.06417112299</cda><cma>0.0</cma>
      <alpha_stall>0.6391428111</alpha_stall><cla_stall>-3.85</cla_stall><cda_stall>-0.9233984055</cda_stall><cma_stall>0.0</cma_stall>
      <cp>-0.7 0.20 0</cp><area>0.10</area><air_density>1.2041</air_density>
      <forward>0 -1 0</forward><upward>0 0 1</upward><link_name>wing</link_name>
      <control_joint_name>flap_right_joint</control_joint_name><control_joint_rad_to_cl>-5.0</control_joint_rad_to_cl>
    </plugin>
    <!-- left_rudder -->
    <plugin filename="gz-sim-lift-drag-system" name="gz::sim::systems::LiftDrag">
      <a0>0.0</a0><cla>4.752798721</cla><cda>0.6417112299</cda><cma>0.0</cma>
      <alpha_stall>0.3391428111</alpha_stall><cla_stall>-3.85</cla_stall><cda_stall>-0.9233984055</cda_stall><cma_stall>0.0</cma_stall>
      <cp>-0.76 0.30 0.025</cp><area>0.12</area><air_density>1.2041</air_density>
      <forward>0 -1 0</forward><upward>1 0 0</upward><link_name>wing</link_name>
    </plugin>
    <!-- right_rudder -->
    <plugin filename="gz-sim-lift-drag-system" name="gz::sim::systems::LiftDrag">
      <a0>0.0</a0><cla>4.752798721</cla><cda>0.6417112299</cda><cma>0.0</cma>
      <alpha_stall>0.3391428111</alpha_stall><cla_stall>-3.85</cla_stall><cda_stall>-0.9233984055</cda_stall><cma_stall>0.0</cma_stall>
      <cp>0.76 0.30 0.025</cp><area>0.12</area><air_density>1.2041</air_density>
      <forward>0 -1 0</forward><upward>1 0 0</upward><link_name>wing</link_name>
    </plugin>
    <!-- propeller_blade_1 -->
    <plugin filename="gz-sim-lift-drag-system" name="gz::sim::systems::LiftDrag">
      <a0>0.30</a0><alpha_stall>1.4</alpha_stall><cla>4.2500</cla><cda>0.10</cda><cma>0.0</cma>
      <cla_stall>-0.025</cla_stall><cda_stall>0.0</cda_stall><cma_stall>0.0</cma_stall>
      <area>0.02</area><air_density>1.2041</air_density>
      <cp>0 0 0.074205</cp><forward>-1 0 0</forward><upward>0 -1 0</upward><link_name>propeller</link_name>
    </plugin>
    <!-- propeller_blade_2 -->
    <plugin filename="gz-sim-lift-drag-system" name="gz::sim::systems::LiftDrag">
      <a0>0.30</a0><alpha_stall>1.4</alpha_stall><cla>4.2500</cla><cda>0.10</cda><cma>0.0</cma>
      <cla_stall>-0.025</cla_stall><cda_stall>0.0</cda_stall><cma_stall>0.0</cma_stall>
      <area>0.02</area><air_density>1.2041</air_density>
      <cp>0 0 -0.074205</cp><forward>1 0 0</forward><upward>0 -1 0</upward><link_name>propeller</link_name>
    </plugin>

    <plugin filename="gz-sim-apply-joint-force-system" name="gz::sim::systems::ApplyJointForce">
      <joint_name>propeller_joint</joint_name>
    </plugin>
    <plugin filename="gz-sim-apply-joint-force-system" name="gz::sim::systems::ApplyJointForce">
      <joint_name>flap_left_joint</joint_name>
    </plugin>
    <plugin filename="gz-sim-apply-joint-force-system" name="gz::sim::systems::ApplyJointForce">
      <joint_name>flap_right_joint</joint_name>
    </plugin>

    <plugin name="ArduPilotPlugin" filename="ArduPilotPlugin">
      <fdm_addr>127.0.0.1</fdm_addr>
      <fdm_port_in>{spec.fdm_port_in}</fdm_port_in>
      <connectionTimeoutMaxCount>5</connectionTimeoutMaxCount>
      <lock_step>0</lock_step>
      <no_time_sync>1</no_time_sync>
      <modelXYZToAirplaneXForwardZDown degrees="true">0 0 0 180 0 -90</modelXYZToAirplaneXForwardZDown>
      <gazeboXYZToNED degrees="true">0 0 0 180 0 90</gazeboXYZToNED>
      <imuName>imu_link::imu_sensor</imuName>

      <control channel="2">
        <jointName>propeller_joint</jointName>
        <useForce>1</useForce><multiplier>838</multiplier><offset>0</offset>
        <servo_min>1100</servo_min><servo_max>1900</servo_max><type>VELOCITY</type>
        <p_gain>0.20</p_gain><i_gain>0</i_gain><d_gain>0</d_gain>
        <i_max>0</i_max><i_min>0</i_min><cmd_max>2.5</cmd_max><cmd_min>0.0</cmd_min>
      </control>
      <control channel="0">
        <jointName>flap_left_joint</jointName>
        <useForce>1</useForce><multiplier>-1.048</multiplier><offset>-0.5</offset>
        <servo_min>1100</servo_min><servo_max>1900</servo_max><type>POSITION</type>
        <p_gain>10.0</p_gain><i_gain>0</i_gain><d_gain>0</d_gain>
        <i_max>0</i_max><i_min>0</i_min><cmd_max>2.5</cmd_max><cmd_min>-2.5</cmd_min>
      </control>
      <control channel="1">
        <jointName>flap_right_joint</jointName>
        <useForce>1</useForce><multiplier>-1.048</multiplier><offset>-0.5</offset>
        <servo_min>1100</servo_min><servo_max>1900</servo_max><type>POSITION</type>
        <p_gain>10.0</p_gain><i_gain>0</i_gain><d_gain>0</d_gain>
        <i_max>0</i_max><i_min>0</i_min><cmd_max>2.5</cmd_max><cmd_min>-2.5</cmd_min>
      </control>
    </plugin>
  </model>
</sdf>
"""


def main() -> None:
    models_root = Path(__file__).resolve().parents[1] / "models"
    for spec in PLANE_SPECS:
        mdir = models_root / spec.model_name
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "model.config").write_text(_build_model_config(spec), encoding="utf-8", newline="\n")
        (mdir / "model.sdf").write_text(_build_model_sdf(spec), encoding="utf-8", newline="\n")
        print(f"Generated {mdir}")


if __name__ == "__main__":
    main()
