#!/usr/bin/env python3
import json
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class SprayControllerNode(Node):
    """Latency-aware targeted spraying controller for AgriBot AI."""

    def __init__(self):
        super().__init__('spray_controller_node')
        self.declare_parameter('rover_speed_mps', 0.9)
        self.declare_parameter('valve_delay_ms', 35.0)
        self.declare_parameter('nozzle_offset_m', 0.30)
        self.declare_parameter('dropout_timeout_s', 0.5)

        self.rover_speed = self.get_parameter('rover_speed_mps').value
        self.valve_delay_s = self.get_parameter('valve_delay_ms').value / 1000.0
        self.nozzle_offset_m = self.get_parameter('nozzle_offset_m').value
        self.dropout_timeout_s = self.get_parameter('dropout_timeout_s').value

        self.last_detection_time = time.monotonic()

        self.sub = self.create_subscription(
            String,
            '/agribot/weed_detections',
            self.detection_callback,
            10,
        )
        self.pub = self.create_publisher(String, '/agribot/nozzle_cmd', 10)
        self.watchdog = self.create_timer(0.1, self.watchdog_check)

        self.get_logger().info(
            f'SprayControllerNode ready (v={self.rover_speed} m/s, '
            f'valve_delay={self.valve_delay_s*1000:.0f} ms)'
        )

    def detection_callback(self, msg: String):
        self.last_detection_time = time.monotonic()
        try:
            det = json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().warning('Malformed detection JSON received')
            return

        inf_ms = float(det.get('inf_ms', 21.0))
        zone = str(det.get('zone', 'CENTER'))
        dist_ahead_m = float(det.get('dist_ahead_m', self.nozzle_offset_m))

        total_delay_s = (inf_ms / 1000.0) + self.valve_delay_s
        lead_comp_m = self.rover_speed * total_delay_s
        trigger_delay_s = max(0.0, (dist_ahead_m - lead_comp_m) / max(self.rover_speed, 0.05))

        cmd = {
            'state': 'SPRAY_ARMED',
            'zone': zone,
            'lead_comp_m': round(lead_comp_m, 4),
            'trigger_delay_ms': round(trigger_delay_s * 1000.0, 2),
        }
        out = String()
        out.data = json.dumps(cmd)
        self.pub.publish(out)

    def watchdog_check(self):
        elapsed = time.monotonic() - self.last_detection_time
        if elapsed > self.dropout_timeout_s:
            cmd = {'state': 'SENSOR_DROPOUT_OFF', 'zone': 'NONE', 'elapsed_s': round(elapsed, 2)}
            out = String()
            out.data = json.dumps(cmd)
            self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = SprayControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
