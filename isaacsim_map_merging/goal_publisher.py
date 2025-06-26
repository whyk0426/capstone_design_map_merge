import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
import math

class GoalPublisher(Node):
    def __init__(self):
        self.count = 0
        super().__init__('goal_publisher')
        self.subscriber = self.create_subscription(PoseStamped, '/goal_pose', self.pose_callback, 10)
        self.Lima_publisher = self.create_publisher(PoseStamped, '/Lima/goal_position', 10)
        self.Alpha_publisher = self.create_publisher(PoseStamped, '/Alpha/goal_position', 10)


    def pose_callback(self, msg):
        self.get_logger().info(f'goal_position: {msg.pose.position}')

        if (self.count == 0):
            self.Lima_publisher.publish(msg)
        else:
            self.Alpha_publisher.publish(msg)
        self.count = (self.count + 1) % 2

        

def main(args=None):
    rclpy.init(args=args)

    goal_publisher = GoalPublisher()
    rclpy.spin(goal_publisher)
    goal_publisher.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()