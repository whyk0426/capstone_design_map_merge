import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, TransformStamped
from tf2_ros import Buffer, TransformListener
from nav_msgs.msg import OccupancyGrid
from sklearn.cluster import DBSCAN
import numpy as np
import math
from std_msgs.msg import Float64MultiArray
from scipy.ndimage import binary_dilation

class GoalPublisher(Node):
    def __init__(self):
        super().__init__('goal_publisher')

        self.declare_parameter('robot_frame', 'base_link')
        self.robot_frame = self.get_parameter('robot_frame').get_parameter_value().string_value

        self.robot_x = 0.0
        self.robot_y = 0.0
        self.goal_x = 0.0
        self.goal_y = 0.0
        self.initialized_flag = False

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer,self)
        self.create_timer(0.1 ,self.robot_state_update)
        self.initial_goal_sub = self.create_subscription(Float64MultiArray, '/initial_goal', self.initial_goal_callback, 10) #innital goal callback
        self.subscriber = self.create_subscription(OccupancyGrid, '/merge_map', self.map_callback, 10)   
        self.publisher = self.create_publisher(PoseStamped, 'goal_position', 10)
        # self.Lima_publisher = self.create_publisher(PoseStamped, '/Lima/goal_position', 10)
        # self.Alpha_publisher = self.create_publisher(PoseStamped, '/Alpha/goal_position', 10)

    def initial_goal_callback(self, msg):
        if self.robot_frame == "Lima_base_link":
            self.goal_x = msg.data[0]
            self.goal_y = msg.data[1]
        elif self.robot_frame == "Alpha_base_link":
            self.goal_x = msg.data[2]
            self.goal_y = msg.data[3]
        self.initialized_flag = True

    def map_callback(self, msg):
        if self.initialized_flag == True:
            error_x = self.goal_x - self.robot_x
            error_y = self.goal_y - self.robot_y

            # self.get_logger().warn(f"x:{self.robot_x}, y:{self.robot_y}")
            if (math.sqrt(error_x * error_x + error_y * error_y)<0.5):
                frontiers = self.find_frontiers(msg, 50, 5)

                width = frontiers.info.width
                height = frontiers.info.height
                resolution = frontiers.info.resolution
                origin_x = frontiers.info.origin.position.x
                origin_y = frontiers.info.origin.position.y

                min_dist = float('inf')
                best_goal = None
                
                for y in range(height):
                    for x in range(width):
                        index = y * width + x
                        if frontiers.data[index] == 88:
                            wx = x * resolution + origin_x
                            wy = y * resolution + origin_y
                            dist = math.hypot(self.robot_x - wx, self.robot_y - wy)
                            if dist < min_dist:
                                min_dist = dist
                                best_goal = (wx, wy)
                
                if best_goal is None:
                    self.get_logger().info("Exploring End")
                    return

                self.goal_x = best_goal[0]
                self.goal_y = best_goal[1]

                goal_msg = PoseStamped()
                goal_msg.header.frame_id = 'map'
                goal_msg.header.stamp = self.get_clock().now().to_msg()
                goal_msg.pose.position.x = best_goal[0]
                goal_msg.pose.position.y = best_goal[1]
                goal_msg.pose.position.z = 0.0
                goal_msg.pose.orientation.w = 1.0
                
                self.get_logger().info(f'@@@@@@@@@@@@@@@@@@@@@@@@@@')
                self.get_logger().info(f'goal_position: {goal_msg.pose.position.x:.2f},{goal_msg.pose.position.y:.2f}')
            
                self.publisher.publish(goal_msg)

            return
        


    def robot_state_update(self):
        try:
            trans: TransformStamped = self.tf_buffer.lookup_transform(
                'map',  # target frame (merge_map 좌표계)
                self.robot_frame,  # source frame (로봇 기준)
                rclpy.time.Time()
            )

            self.robot_x = trans.transform.translation.x
            self.robot_y = trans.transform.translation.y

        except Exception as e:
            self.get_logger().warn(f"TF lookup failed: {e}")


    from scipy.ndimage import binary_dilation

    def find_frontiers(self, map_data, obstacle_thresh=50, radius=5):
        width = map_data.info.width
        height = map_data.info.height
        arr = np.array(map_data.data).reshape((height, width))
        
        # 1. 장애물 팽창
        obstacle_mask = arr > obstacle_thresh
        structure = np.ones((2*radius+1, 2*radius+1), dtype=bool)
        inflated_mask = binary_dilation(obstacle_mask, structure=structure)
        
        # 2. 3종류 값으로 정제 (-1로 초기화)
        processed = np.full_like(arr, -1)
        processed[inflated_mask] = 99         # 장애물
        processed[((arr >= 0) & (arr < 50)) & (~inflated_mask)] = 0
        # -1(미탐색)은 이미 디폴트
        
        # 3. 프론티어(90) 마킹
        new_data = processed.copy()
        for y in range(height):
            for x in range(width):
                if new_data[y, x] == 0:
                    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < width and 0 <= ny < height:
                            if new_data[ny, nx] == -1:
                                new_data[y, x] = 88
                                break  # 한 군데라도 -1 이면 프론티어(90)
        map_data.data = new_data.flatten().tolist()
        return map_data



def main(args=None):
    rclpy.init(args=args)

    goal_publisher = GoalPublisher()
    rclpy.spin(goal_publisher)
    goal_publisher.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()