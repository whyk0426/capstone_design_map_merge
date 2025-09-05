import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
from sklearn.cluster import DBSCAN
import numpy as np
from capstone_design_interfaces.msg import Info, FrontierInfo, RobotInfo, Position
from std_msgs.msg import Float64MultiArray
from scipy.ndimage import binary_dilation
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
import time

class GoalPublisher(Node):
    def __init__(self):
        super().__init__('goal_publisher')
        self.subscriber = self.create_subscription(OccupancyGrid, '/merge_map', self.map_callback, 10)   
        self.odom_subscriber = self.create_subscription(Float64MultiArray, '/agent_odom', self.odom_callback, 10) 
        self.publisher = self.create_publisher(Info, '/information', 10)
        self.frontier_visualization_publisher = self.create_publisher(MarkerArray, '/frontier_markers', 10)

        self.n = 2
        self.odom_msg_ = [0.0] * self.n * 2  

        self.start_time = time.time()
        self.is_odom_arrived = False

    def map_callback(self, msg):

        centers = self.find_frontier_centers(msg)
        if not centers:
            total_exploring_time = time.time() - self.start_time

            self.get_logger().info(f"!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            self.get_logger().info(f"There's no existed frontiers: Exploring End time:{round(total_exploring_time, 2)}")

            

            self.frontier_visualizer([])
            return
        
        info_msg = Info()
        for (mx, my) in centers:
            frontier = FrontierInfo()
            frontier.position = Position(x=mx, y=my)
            info_msg.frontiers.append(frontier)

        for i in range(self.n):
            robot = RobotInfo()
            robot.position = Position(x=round(self.odom_msg_[2*i],2), y=round(self.odom_msg_[2*i+1],2))
            info_msg.robots.append(robot)


        self.publisher.publish(info_msg)   
        self.frontier_visualizer(centers, radius=0.3, line_width=0.03, frame_id='map', num_segments=36) 

        frontiers_ = [(f.position.x, f.position.y)for f in info_msg.frontiers]
        self.get_logger().info(f"Frontier centers: {frontiers_}, {len(info_msg.frontiers)}")

        return
    
    def odom_callback(self, msg):
        self.odom_msg_ = list(msg.data)
        self.is_odom_arrived = True

        
    def find_frontier_centers(self, map_data, obstacle_thresh=50, radius=20, dbscan_eps=2, min_samples=1):
        width = map_data.info.width
        height = map_data.info.height
        arr = np.array(map_data.data).reshape((height, width))

        # 1. 장애물 팽창
        obstacle_mask = arr > obstacle_thresh
        structure = np.ones((2*radius+1, 2*radius+1), dtype=bool)
        inflated_mask = binary_dilation(obstacle_mask, structure=structure)

        # 2. 정제
        processed = np.full_like(arr, -1)
        processed[inflated_mask] = 99
        processed[((arr >= 0) & (arr < 50)) & (~inflated_mask)] = 0

        # 3. 프론티어 마킹
        new_data = processed.copy()
        frontier_points = []
        for y in range(height):
            for x in range(width):
                if new_data[y, x] == 0:
                    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < width and 0 <= ny < height:
                            if new_data[ny, nx] == -1:
                                new_data[y, x] = 88
                                frontier_points.append((x, y))
                                break

        # 4. 프론티어 군집화 (DBSCAN)
        points = np.array(frontier_points)
        if len(points) == 0:
            return []  # 프론티어 없음

        dbscan = DBSCAN(eps=dbscan_eps, min_samples=min_samples)
        labels = dbscan.fit_predict(points)

        centers = []
        for label in set(labels):
            if label == -1:
                continue
            cluster_points = points[labels == label]
            centroid = np.mean(cluster_points, axis=0)  # (x, y)
            # 가장 중심에 가까운 셀 찾기
            dists = np.linalg.norm(cluster_points - centroid, axis=1)
            center_idx = np.argmin(dists)
            center_cell = cluster_points[center_idx]
            mx = round(map_data.info.origin.position.x + center_cell[0] * map_data.info.resolution, 2)
            my = round(map_data.info.origin.position.y + center_cell[1] * map_data.info.resolution, 2)
            centers.append((mx, my))

        return centers 
    
    def frontier_visualizer(self, centers, radius=0.3, line_width=0.03, frame_id='map', num_segments=36):
        ma = MarkerArray()

        # 기존 마커 지우기
        clear = Marker()
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)

        now = self.get_clock().now().to_msg()

        for idx, (mx, my) in enumerate(centers):
            m = Marker()
            m.header.frame_id = frame_id
            m.header.stamp = now
            m.ns = "frontiers"
            m.id = idx
            m.type = Marker.LINE_STRIP
            m.action = Marker.ADD

            m.scale.x = line_width

            m.color.r = 0.0
            m.color.g = 1.0
            m.color.b = 0.0
            m.color.a = 1.0

            z = 0.05  # 바닥에서 살짝 띄우기

            # 원 점들 계산
            points = []
            for i in range(num_segments + 1):  # +1 해서 원 닫기
                theta = 2.0 * np.pi * i / num_segments
                x = mx + radius * np.cos(theta)
                y = my + radius * np.sin(theta)
                points.append(Point(x=x, y=y, z=z))

            m.points = points
            ma.markers.append(m)

        self.frontier_visualization_publisher.publish(ma)



def main(args=None):
    rclpy.init(args=args)

    goal_publisher = GoalPublisher()
    rclpy.spin(goal_publisher)
    goal_publisher.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()