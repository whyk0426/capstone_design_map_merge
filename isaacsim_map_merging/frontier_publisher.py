import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
from sklearn.cluster import DBSCAN
import numpy as np
import math
from std_msgs.msg import Float64MultiArray
from scipy.ndimage import binary_dilation

class GoalPublisher(Node):
    def __init__(self):
        super().__init__('goal_publisher')
        self.subscriber = self.create_subscription(OccupancyGrid, '/merge_map', self.map_callback, 10)   
        self.publisher = self.create_publisher(Float64MultiArray, '/frontiers', 10)


    def map_callback(self, msg):

        centers = self.find_frontier_centers(msg)
        if not centers:
            self.get_logger().info(f"!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            self.get_logger().info(f"There's no existed frontiers: Exploring End")
            return
        
        flat_list = []
        for (mx, my) in centers:
            flat_list.append(mx)
            flat_list.append(my)

        array_msg = Float64MultiArray()
        array_msg.data = flat_list
        self.publisher.publish(array_msg)    

        self.get_logger().info(f"Frontier centers: {flat_list}, {len(flat_list)//2}")

        return
        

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


def main(args=None):
    rclpy.init(args=args)

    goal_publisher = GoalPublisher()
    rclpy.spin(goal_publisher)
    goal_publisher.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()