import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
import numpy as np
import math
import copy
from isaacsim_map_merging.figure_out_diff import FigureOutDiff
from isaacsim_map_merging.frontier_publisher import GoalPublisher
from std_msgs.msg import Float64MultiArray
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry


PI = math.pi

class MergeMapNode(Node):
    def __init__(self):
        super().__init__('merge_map_node')
        self.publisher = self.create_publisher(OccupancyGrid, 'merge_map', 10)  

        self.n = 2
        self.theta = [0.0] * self.n  #[0.0, 0.0] 
        self.xd = [0.0] * self.n     #[0.0, 1.0] 
        self.yd = [0.0] * self.n     #[0.0, -2.0] 

        # self.is_started = False

        self.offset_pub = self.create_publisher(Float64MultiArray, '/offset', 10)
        self.odom_pub = self.create_publisher(Float64MultiArray, '/agent_odom', 10)
        self.pub_offset_flag = False

        self.maps_list = [f"map{i}" for i in range(self.n)] 
        self.scan_list = [f"scan{i}" for i in range(self.n)] 
        self.odom_list = [f"odom{i}" for i in range(self.n)]

        for i in range(self.n):
            scan_topic_name = f'/{self.scan_list[i]}'
            setattr(self, f'scan_subscription_{i}', self.create_subscription(
                LaserScan, 
                scan_topic_name, 
                lambda msg, l=i: self.scan_callback(msg, l), 10))
            setattr(self, self.scan_list[i], None)

        for i in range(self.n):
            topic_name = f'/{self.maps_list[i]}'
            setattr(self, f'subscription_{i}', self.create_subscription(
                OccupancyGrid, 
                topic_name, 
                lambda msg, l=i: self.map_callback(msg, l), 10))
            setattr(self, self.maps_list[i], None)

        for i in range(self.n):
            odom_topic_name = f'/{self.odom_list[i]}'
            setattr(self, f'subscription_{i}', self.create_subscription(
                Odometry, 
                odom_topic_name, 
                lambda msg, l=i: self.odom_callback(msg, l), 10))
            setattr(self, self.odom_list[i], None)


        self.diff_solver = FigureOutDiff(n_agents=self.n, logger=self.get_logger())
        
    
    def map_callback(self, msg, map_id):
        setattr(self, self.maps_list[map_id], msg)
        if (all(getattr(self, self.maps_list[j]) is not None for j in range(self.n)if j != map_id)
            and all(getattr(self, self.scan_list[k]) is not None for k in range(self.n))):
            maps = [getattr(self, self.maps_list[k]) for k in range(self.n)]
            scans = [getattr(self, self.scan_list[k]) for k in range(self.n)]
            odoms = [getattr(self, self.odom_list[k]) for k in range(self.n)]
            # if not self.diff_solver.diff_updated:
            theta_, xd_, yd_ = self.diff_solver.figure_out_diff(maps, scans, odoms)
            # self.theta, self.xd, self.yd = theta_, xd_, yd_

            if self.diff_solver.diff_updated: # and any(t != 0.0 for t in theta_) and any(x != 0.0 for x in xd_) and any(y != 0.0 for y in yd_):
                # self.is_started = True
                self.theta, self.xd, self.yd = theta_, xd_, yd_
                self.get_logger().info(f"theta: {[f'{t:.2f}' for t in self.theta]}")
                self.get_logger().info(f"xd: {[f'{x:.2f}' for x in self.xd]}")
                self.get_logger().info(f"yd: {[f'{y:.2f}' for y in self.yd]}")
            else:
                self.get_logger().info("*****not updated*****")

            # if self.diff_solver.diff_updated:
            rotated_maps = [self.rotate_map(getattr(self, self.maps_list[k]), self.theta[k]) for k in range(self.n)]  
            merged_msg = self.merge_maps(*rotated_maps) 
            self.publisher.publish(merged_msg)  
            self.offset_callback()
    
    def offset_callback(self):
        if not self.pub_offset_flag:    ###flag 실제로 맵 합치는 것 까지 하면 diff_update랑 해서 수정해야
            msg = Float64MultiArray()
            msg.data = [-self.xd[0], -self.yd[0], -self.theta[0], -self.xd[1], -self.yd[1], -self.theta[1]]
            self.offset_pub.publish(msg)
            self.pub_offset_flag = True

    def scan_callback(self, msg, scan_id):
        setattr(self, self.scan_list[scan_id], msg)

    def odom_callback(self, msg, odom_id):
        setattr(self, self.odom_list[odom_id], msg)

        odom_msg = Float64MultiArray()
        data = []
        for i in range(self.n):
            odom_ = getattr(self, self.odom_list[i])
            if odom_ is None:
                return
            else:
            # elif self.pub_offset_flag:
                x_r = odom_.pose.pose.position.x
                y_r = odom_.pose.pose.position.y

                x = x_r * math.cos(self.theta[i]) - y_r * math.sin(self.theta[i]) + self.xd[i]
                y = x_r * math.sin(self.theta[i]) + y_r * math.cos(self.theta[i]) + self.yd[i]

                data.extend((x, y))

        odom_msg.data = data
        self.odom_pub.publish(odom_msg)


    def rotate_map(self, map_data, angle, new_resolution=None):
        robot_x = -map_data.info.origin.position.x
        robot_y = -map_data.info.origin.position.y
        height = map_data.info.height
        width = map_data.info.width
        old_resolution = map_data.info.resolution

        if new_resolution is None:
            new_resolution = 0.5 * old_resolution  

        scale_factor = old_resolution / new_resolution  
        new_height = int(height * scale_factor)  
        new_width = int(width * scale_factor)    

        rotated_map_data = [-1] * (new_height * new_width)

        cos_th = np.cos(-angle)
        sin_th = np.sin(-angle)

        for i in range(new_height):
            for j in range(new_width):
                rotated_x = j * new_resolution
                rotated_y = i * new_resolution

                orig_x = cos_th * (rotated_x - robot_x) - sin_th * (rotated_y - robot_y) + robot_x
                orig_y = sin_th * (rotated_x - robot_x) + cos_th * (rotated_y - robot_y) + robot_y

                orig_j = int(np.floor(orig_x / old_resolution))
                orig_i = int(np.floor(orig_y / old_resolution))

                if 0 <= orig_i < height and 0 <= orig_j < width:
                    rotated_index = i * new_width + j
                    orig_index = orig_i * width + orig_j
                    rotated_map_data[rotated_index] = map_data.data[orig_index]
 
        rotated_map_msg = OccupancyGrid()
        rotated_map_msg.header = map_data.header
        rotated_map_msg.info = copy.deepcopy(map_data.info)
        rotated_map_msg.info.resolution = new_resolution  
        rotated_map_msg.info.width = new_width
        rotated_map_msg.info.height = new_height
        rotated_map_msg.data = rotated_map_data

        return rotated_map_msg   
    

    def merge_maps(self, *maps):
        merged_map = OccupancyGrid()
        merged_map.header = maps[0].header  
        merged_map.header.frame_id = 'map'

        min_x = min(map.info.origin.position.x + self.xd[i] for i, map in enumerate(maps))
        min_y = min(map.info.origin.position.y + self.yd[i] for i, map in enumerate(maps))

        max_x = max(map.info.origin.position.x + (map.info.width * map.info.resolution) + self.xd[i] for i, map in enumerate(maps))
        max_y = max(map.info.origin.position.y + (map.info.height * map.info.resolution) + self.yd[i] for i, map in enumerate(maps)) 

        merged_map.info.origin.position.x = min_x
        merged_map.info.origin.position.y = min_y
        merged_map.info.resolution = min(map.info.resolution for map in maps)
        merged_map.info.width = int(np.ceil((max_x - min_x) / merged_map.info.resolution))
        merged_map.info.height = int(np.ceil((max_y - min_y) / merged_map.info.resolution))

        merged_map.data = [-1] * (merged_map.info.width * merged_map.info.height)

        for k in range(len(maps)):
            for y in range(maps[k].info.height):
                for x in range(maps[k].info.width):
                    i = x + y * maps[k].info.width
                    merged_x = int(np.floor((maps[k].info.origin.position.x + self.xd[k] + x * maps[k].info.resolution - min_x) / merged_map.info.resolution))
                    merged_y = int(np.floor((maps[k].info.origin.position.y + self.yd[k] + y * maps[k].info.resolution - min_y) / merged_map.info.resolution))
                    merged_i = merged_x + merged_y * merged_map.info.width
                    value = maps[k].data[i]
                    if value == -1:
                        continue  # -1이면 아예 추가 안함
                    if merged_map.data[merged_i] == -1:
                        # ratio[merged_i] = 1
                        merged_map.data[merged_i] = maps[k].data[i]
                    elif merged_map.data[merged_i] <= 50:
                        merged_map.data[merged_i] = min(merged_map.data[merged_i], maps[k].data[i])
                    else:
                        if maps[k].data[i] <= 50:
                            merged_map.data[merged_i] = maps[k].data[i]
                        merged_map.data[merged_i] = max(merged_map.data[merged_i], maps[k].data[i])
                    # else: 
                    #     ratio[merged_i] += 1  
                    #     merged_map.data[merged_i] = int(((ratio[merged_i] - 1) / ratio[merged_i]) * merged_map.data[merged_i] 
                    #                                     + (1 / ratio[merged_i]) * maps[k].data[i])  

        return merged_map


def main(args=None):
    rclpy.init(args=args)
    merge_map_node = MergeMapNode()
    rclpy.spin(merge_map_node)
    merge_map_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()