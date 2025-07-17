from nav_msgs.msg import OccupancyGrid
from sklearn.cluster import DBSCAN
import numpy as np
import math
import copy
import time

PI = math.pi

class FigureOutDiff:
    def __init__(self, n_agents=2, logger=None):
        self.start_time = time.time()
        self.n = n_agents
        self.theta = [0] * self.n
        self.xd = [0] * self.n
        self.yd = [0] * self.n
        self.diff_updated = False
        self.diff_updated = True    # 일단 무조건 합쳐지게 True로
        self.logger = logger

    def figure_out_diff(self, *maps): 
        # start_time = time.time()

        self.map_data = {k: {'r_diff': [], 'theta_diff': [], 'x_diff': [], 'y_diff': []} for k in range(self.n)}
        self.matched_data = {k: {'r_diff': [], 'theta_diff': [], 'x_diff': [], 'y_diff': [], 'base_theta_diff': []} for k in range(self.n)}
        map_copies = []

        for k in range(self.n):
            map_copy = self.cluster_map(copy.deepcopy(maps[k]))       
            map_copies.append(map_copy)

            robot_x = - map_copy.info.origin.position.x
            robot_y = - map_copy.info.origin.position.y

            filtered_data = [-1] * len(map_copy.data)

            for y in range(map_copy.info.height):
                for x in range(map_copy.info.width):
                    i = x + y * map_copy.info.width

                    x_diff = round(x * map_copy.info.resolution - robot_x, 2)
                    y_diff = round(y * map_copy.info.resolution - robot_y, 2)
                    theta_diff = round(math.atan2(y_diff, x_diff), 3)
                    r_diff = round(math.sqrt(x_diff**2 + y_diff**2), 3)

                    if map_copy.data[i] > 65: #65
                        filtered_data[i] = map_copy.data[i]
                        self.map_data[k]['r_diff'].append(r_diff)
                        self.map_data[k]['theta_diff'].append(theta_diff)
                        self.map_data[k]['x_diff'].append(x_diff)
                        self.map_data[k]['y_diff'].append(y_diff)

            self.logger.info(f"[DEBUG] map_data[{k}]['r_diff']: {self.map_data[k]['r_diff']}")
            # print(f"[DEBUG] map_data[{k}]['r_diff']: {self.map_data[k]['r_diff']}")
            map_copy.data = filtered_data

        self.theta[0] = 0
        self.xd[0] = 0
        self.yd[0] = 0

        # only comparing map 1 to map 0
        k = 1
        best_score = -1
        best_theta, best_xd, best_yd = None, None, None

        for i, r_parent in enumerate(self.map_data[0]['r_diff']):
            for j, r_child in enumerate(self.map_data[1]['r_diff']):
                if abs(r_parent - r_child) < 0.01:
                    self.matched_data[1]['r_diff'].append(r_child)
                    self.matched_data[1]['theta_diff'].append(-self.map_data[1]['theta_diff'][j])
                    self.matched_data[1]['x_diff'].append(self.map_data[0]['x_diff'][i])
                    self.matched_data[1]['y_diff'].append(self.map_data[0]['y_diff'][i])
                    self.matched_data[1]['base_theta_diff'].append(-self.map_data[0]['theta_diff'][i])

        for n in range(len(self.matched_data[1]['theta_diff'])):
            map0_rot = self.rotate_map(map_copies[0], self.matched_data[1]['base_theta_diff'][n])
            map1_rot = self.rotate_map(map_copies[1], self.matched_data[1]['theta_diff'][n])
            score = self.merge_two_maps(map0_rot, map1_rot)

            if score > 65  and score > best_score: #65
                best_score = score
                theta_1to0 = self.matched_data[1]['theta_diff'][n] - self.matched_data[1]['base_theta_diff'][n]
                best_theta = round(theta_1to0 - PI, 2) if theta_1to0 >= 0 else round(theta_1to0 + PI, 2)
                best_xd = self.matched_data[1]['x_diff'][n]
                best_yd = self.matched_data[1]['y_diff'][n]

        if best_score != -1:
            # elapsed = time.time() - start_time
            figuring_out_diff_time = time.time() - self.start_time
            self.theta[1] = best_theta
            self.xd[1] = best_xd
            self.yd[1] = best_yd
            self.logger.info(f"@@SUCCESS@@ score {best_score:.3f} figuring_out_diff_time {figuring_out_diff_time:.3f}s ")
            self.logger.info(f'theta: {self.theta}')
            self.logger.info(f'   xd: {self.xd}')
            self.logger.info(f'   yd: {self.yd}')
            self.diff_updated = True
        else:
            self.logger.warn('!!!FAIL!!!')
            self.diff_updated = False

        return self.theta, self.xd, self.yd

    def cluster_map(self, map_data):
        points = []
        width = map_data.info.width
        height = map_data.info.height
        eps = 40 * map_data.info.resolution  #20
        # self.logger.info(f'eps: {eps}')
 
        for y in range(height):
            for x in range(width):
                i = y * width + x
                if map_data.data[i] >= 50: #65
                    points.append((x, y))

        points = np.array(points)
        if len(points) == 0:
            map_data.data = [-1] * (width * height)
            self.logger.info(f"[DEBUG] clustering fail")
            return map_data

        dbscan = DBSCAN(eps=eps, min_samples=1)
        labels = dbscan.fit_predict(points)
        cluster_sizes = {label: (labels == label).sum() for label in set(labels) if label != -1}

        num_clusters = len(cluster_sizes)
        clustering_time = time.time() - self.start_time
        self.logger.info(f"[DEBUG] DBSCAN found {num_clusters} clustering_time {clustering_time:.3f}s")

        for (x, y), label in zip(points, labels):
            if label in cluster_sizes and cluster_sizes[label] > 5:
                i = y * width + x
                map_data.data[i] = -1

        all_indices = {y * width + x for x, y in points}
        for i in range(width * height):
            if i not in all_indices:
                map_data.data[i] = -1

        return map_data

    def rotate_map(self, map_data, angle, new_resolution=None):
        robot_x = -map_data.info.origin.position.x
        robot_y = -map_data.info.origin.position.y
        height, width = map_data.info.height, map_data.info.width
        old_resolution = map_data.info.resolution

        if new_resolution is None:
            new_resolution = 0.5 * old_resolution

        scale = old_resolution / new_resolution
        new_h = int(height * scale)
        new_w = int(width * scale)
        rotated_data = [-1] * (new_h * new_w)

        cos_th = math.cos(-angle)
        sin_th = math.sin(-angle)

        for i in range(new_h):
            for j in range(new_w):
                rx = j * new_resolution
                ry = i * new_resolution
                ox = cos_th * (rx - robot_x) - sin_th * (ry - robot_y) + robot_x
                oy = sin_th * (rx - robot_x) + cos_th * (ry - robot_y) + robot_y
                oj = int(ox / old_resolution)
                oi = int(oy / old_resolution)
                if 0 <= oi < height and 0 <= oj < width:
                    rotated_data[i * new_w + j] = map_data.data[oi * width + oj]

        rotated_map = copy.deepcopy(map_data)
        rotated_map.info.width = new_w
        rotated_map.info.height = new_h
        rotated_map.info.resolution = new_resolution
        rotated_map.data = rotated_data
        return rotated_map

    def merge_two_maps(self, map0, map1):
        min_x = min(map0.info.origin.position.x, map1.info.origin.position.x)
        min_y = min(map0.info.origin.position.y, map1.info.origin.position.y)
        max_x = max(map0.info.origin.position.x + map0.info.width * map0.info.resolution,
                    map1.info.origin.position.x + map1.info.width * map1.info.resolution)
        max_y = max(map0.info.origin.position.y + map0.info.height * map0.info.resolution,
                    map1.info.origin.position.y + map1.info.height * map1.info.resolution)

        res = min(map0.info.resolution, map1.info.resolution)
        width = int(np.ceil((max_x - min_x) / res))
        height = int(np.ceil((max_y - min_y) / res))
        merged_data = [-1] * (width * height)
        score = 0

        def overlay(map_msg):
            nonlocal score
            for y in range(map_msg.info.height):
                for x in range(map_msg.info.width):
                    i = x + y * map_msg.info.width
                    gx = map_msg.info.origin.position.x + x * map_msg.info.resolution
                    gy = map_msg.info.origin.position.y + y * map_msg.info.resolution
                    mx = int((gx - min_x) / res)
                    my = int((gy - min_y) / res)
                    mi = mx + my * width
                    val = int(0.5 * map_msg.data[i])
                    if merged_data[mi] == -1:
                        merged_data[mi] = val
                    else:
                        merged_data[mi] += val
                    if merged_data[mi] > 60:
                        score += merged_data[mi]

        overlay(map0)
        overlay(map1)
        return score
