# from nav_msgs.msg import OccupancyGrid
import numpy as np
import math
import time

PI = math.pi

class FigureOutDiff:
    def __init__(self, n_agents=2, logger=None):
        self.start_time = time.time()
        self.n = n_agents
        self.theta = [0.0] * self.n
        self.xd = [0.0] * self.n
        self.yd = [0.0] * self.n
        self.diff_updated = False
        # self.diff_updated = True    # 일단 무조건 합쳐지게 True로
        self.logger = logger


    def figure_out_diff(self, maps, scans):
        start_time = time.time()  # 시간 측정
        self.scan_data = {k: {'r': [], 'theta': [], 'index': []} for k in range(self.n)}
        self.matched_transforms = []

        for k in range(self.n):
            clusters = self.scan_filter(scans[k])  # scan 데이터 가져오기
            for cluster in clusters:
                for (i, r) in cluster:
                    theta = scans[k].angle_min + i * scans[k].angle_increment
                    self.scan_data[k]['r'].append(r)
                    self.scan_data[k]['theta'].append(theta)
                    self.scan_data[k]['index'].append(i)

        r0s, th0s = self.scan_data[0]['r'], self.scan_data[0]['theta']          
        r1s, th1s = self.scan_data[1]['r'], self.scan_data[1]['theta']

        self.logger.info(f"r0s: {[f'{x:.3f}' for x in r0s]}")
        self.logger.info(f"th0s: {[f'{x:.3f}' for x in th0s]}")
        self.logger.info(f"r1s: {[f'{x:.3f}' for x in r1s]}")
        self.logger.info(f"th1s: {[f'{x:.3f}' for x in th1s]}")

        r_match_threshold = 0.05  

        for i0, (r0, th0) in enumerate(zip(r0s, th0s)):                #  두 스캔 값 비교
            for i1, (r1, th1) in enumerate(zip(r1s, th1s)):
                if abs(r0 - r1) < r_match_threshold:
                    # 3. 각도차, x/y변환 계산
                    delta_theta = th1 - th0 - PI
                    delta_theta = round((delta_theta + PI) % (2 * PI) - PI, 2)
                    # r, theta를 x, y로 변환
                    x0, y0 = r0 * np.cos(th0), r0 * np.sin(th0)
                    x1, y1 = r1 * np.cos(th1), r1 * np.sin(th1)
                    self.matched_transforms.append((-x1, -y1, delta_theta))

        best_score = -1
        best_xd, best_yd, best_theta = None, None, None
        map0, map1 = maps[0], maps[1]                                 # 맵 합쳐서 점수로 변환
        for (xd, yd, theta) in self.matched_transforms:
            score = self.merge_two_maps(map0, map1, xd=xd, yd=yd, theta=theta)
            if score > best_score:
                best_score = score
                best_xd, best_yd, best_theta = xd, yd, theta

                                           
        self.theta[0] = 0.0                      #  결과 저장 및 반환
        self.xd[0] = 0.0
        self.yd[0] = 0.0
        self.theta[1] = best_theta if best_theta is not None else 0.0
        self.xd[1] = best_xd if best_xd is not None else 0.0
        self.yd[1] = best_yd if best_yd is not None else 0.0

        if best_score > 0:
            figuring_out_diff_time = time.time() - self.start_time
            self.logger.info(f"@@SUCCESS@@ score {best_score:.3f} figuring_out_diff_time {figuring_out_diff_time:.3f}s ")
            self.logger.info(f"theta: {self.theta}")
            self.logger.info(f"xd: {[f'{x:.2f}' for x in self.xd]}")
            self.logger.info(f"yd: {[f'{y:.2f}' for y in self.yd]}")
            self.diff_updated = True
        else:
            self.logger.warn("!!!FAIL!!!")
            self.diff_updated = False

        return self.theta, self.xd, self.yd



    def scan_filter(self, scan, jump_threshold=0.08, size_threshold=0.15, min_points=3):
        all_clusters = []
        current_cluster = []
        last_r = None
        RANGE_CORRECTION = 0.065

        def cluster_width(cluster):               # size_threshold 랑 비교, 각도 계산해서 거리에 따라 포인트 갯수 달라지는 문제 해결
            if len(cluster) < 2:
                return 0.0
            indices = [i for (i, r) in cluster]
            rs = [r for (i, r) in cluster]
            r_mean = np.mean(rs)
            i0, i1 = indices[0], indices[-1]
            theta0 = scan.angle_min + i0 * scan.angle_increment
            theta1 = scan.angle_min + i1 * scan.angle_increment
            delta_theta = abs(theta1 - theta0)
            return 2 * r_mean * np.sin(delta_theta / 2)

        for i, r in enumerate(scan.ranges):                                 # 하나의 군집 만들기
            if not np.isfinite(r) or r < scan.range_min or r > scan.range_max:
                if current_cluster:
                    all_clusters.append(current_cluster)
                    current_cluster = []
                last_r = None
                continue

            r_corr = round(r + RANGE_CORRECTION, 2)

            if r_corr >= 10.0:                # 10이상은 제외. range_max 문제
                if current_cluster:
                    all_clusters.append(current_cluster)
                    current_cluster = []
                last_r = None
                continue

            if last_r is not None and abs(r_corr - last_r) > jump_threshold:
                if current_cluster:
                    all_clusters.append(current_cluster)
                current_cluster = []
            current_cluster.append((i, r_corr))
            last_r = r_corr

        if current_cluster:
            all_clusters.append(current_cluster)
        

        clustering_time = time.time() - self.start_time
        self.logger.info(f"clustering_time {clustering_time:.3f}s ")
        self.logger.info(f"[DEBUG] all_clusters 개수: {len(all_clusters)}")
        self.logger.info(f"[DEBUG] all_clusters 각 크기: {[len(c) for c in all_clusters]}")


        if len(all_clusters) > 1:                     # -180, +180 에서의 군집 하나로 만들기
            first = all_clusters[0]
            last = all_clusters[-1]
            if abs(first[0][1] - last[-1][1]) < jump_threshold:
                merged = last + first
                all_clusters = all_clusters[1:-1]
                all_clusters.append(merged)

        # 크기 크면 없애기
        filtered_clusters = [c for c in all_clusters if cluster_width(c) < size_threshold and len(c) >= min_points]

        # 중심 근처 값만 남기기
        final_clusters = []
        for cluster in filtered_clusters:
            n = len(cluster)
            center_idx = n // 2
            if n % 2 == 1:
                sel_indices = [center_idx - 1, center_idx, center_idx + 1] if n >= 3 else list(range(n))
            else:
                if n >= 4:
                    sel_indices = [center_idx - 2, center_idx - 1, center_idx, center_idx + 1]
                else:
                    sel_indices = list(range(n))
            sel_indices = [i for i in sel_indices if 0 <= i < n]
            selected = [cluster[i] for i in sel_indices]
            final_clusters.append(selected)

        self.logger.info(f"[DEBUG] final_clusters 개수: {len(final_clusters)}")
        self.logger.info(f"[DEBUG] final_clusters 각 크기: {[len(c) for c in final_clusters]}")

        return final_clusters
    

    def merge_two_maps(self, map0, map1, xd=0.0, yd=0.0, theta=0.0):
        import numpy as np  

        min_x = min(map0.info.origin.position.x,
                    map1.info.origin.position.x * np.cos(theta) - map1.info.origin.position.y * np.sin(theta) + xd)
        min_y = min(map0.info.origin.position.y,
                    map1.info.origin.position.x * np.sin(theta) + map1.info.origin.position.y * np.cos(theta) + yd)
        max_x = max(map0.info.origin.position.x + map0.info.width * map0.info.resolution,
                    (map1.info.origin.position.x + map1.info.width * map1.info.resolution) * np.cos(theta) 
                    - (map1.info.origin.position.y + map1.info.height * map1.info.resolution) * np.sin(theta) + xd)
        max_y = max(map0.info.origin.position.y + map0.info.height * map0.info.resolution,
                    (map1.info.origin.position.x + map1.info.width * map1.info.resolution) * np.sin(theta) 
                    + (map1.info.origin.position.y + map1.info.height * map1.info.resolution) * np.cos(theta) + yd)

        res = min(map0.info.resolution, map1.info.resolution)
        width = int(np.ceil((max_x - min_x) / res))
        height = int(np.ceil((max_y - min_y) / res))
        merged_data = [-1] * (width * height)
        score = 0

        def overlay(map_msg, apply_transform=False):
            nonlocal score
            for y in range(map_msg.info.height):
                for x in range(map_msg.info.width):
                    i = x + y * map_msg.info.width
                    lx = x * map_msg.info.resolution
                    ly = y * map_msg.info.resolution
                    gx = map_msg.info.origin.position.x + lx
                    gy = map_msg.info.origin.position.y + ly

                    if apply_transform:
                        # map1의 회전(theta) → 이동(xd, yd) 적용 (theta 라디안)
                        gx_t = np.cos(theta) * gx - np.sin(theta) * gy + xd
                        gy_t = np.sin(theta) * gx + np.cos(theta) * gy + yd
                    else:
                        gx_t = gx
                        gy_t = gy

                    mx = int((gx_t - min_x) / res)
                    my = int((gy_t - min_y) / res)
                    if 0 <= mx < width and 0 <= my < height:
                        mi = mx + my * width
                        val = int(0.5 * map_msg.data[i])
                        if merged_data[mi] == -1:
                            merged_data[mi] = val
                        else:
                            merged_data[mi] += val
                        if merged_data[mi] > 50:
                            score += merged_data[mi]

        overlay(map0, apply_transform=False)   # map0은 그대로
        overlay(map1, apply_transform=True)    # map1만 회전+이동 적용

        # (원하면 OccupancyGrid로도 반환 가능)
        return score

