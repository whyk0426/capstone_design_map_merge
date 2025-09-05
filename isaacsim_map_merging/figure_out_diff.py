# from nav_msgs.msg import OccupancyGrid
import numpy as np
import math
import time

PI = math.pi

class FigureOutDiff:
    def __init__(self, n_agents=2, logger=None):
        self.start_time = time.time()
        self.n = n_agents
        self.diff_updated = False
        # self.diff_updated = True    # 일단 무조건 합쳐지게 True로
        self.logger = logger


    def figure_out_diff(self, maps, scans, odoms):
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

        # self.logger.info(f"r0s: {[f'{x:.3f}' for x in r0s]}")
        # self.logger.info(f"th0s: {[f'{x:.3f}' for x in th0s]}")
        # self.logger.info(f"r1s: {[f'{x:.3f}' for x in r1s]}")
        # self.logger.info(f"th1s: {[f'{x:.3f}' for x in th1s]}")

        self.odom_data = {k: {'x': [], 'y': [], 'th': []} for k in range(self.n)}

        for k in range(self.n):
            x, y, th = self.odom_to_pose(odoms[k])
            self.odom_data[k]['x'] = x
            self.odom_data[k]['y'] = y
            self.odom_data[k]['th'] = th    
            
        # for k in range(self.n):
            # self.logger.info(f"odom[{k}]: x={self.odom_data[k]['x']:.3f}, y={self.odom_data[k]['y']:.3f}, th={self.odom_data[k]['th']:.3f}")

        r_match_threshold = 0.05  

        for i0, (r0, th0) in enumerate(zip(r0s, th0s)):                #  두 스캔 값 비교
            for i1, (r1, th1) in enumerate(zip(r1s, th1s)):
                if abs(r0 - r1) < r_match_threshold:
                    # 3. 각도차, x/y변환 계산
                    th0_ = th0 + self.odom_data[0]['th']
                    th1_ = th1 + self.odom_data[1]['th']
                    delta_theta = th1_ - th0_ - PI
                    delta_theta = round((delta_theta + PI) % (2 * PI) - PI, 2)
                    # r, theta를 x, y로 변환
                    x0, y0 = r0 * np.cos(th0), r0 * np.sin(th0)
                    delta_x, delta_y =  - r1 * np.cos(th1_) + self.odom_data[0]['x'] - self.odom_data[1]['x'], - r1 * np.sin(th1_) + self.odom_data[0]['y'] - self.odom_data[1]['y']
                    self.matched_transforms.append((delta_x, delta_y, delta_theta))

        # callback_time = time.time() - self.start_time
        # self.logger.info(f"callback_time {callback_time:.3f}s ")

        best_score = -1
        best_xd, best_yd, best_theta = None, None, None
        map0, map1 = maps[0], maps[1]                                 # 맵 합쳐서 점수로 변환
        for (xd, yd, theta) in self.matched_transforms:
            score = self.merge_two_maps(map0, map1, xd=xd, yd=yd, theta=theta)
            if score > best_score:
                best_score = score
                best_xd, best_yd, best_theta = xd, yd, theta

        theta = [0.0] * self.n
        xd = [0.0] * self.n
        yd = [0.0] * self.n
        theta[1] = best_theta if best_theta is not None else 0.0
        xd[1] = best_xd if best_xd is not None else 0.0
        yd[1] = best_yd if best_yd is not None else 0.0

        if best_score > 100:
            figuring_out_diff_time = time.time() - self.start_time
            self.logger.info(f"@@SUCCESS@@ score {best_score:.3f}{figuring_out_diff_time:.3f}s ")
            self.logger.info(f"theta: {theta}")
            self.logger.info(f"xd: {[f'{x:.2f}' for x in xd]}")
            self.logger.info(f"yd: {[f'{y:.2f}' for y in yd]}")
            self.diff_updated = True
        else:
            self.logger.warn("!!!FAIL!!!")
            self.diff_updated = False
            # self.logger.info(f"diff_updated: {self.diff_updated}")

        return theta, xd, yd
        # return self.theta, self.xd, self.yd

    def odom_to_pose(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation

        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        theta = math.atan2(siny_cosp, cosy_cosp)
        return x, y, theta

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
        # self.logger.info(f"clustering_time {clustering_time:.3f}s ")
        # self.logger.info(f"[DEBUG] all_clusters 개수: {len(all_clusters)}")
        # self.logger.info(f"[DEBUG] all_clusters 각 크기: {[len(c) for c in all_clusters]}")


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

        # self.logger.info(f"[DEBUG] final_clusters 개수: {len(final_clusters)}")
        # self.logger.info(f"[DEBUG] final_clusters 각 크기: {[len(c) for c in final_clusters]}")

        return final_clusters
    

    def merge_two_maps(self, map0, map1, xd=0.0, yd=0.0, theta=0.0):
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




    def merge_two_maps(self, map0, map1, xd=0.0, yd=0.0, theta=0.0):
        # ==== 1) 출력 그리드 경계 ====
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
        width  = int(np.ceil((max_x - min_x) / res))
        height = int(np.ceil((max_y - min_y) / res))
        N = width * height

        # ==== 2) 한 맵을 출력 그리드로 투영 + 사전처리 ====
        def project_and_preprocess(map_msg, transform=False):
            h, w = map_msg.info.height, map_msg.info.width
            cell_res = map_msg.info.resolution

            xs = np.arange(w)
            ys = np.arange(h)
            xg, yg = np.meshgrid(xs, ys)

            gx = map_msg.info.origin.position.x + xg * cell_res
            gy = map_msg.info.origin.position.y + yg * cell_res

            if transform:
                c, s = np.cos(theta), np.sin(theta)
                gx_t = c * gx - s * gy + xd
                gy_t = s * gx + c * gy + yd
            else:
                gx_t, gy_t = gx, gy

            mx = np.floor((gx_t - min_x) / res).astype(np.int32)
            my = np.floor((gy_t - min_y) / res).astype(np.int32)
            in_bounds = (mx >= 0) & (mx < width) & (my >= 0) & (my < height)

            raw = np.asarray(map_msg.data, dtype=np.int16).reshape(h, w)

            # --- 사전처리 규칙: -1 유지, 0..49 -> 0, >=50 유지
            pre = np.where(raw < 0, -1, np.where(raw <= 49, 0, raw)).astype(np.int16)

            valid = in_bounds
            if not np.any(valid):
                # 아무 기여 없음
                return np.full(N, -1, dtype=np.int16), np.zeros(N, dtype=np.uint8), np.zeros(N, dtype=np.uint8)

            idx = (mx[valid] + my[valid] * width).ravel()
            vals = pre[valid].ravel()

            # 이 맵이 해당 셀에 기여했는지(알 수 없는 셀 기여 포함) 표시
            hit_unknown = (vals < 0)
            hit_known   = (vals >= 0)

            # 이 맵의 출력 값: 초기 -1에서 시작, 알려진 값은 "최댓값"으로 집계(중복 투영 시 보수적으로)
            out = np.full(N, -1, dtype=np.int16)
            if np.any(hit_known):
                np.maximum.at(out, idx[hit_known], vals[hit_known])  # known 값만 반영

            # 히트 마스크(집계용)
            hit_known_arr   = np.zeros(N, dtype=np.uint8)
            hit_unknown_arr = np.zeros(N, dtype=np.uint8)
            if np.any(hit_known):
                hit_known_arr[idx[hit_known]] = 1
            if np.any(hit_unknown):
                hit_unknown_arr[idx[hit_unknown]] = 1

            return out, hit_known_arr, hit_unknown_arr

        a0, k0, u0 = project_and_preprocess(map0, transform=False)
        a1, k1, u1 = project_and_preprocess(map1, transform=True)

        # ==== 3) 겹침 마스크 ====
        # 두 맵 모두 "알려진 값"을 가진 셀만 겹침으로 본다.
        overlap_known = (k0.astype(bool) & k1.astype(bool))

        # 두 맵 모두 unknown(-1)만 들어온 셀은 점수에 0으로 반영
        overlap_unknown = (u0.astype(bool) & u1.astype(bool))

        # ==== 4) 점수 계산 ====
        score = 0.0

        if np.any(overlap_known):
            v0 = a0[overlap_known].astype(np.float64)
            v1 = a1[overlap_known].astype(np.float64)
            avg = 0.5 * (v0 + v1)                  # 합쳐진 평균값
            score += np.sum(np.where(avg >= 50.0, avg, -avg), dtype=np.float64)

        # unknown 겹침은 0 더함(=아무 영향 없음). 필요시 명시적으로 더하지 않아도 됨.
        # if np.any(overlap_unknown): score += 0

        score = int(round(score))
        self.logger.info(f"score {score}")
        return score



        # def overlay(map_msg, apply_transform=False):
        #     h, w = map_msg.info.height, map_msg.info.width
        #     res = map_msg.info.resolution
        #     ox, oy = map_msg.info.origin.position.x, map_msg.info.origin.position.y

        #     xs = np.arange(w)
        #     ys = np.arange(h)
        #     x_grid, y_grid = np.meshgrid(xs, ys)
        #     lx = x_grid * res
        #     ly = y_grid * res
        #     gx = ox + lx
        #     gy = oy + ly

        #     if apply_transform:
        #         gx_t = np.cos(theta) * gx - np.sin(theta) * gy + xd
        #         gy_t = np.sin(theta) * gx + np.cos(theta) * gy + yd
        #     else:
        #         gx_t, gy_t = gx, gy

        #     mx = ((gx_t - min_x) / res).astype(int)
        #     my = ((gy_t - min_y) / res).astype(int)

        #     valid = (mx >= 0) & (mx < width) & (my >= 0) & (my < height)
        #     i_arr = x_grid + y_grid * w
        #     vals = np.array(map_msg.data, dtype=np.int16).reshape((h, w))
        #     vals = (0.5 * vals).astype(np.int16)

        #     # 벡터 연산으로 병합
        #     flat_mx = mx[valid].flatten()
        #     flat_my = my[valid].flatten()
        #     flat_vals = vals[valid].flatten()
        #     mi = flat_mx + flat_my * width
        #     for idx, v in zip(mi, flat_vals):
        #         if v < 0:
        #             continue
        #         if merged_data[idx] == -1:
        #             merged_data[idx] = v
        #         else:
        #             merged_data[idx] += v

        # overlay(map0, apply_transform=False)
        # overlay(map1, apply_transform=True)

        # # score만 벡터로 빠르게 계산
        # merged_np = np.array(merged_data, dtype=np.int16)
        # score = np.sum(merged_np[merged_np > 50]) if np.any(merged_np > 50) else 0
        
        # return score


