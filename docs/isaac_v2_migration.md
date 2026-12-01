# Đưa CyberDuck V2 vào Isaac Sim / Isaac Lab

## Trạng thái sẵn sàng hiện tại

Dự án đã có đầy đủ tài sản và mã nguồn khung để đưa CyberDuck V2 sang huấn luyện trên GPU bằng Isaac Lab theo đúng hợp đồng 37D/48D mới nhất:

- **URDF chuẩn Isaac floating-base:** `src/robot/cyberduck_v2_isaac.urdf` đã bỏ `<link name="world" />`, bỏ `<joint type="floating">` và giữ gốc `trunk_base` với 11 links, 8 khớp revolute và 2 khớp fixed ở bàn chân (`left_foot_fixed`, `right_foot_fixed`).
- **Tích hợp Isaac Lab DirectRLEnv:** `src/sim/isaac/` gồm `contract.py` (toán học PyTorch thuần đã đối soát trực tiếp với runner MuJoCo), `robot_cfg.py`, `direct_env.py` (`CyberDuckV2Env` / `CyberDuckV2EnvCfg`), và `checkpoint_bridge.py` (chuyển đổi checkpoint RSL-RL / Isaac Lab về đúng schema V2 để xuất ONNX và C-header ESP32-S3).
- **Script huấn luyện & kiểm định:** `src/tools/train/train_isaac.py` hỗ trợ kiểm tra asset offline (`--verify-asset`), chuyển checkpoint RSL-RL (`--convert-rsl-rl`), và chạy Asymmetric PPO trên GPU khi có `isaaclab`.

Máy phát triển hiện tại chạy PyTorch bản CPU (`cuda: False`) và chưa cài `isaaclab`, `isaacsim` hay WSL, nên chưa có bước xuất `.usd` hay chạy kiểm chứng chéo solver PhysX trên GPU thực tế.

> **Lưu ý về khối lượng CAD đang sửa dở:** Bộ MJCF/URDF chuẩn trong `src/robot/` đang đồng bộ theo bản CAD ngày 25/11 (`1.262628 kg`, 60% infill). Nếu sau này chốt các thay đổi CAD mới trong `src/cad/` (hiện `artifacts/cad/verification.json` ghi nhận cấu hình `rpi5` nặng `1.425 kg` ở 68% infill và `release_ready: false`), hãy xuất lại inertial qua `src/tools/cad/export_mjcf_inertials.py`, cập nhật `src/robot/cyberduck_v2.xml` rồi chạy lại bộ sinh asset trước khi train dài hạn.

## Tài sản nguồn và module liên quan

| Thành phần | Vai trò |
| --- | --- |
| `src/robot/cyberduck_v2.xml` | Nguồn MJCF chính (cảnh + sàn + địa hình) |
| `src/robot/robot_spec.py` | Danh tính, thứ tự khớp, giới hạn và thông số V2 dùng chung |
| `src/robot/cyberduck_v2_robot.xml` | MJCF chỉ gồm robot (bỏ sàn, chướng ngại vật, đèn) |
| `src/robot/cyberduck_v2.urdf` | URDF có `world` + `floating` joint để MuJoCo kiểm tra parity |
| `src/robot/cyberduck_v2_isaac.urdf` | URDF gốc `trunk_base` dành riêng cho Isaac Sim / Isaac Lab |
| `src/robot/meshes/` | Visual mesh STL theo từng link |
| `src/sim/isaac/contract.py` | Vector observation 37D/48D, PD torque, rate limit, termination, reward |
| `src/sim/isaac/robot_cfg.py` | Cấu hình `UrdfFileCfg` và `ImplicitActuatorCfg` chống kẹt khớp và chống PD kép |
| `src/sim/isaac/direct_env.py` | Môi trường `CyberDuckV2Env` (`DirectRLEnv`) và `CyberDuckV2EnvCfg` |
| `src/sim/isaac/checkpoint_bridge.py` | Đóng gói và chuyển đổi checkpoint sang schema V2 cho `export_policy.py` |
| `src/tools/train/train_isaac.py` | CLI kiểm tra asset, convert RSL-RL và train Asymmetric PPO GPU |

> **Cảnh báo về mesh STL:** Các tệp STL trong `src/robot/meshes/` hiện vẫn là visual mesh đời micro-servo cũ (ví dụ `cyber_foot_left.stl` dài `50 mm` trong khi collider `left_sole_geom` là `82 x 46 x 12 mm`). Chỉ dùng STL làm mesh hiển thị (`visual`), giữ nguyên collider hình học đơn giản (`primitive collision`), tuyệt đối không bật tùy chọn tự sinh convex collider từ mesh khi nhập vào Isaac Sim.

Sinh lại toàn bộ asset dẫn xuất sau mỗi lần chỉnh `src/robot/cyberduck_v2.xml`:

```powershell
python src/tools/robot/build_robot_only_mjcf.py
python src/tools/robot/export_v2_urdf.py --all
python src/tools/robot/verify_model.py --steps 1000
python src/tools/train/train_isaac.py --verify-asset
```

## Hợp đồng điều khiển V2 bắt buộc giữ

| Đại lượng | Giá trị chuẩn hiện tại |
| --- | --- |
| Danh tính checkpoint | `cyberduck_v2.xml` (`observation_schema` version `2`) |
| Actor / Critic / Action | `37` / `48` / `8` |
| Physics dt / Decimation | `0.002 s` / `10` (`50 Hz`, `control_dt = 0.02 s`) |
| Khối lượng / Cao độ thân | `1.263 kg` (`1.262628 kg` ở 60% infill) / `0.202 m` |
| Đùi / Cẳng chân / Đế chân | `0.060 m` / `0.054 m` / `0.082 x 0.046 x 0.012 m` |
| PD ngoài & Giới hạn MG996R | `kp = 13.5 N.m/rad`, `kd = 0.9 N.m.s/rad`, `±1.0 N.m`, `6.0 rad/s` |
| Động lực học khớp | `damping = 0.25`, `friction = 0.008`, `armature = 0.005` |
| Gait clock | Chu kỳ `0.8 s`, reset step về `0`, tăng sau mỗi action kể cả khi command = `0` |

Thứ tự khớp cố định (`JOINT_ORDER`): `head_yaw`, `head_pitch`, `left_hip_roll`, `left_hip_pitch`, `left_knee_pitch`, `right_hip_roll`, `right_hip_pitch`, `right_knee_pitch`.

Vector `37` chiều của Actor gồm: `base_ang_vel` (3), `projected_gravity` (3), `commands [vx, vy, wz]` (3), `joint_pos` (8), `joint_vel` (8), `last_actions` (8), `foot_contact > 0.1 N` (2), và `phase_clock [sin, cos]` (2). Cảm biến `head_tof` chỉ dùng cho `ActiveHeadScanner` và planner điều hướng, không nằm trong 37 chiều của Actor. Vector `48` chiều của Critic nối thêm `11` chiều privileged gồm `base_lin_vel_body` (3), `contact_forces_z` (2), `terrain_height_at_feet` (2), `nearest_obstacle_dist` (1), `nearest_obstacle_rel_xy` (2) và `stage_norm` (1).

Khi nhập `cyberduck_v2_isaac.urdf` qua `robot_cfg.py`:
- Đặt `fix_base=False` để `trunk_base` là floating base.
- Đặt `merge_fixed_joints=False` để `left_foot` và `right_foot` không bị gộp mất vào `shin`, giúp `ContactSensor` gắn đúng vào hai bàn chân.
- Đặt `urdf_joint_drive` với `stiffness=0.0, damping=0.0` và `ImplicitActuatorCfg` với `stiffness=0.0`, vì vòng PD `kp=13.5, kd=0.9` chạy tường minh ở mỗi substep `500 Hz` qua `set_joint_effort_target` giống hệt `run_parallel_sim.py` (tránh lỗi PD kép).

## Các bước cài đặt và chạy trên môi trường GPU (Windows hoặc Linux)

1. **Cài môi trường Isaac Lab riêng** (dùng Conda/venv tách biệt hoàn toàn với Python MuJoCo hiện tại, cài PyTorch CUDA phù hợp GPU RTX 3070 8 GB và Isaac Sim / Isaac Lab theo [tài liệu chính thức Isaac Lab](https://isaac-sim.github.io/IsaacLab/)).
2. **Kiểm tra asset trước khi khởi chạy Isaac Sim:**
   ```bash
   python src/tools/train/train_isaac.py --verify-asset
   python -m pytest tests/sim/test_isaac_contract_and_env.py -q
   ```
3. **Chạy thử 1–4 robot có giao diện hoặc headless** để kiểm tra đứng yên tại tư thế nominal (`hip_pitch = -0.15`, `knee_pitch = +0.15`), dấu khớp, tiếp xúc đế chân không xuyên sàn và không xuất hiện `NaN`:
   ```bash
   python src/tools/train/train_isaac.py --num-envs 4 --max-iterations 5 --rollout-steps 24
   ```
4. **Huấn luyện quy mô GPU trên RTX 3070 8 GB** (bắt đầu từ `1024`–`2048` env headless, theo dõi VRAM và FPS):
   ```bash
   python src/tools/train/train_isaac.py --headless --num-envs 1024 --max-iterations 500 --symmetry-coef 0.5 --max-action-delay 2
   ```
5. **Nếu train bằng RSL-RL bên ngoài** và muốn đưa ngược về hệ thống xuất ONNX / ESP32 của CyberDuck V2:
   ```bash
   python src/tools/train/train_isaac.py --convert-rsl-rl path/to/rsl_rl_model.pt --save-path models/checkpoints/cyberduck_v2_ppo.pt
   ```
6. **Xuất ONNX cho Raspberry Pi và C-header INT8 cho Dual ESP32-S3:**
   ```bash
   python duck.py export --target all
   ```
