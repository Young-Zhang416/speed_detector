# 道路车辆检测与测速（Ultralytics YOLO）

基于 **Ultralytics YOLO** 与 **单应性标定** 的 Python CLI：对道路监控视频或摄像头流做车辆检测与多目标跟踪，在提供标定的情况下将图像底边中心映射到道路平面（米），估计并平滑每辆车的速度（km/h），叠加可视化并导出 **MP4** 与 **CSV**。

## 环境要求

- Python 3.10+
- 依赖见 `pyproject.toml`（`ultralytics`、`opencv-python-headless`、`numpy`、`pandas`、`PyYAML` 等）

## 安装

```bash
cd /path/to/speed_detector
uv sync
# 开发依赖（pytest）
uv sync --group dev
```

或使用 pip 安装当前项目（需在项目根目录有 `pyproject.toml`）。

## 配置

复制示例配置并按画面修改标定点：

```bash
cp config.example.yaml config.yaml
```

- **`model_path`**：YOLO 权重路径。默认示例为 `yolo26n.pt`；若你使用的 `ultralytics` 版本不支持该文件名，请改为本机已有的权重（如 `yolov8n.pt`），仅通过配置或 `--model` 指定即可，无需改代码。
- **`calibration.image_points`**：图像中至少 4 个点（像素），建议取道路面上可辨认的矩形四角。
- **`calibration.world_points_meters`**：与上述点一一对应的真实平面坐标（米），需自行测量或从图纸获取。
- **`speed`**：`window_size`（轨迹缓存长度）、`min_speed_kmh` / `max_speed_kmh`、可选 `ema_alpha`（指数平滑系数）。

未配置或配置无效的 `calibration` 时，程序仍会**检测与跟踪**，但**不会输出虚构的米制坐标与速度**；CSV 中 `world_x_m`、`world_y_m`、`speed_kmh` 为空，画面上速度显示为「无标定」类提示。

## 运行示例

```bash
python -m speed_detector.cli \
  --source test.mp4 \
  --config config.example.yaml \
  --output-video out.mp4 \
  --output-csv speeds.csv \
  --save-video
```

常用参数：

| 参数 | 说明 |
|------|------|
| `--source` | 本地视频、摄像头编号（如 `0`）、RTSP/HTTP 流 |
| `--model` | 覆盖配置中的权重路径 |
| `--config` | YAML 配置文件 |
| `--output-video` / `--save-video` | 输出标注视频 |
| `--output-csv` | CSV 路径（默认可从配置读取） |
| `--conf` / `--iou` / `--imgsz` / `--device` / `--tracker` | 检测与跟踪参数 |
| `--fps` | 无法从源读取 FPS 时手动指定时间轴 |
| `--show` | 弹窗预览，按 **q** 退出 |

等价入口：`python main.py ...` 或安装后的 `speed-detector ...`。

## 如何用自己的道路视频重新标定

1. 在视频或截图上选取**同一平面**（道路面）上至少 **4** 个对应点，顺序要一致（例如顺时针：近左、近右、远右、远左）。
2. 在真实世界中测量这 4 点构成的四边形边长或建立局部坐标系，得到各点的 **`world_points_meters`**（米）。
3. 将像素坐标写入 **`image_points`**，与 `world_points_meters` 一一对应，写入 YAML 的 `calibration` 段。
4. 标定质量对速度精度影响通常大于换更大 YOLO 模型；尽量选**透视变形小、共面好**的区域，并保证 **FPS** 与**相机固定**。

## CSV 列说明

有 `track_id` 的轨迹每帧一行：

`frame_index`, `timestamp_s`, `track_id`, `class_name`, `bbox_x1`, `bbox_y1`, `bbox_x2`, `bbox_y2`, `image_x`, `image_y`, `world_x_m`, `world_y_m`, `speed_kmh`

无标定时后三列为空。

## 测试

```bash
pytest
```

## 局限与误差来源

- **单应性**假设道路为平面；大坡度、路拱、车辆颠簸会使底边中心偏离平面假设。
- **FPS 不准或可变**会导致时间微分误差；流媒体和部分文件头 FPS 不可靠，请用 `--fps` 校准。
- **检测框抖动**与 **ID 切换** 会直接反映为速度毛刺；已通过 EMA 与速度上下限缓解，但无法完全消除。
- **镜头运动**（云台、车载）会破坏静态标定关系。

后续可改进方向：更稳健的跟踪器与轨迹滤波、用线扫速度（通过已知距离的两条虚拟线计时间）、相机自运动估计、多帧联合优化等。
