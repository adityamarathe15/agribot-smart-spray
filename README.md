# AgriBot Smart Spray
Latency-aware Edge-AI targeted weed spraying controller and benchmarking pipeline for **AgriBot AI**.

## Key Findings (Simulation @ 50 m Crop Row)
* **Kinematic Lead Compensation** ($\Delta x = v \cdot (\tau_{\text{inf}} + \tau_{\text{valve}})$) prevents spray lag at higher rover speeds:
  * **YOLOv8n (PyTorch CPU, 62 ms) @ 1.2 m/s:** `10.4%` -> **`90.0%`** hit rate (+79.6 pts)
  * **YOLO11n (PyTorch CPU, 48 ms) @ 1.2 m/s:** `45.6%` -> **`90.8%`** hit rate (+45.2 pts)
  * **YOLO11n (ONNX INT8, 21 ms) @ 1.2 m/s:** maintains **`88.8%`** hit rate
* **Herbicide Reduction vs. Blanket Spraying (YOLO11n ONNX INT8 @ 0.9 m/s):**
  * Low density (10%): **`93.1%` saved**
  * Medium density (25%): **`82.4%` saved**
  * High density (45%): **`68.4%` saved**

## Figures
![Spray Hit Rate vs Rover Speed](figures/fig1_hit_rate_vs_speed.png)
![Herbicide Reduction vs Weed Density](figures/fig2_chemical_reduction.png)

## Quick Start

Run benchmark sweep & regenerate plots:

    python3 scripts/run_spray_benchmark.py

Run ROS 2 Humble spray controller node:

    source /opt/ros/humble/setup.bash
    python3 src/agribot_smart_spray/spray_controller_node.py
