# 人工智能导论课程实验（Python 标准库 / NumPy 从零实现）

本仓库包含课程四项上机实验源码与实验报告（不依赖 `pgmpy`、`sklearn` 或 `torch`）：

1. `ch3-astar-search/`：A* 图搜索与路径规划可视化器（网格路径规划 + 八数码问题 + 启发式对照实验）
2. `ch4-kr-chest-diagnosis/`：基于完整 DDXPlus 数据集抽取的胸痛五分类鉴别诊断系统（19 节点贝叶斯网络变量消元 + ID3 决策树预剪枝与规则提取）
3. `ch5-ml-svm-lab/`：基于简化 SMO 算法的支持向量机实验（金属零件表面缺陷检测、非线性同心环与 0/1 字形分类，含 Tkinter 决策边界可视化）
4. `ch6-dl-weather/`：基于 RP5 杭州萧山机场（58457）2022–2026 气象数据的纯 NumPy MLP / Elman RNN（BPTT）回测与 1 月 15 日 15:00 天气预测

## 快速运行

```bash
# 实验一：A* 图搜索可视化
python ch3-astar-search/astar_visualizer.py

# 实验二：DDXPlus 胸痛鉴别诊断工作台
python ch4-kr-chest-diagnosis/python_lab/app_gui.py

# 实验三：SVM（简化 SMO）可视化工作台与网格实验
python ch5-ml-svm-lab/svm_gui.py
python ch5-ml-svm-lab/run_experiments.py

# 实验四：杭州 15:00 天气神经网络清洗、训练与预测
python ch6-dl-weather/prepare_weather.py
python ch6-dl-weather/run_weather_experiments.py
```
