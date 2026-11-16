# CIRM-FND 三联图原型 v2

用户评审用原型，尚未替换原图册。

- `index.html`：离线查看、原始尺寸/适合宽度切换及下载入口；尚未接入React Flow模块展开与loss路径高亮。
- `cirm_prototype.png`：3600×2780高清预览，已进行视觉检查并修正数学符号缺字。
- `cirm_prototype.svg`：原生矢量展示图。
- `cirm_prototype.drawio`：非压缩Draw.io XML，图形、文字与连线均为可编辑对象；尚未在Draw.io应用内进行导入回归。
- `layout_check.json`：画布尺寸和文字越界检查。

阅读顺序：A 预测结构；B 共享网络的clean/perturbed分支、干预构造与sg；C 六项损失公式、权重、直接梯度作用模块和辅助预热。

为避免组合波浪符在不同字体中缺字，本原型使用H′、g′、P′表示扰动分支，对应原公式的H̃、g̃、P̃，不改变数学含义。主流程省略训练专用的领域头连接，由C区公式解释；后续详细模块视图再展开。图中“保留/抑制领域信息”是优化目标，不是声称训练后已实现领域解耦。

生成命令：`.venv/Scripts/python.exe scripts/build_cirm_visual_prototype.py`。
渲染使用Pillow 12.0.0，独立安装于`cache/visualization_deps`；训练环境依赖、模型、冻结配置与原图册未修改。中文字体采用Windows Microsoft YaHei，公式采用Cambria。
