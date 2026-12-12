# 运行入口

- `_bpe/*.py`: bpe 相关调试
- `train_bpe.py`: bpe 模型训练，加了些许调试
- `train_model.py`: LLM 训练
- `generate_text.py`: LLM 训练好后运行，递归输出文本

相关路径：

数据集和输出存放在根目录的 `data` 文件夹下。

- `data/`: 存放数据集
- `data/bpe`: bpe 结果保存路径
- `data/model`: 模型训练后保存路径
- `data/token`: 数据集 tokenize 后的保存路径

默认用了 swanlab 进行记录，如果不需要 swanlab 去 `cs336_basics/train.py` 注释/删掉相关代码。

swanlab: https://swanlab.cn/@xiaoXiao002/cs336-assignment1