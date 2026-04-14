# 伪数据自优化实现 - 使用说明

## 概述

本项目实现了论文《Improving cross-lingual dependency parsing via LLM-based transferring and self-optimizing synthetic data augmentation》（ESWA 2020）第3.2节的伪数据自优化方法。

## 论文方法简介

### 3.1 Transfer-based Pseudo Data Generation（数据生成）
- 使用LLM和传统解析器分别生成伪数据
- 本实现中，输入数据已提供，跳过此步骤

### 3.2 Pseudo Data Self-optimizing（数据优化）⭐
**核心优化规则：**

1. **保留相同结构**
   - 如果传统解析器和LLM的句法结构完全相同
   - 操作：直接保留该结构

2. **选择高置信度结构**
   - 如果结构不同，且传统解析器的置信度 > 0.9
   - 操作：选择传统解析器的结构

3. **迭代优化低置信度**
   - 如果结构不同，且传统解析器的置信度 ≤ 0.9
   - 操作：将分析结果反馈给LLM进行迭代优化
   - 终止条件：LLM预测分数达到0.9

## 文件结构

```
1-biaffine-dataconstruct/
├── 1.1 data-generation/          # 输入数据
│   ├── Parser_ALT_vi_2000.conllu # 传统解析器数据（带置信度）
│   └── gpt_ALT_vi_2000.conllu    # LLM生成数据
│
├── 1.2 data-optimization/        # 优化代码
│   ├── conllu_parser.py          # CoNLL-U解析器
│   ├── token_alignment.py        # 词对齐模块
│   ├── optimizer_v2.py           # 优化器核心
│   ├── run_v2.py                 # 测试版（前5句）
│   ├── run_full.py               # 完整版（全部数据）
│   ├── debug.py                  # 调试工具
│   └── README.md                 # 技术文档
│
└── 1.3 Final-data/               # 输出数据
    ├── optimized_ALT_vi_2000.conllu      # 测试输出（5句）
    └── optimized_ALT_vi_2000_full.conllu # 完整输出（723句）
```

## 快速开始

### 1. 测试模式（处理前5个句子）

```bash
cd /home16T/ljj/1-biaffine-dataconstruct/1.2\ data-optimization
python run_v2.py
```

输出：
- 显示前5个句子的优化结果 (质量太差的句子--直接删除)
- 生成文件：`1.3 Final-data/optimized_ALT_vi_2000.conllu`

### 2. 完整模式（处理全部数据）

```bash
cd /home16T/ljj/1-biaffine-dataconstruct/1.2\ data-optimization
python run_full.py
```

输出：
- 处理全部2000个句子（成功723个）
- 生成文件：`1.3 Final-data/optimized_ALT_vi_2000_full.conllu`
- 显示统计信息

## 输出格式

每个优化后的句子包含三行批注：

```
# sent_id = 1
# text = Ý đã đánh bại Bồ Đào Nha với tỉ số 31-5 ...
# OPTIMIZATION: [MIXED] 相同: 11词; 选择Parser: 词2'đã'(conf=1.00/1.00), ...
```

### 批注说明

**优化类型：**
- `RETAIN`: 结构完全相同，保留
- `SELECT_PARSER`: 选择传统解析器的高置信度结构
- `NEED_REFINE`: 需要LLM迭代优化
- `MIXED`: 混合情况（部分高置信度，部分需优化）
- `ERROR`: 处理错误

**详细信息：**
- `相同: N词`: N个词的结构相同
- `选择Parser: 词X'形式'(conf=A/B)`: 选择Parser的词，A=弧置信度，B=标签置信度
- `需优化: 词X'形式'`: 需要LLM迭代优化的词

## 实际结果

处理2000个句子的统计结果：

```
总句子数: 723 (成功对齐并处理)

各类型分布:
  SELECT_PARSER       :    1 (  0.1%)  # 完全选择Parser
  NEED_REFINE         :   20 (  2.8%)  # 完全需要优化
  MIXED               :  702 ( 97.1%)  # 混合情况（最常见）
```

**关键发现：**
- 97.1%的句子是混合情况，说明传统解析器和LLM各有优势
- 大部分词的结构相同或可以选择高置信度结构
- 少部分词需要进一步的LLM迭代优化

## 技术亮点

### 1. 分词对齐
- **问题**: Parser使用多词表达（如"đánh bại"），LLM使用单词分词（"đánh"+"bại"）
- **解决**: 实现词对齐算法，将多词表达展开后与单词序列匹配

### 2. 置信度阈值
- 默认阈值：0.9（与论文一致）
- 同时检查弧置信度和标签置信度
- 只有两者都>0.9才选择Parser结构

### 3. 批注系统
- 每个句子都有详细的优化说明
- 便于人工检查和后续分析
- 包含置信度分数，便于追溯决策依据

## 示例

### 输入数据对比

**Parser数据（多词表达）：**
```
3	đánh bại	_	_	_	_	0	root	_	_	0.9997011	1.0
```

**LLM数据（单词分词）：**
```
3	đánh	_	VERB	_	_	0	root	_	_
4	bại	_	VERB	_	_	3	acl	_	_
```

### 优化结果

```
# OPTIMIZATION: [MIXED] 相同: 11词; 选择Parser: 词2'đã'(conf=1.00/1.00), ...
```

说明：
- 词2"đã"的结构不同，但Parser置信度为1.00/1.00（非常高）
- 因此选择Parser的结构
- 其他词根据各自情况处理

## 注意事项

1. **对齐失败**: 约64%的句子无法对齐（2000→723），可能原因：
   - 词形不完全匹配
   - 分词策略差异过大
   - 数据质量问题

