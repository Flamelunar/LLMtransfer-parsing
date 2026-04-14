# 伪数据自优化实现

基于论文《Improving cross-lingual dependency parsing via LLM-based transferring and self-optimizing synthetic data augmentation》第3.2节的方法实现。

## 论文方法总结

### 3.1 Transfer-based Pseudo Data Generation（已跳过）
使用LLM和传统解析器生成两个伪数据集。本实现中，这两个数据集已经提供：
- `Parser_ALT_vi_2000.conllu`: 传统解析器生成的数据（带置信度分数）
- `gpt_ALT_vi_2000.conllu`: LLM生成的数据

### 3.2 Pseudo Data Self-optimizing（本实现重点）

优化规则：
1. **保留相同结构**: 如果传统解析器和LLM的句法结构相同，直接保留
2. **选择高置信度**: 如果结构不同且传统解析器置信度>0.9，选择传统解析器的结构
3. **迭代优化**: 如果结构不同且传统解析器置信度≤0.9，需要将分析结果反馈给LLM进行迭代优化，直到LLM预测分数达到0.9

## 实现架构

### 核心模块

1. **conllu_parser.py**: CoNLL-U格式解析器
   - 读取和解析CoNLL-U格式文件
   - 支持带置信度分数的扩展格式
   - 处理多词表达（MWE）

2. **token_alignment.py**: 词对齐模块
   - 对齐不同分词策略的句子
   - 处理Parser的多词表达（如"đánh bại"）和LLM的单词分词（如"đánh"+"bại"）

3. **optimizer_v2.py**: 伪数据自优化器
   - 实现论文3.2节的优化算法
   - 比较对齐后的句法结构
   - 根据置信度阈值做出优化决策

4. **run_v2.py**: 主程序
   - 读取输入数据
   - 执行优化
   - 生成带批注的输出文件

## 使用方法

### 运行优化

```bash
cd /home16T/ljj/1-biaffine-dataconstruct/1.2\ data-optimization
python run_v2.py
```

### 输入文件

- **Parser数据**: `/home16T/ljj/1-biaffine-dataconstruct/1.1 data-generation/Parser_ALT_vi_2000.conllu`
  - 格式: 标准CoNLL-U + 两列置信度分数（弧置信度、标签置信度）
  - 使用多词表达（如"đánh bại"作为一个词）

- **LLM数据**: `/home16T/ljj/1-biaffine-dataconstruct/1.1 data-generation/gpt_ALT_vi_2000.conllu`
  - 格式: 标准CoNLL-U
  - 使用单词分词（如"đánh"和"bại"分开）

### 输出文件

- **优化后数据**: `/home16T/ljj/1-biaffine-dataconstruct/1.3 Final-data/optimized_ALT_vi_2000.conllu`
  - 格式: 标准CoNLL-U + 优化批注
  - 每个句子包含三行注释：
    - `# sent_id`: 句子ID
    - `# text`: 句子文本
    - `# OPTIMIZATION`: 优化批注，说明优化类型和详情

## 优化类型

- **RETAIN**: 结构完全相同，保留原结构
- **SELECT_PARSER**: 选择传统解析器的高置信度结构
- **NEED_REFINE**: 需要LLM迭代优化（置信度≤0.9）
- **MIXED**: 混合情况（部分选择Parser，部分需要优化）
- **ERROR**: 无法对齐或处理

## 批注示例

```
# sent_id = 1
# text = Ý đã đánh bại Bồ Đào Nha với tỉ số 31-5 ở Bảng C Giải vô địch Rugby thế giới 2007 tại Parc des Princes , Pari , Pháp .
# OPTIMIZATION: [MIXED] 相同: 11词; 选择Parser: 词2'đã'(conf=1.00/1.00), 词4'Bồ Đào Nha'(conf=1.00/1.00), 词7'31-5'(conf=0.99/0.97); 需优化: 词6'tỉ số', 词9'Bảng', 词11'vô địch', 词12'Rugby', 词16'Parc', 词17'des', 词18'Princes', 词20'Pari', 词22'Pháp'
```

说明：
- 11个词的结构相同
- 3个词选择Parser的高置信度结构（置信度>0.9）
- 9个词需要LLM迭代优化（置信度≤0.9或结构不同）

## 技术细节

### 分词对齐

由于Parser使用多词表达而LLM使用单词分词，需要进行词对齐：

**Parser**: `đánh bại` (1个词)  
**LLM**: `đánh` + `bại` (2个词)

对齐策略：
1. 将Parser的多词表达按空格分割
2. 与LLM的单词序列逐一匹配
3. 建立Parser词ID到LLM词ID列表的映射

### 结构比较

对于对齐后的词，比较：
- **依存关系标签** (deprel): 必须完全匹配
- **中心词** (head): 由于分词不同，简化处理（主要比较deprel）

### 置信度阈值

默认阈值: 0.9（与论文一致）

只有当传统解析器的**弧置信度**和**标签置信度**都>0.9时，才选择Parser的结构。

## 测试模式

当前实现默认只处理前5个句子用于测试。要处理全部数据，修改`run_v2.py`中的：

```python
test_size = 5  # 改为 test_size = len(parser_sentences)
```

或删除切片：

```python
optimized_sentences, annotations = optimizer.optimize_dataset(
    parser_sentences,  # 不加[:test_size]
    llm_sentences
)
```

## 文件结构

```
1.2 data-optimization/
├── conllu_parser.py          # CoNLL-U解析器
├── token_alignment.py        # 词对齐模块
├── optimizer_v2.py           # 优化器V2
├── run_v2.py                 # 主程序V2
├── debug.py                  # 调试脚本
└── README.md                 # 本文档
```

## 未来改进

1. **完整的head对齐**: 当前简化了head的比较，可以实现完整的跨分词head对齐
2. **LLM迭代优化**: 实现真正的LLM迭代优化循环（需要调用LLM API）
3. **批量处理**: 优化大规模数据集的处理效率
4. **更多统计**: 添加更详细的优化效果统计和可视化
