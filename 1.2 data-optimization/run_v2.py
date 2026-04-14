"""
主程序 V2：伪数据自优化（支持不同分词策略）
实现论文3.2节的方法
"""

import os
from conllu_parser import read_conllu, write_conllu
from optimizer_v2 import PseudoDataOptimizerV2


def main():
    # 输入文件
    parser_file = '/home16T/ljj/1-biaffine-dataconstruct/1.1 data-generation/Parser_ALT_vi_2000.conllu'
    llm_file = '/home16T/ljj/1-biaffine-dataconstruct/1.1 data-generation/gpt_ALT_vi_2000.conllu'

    # 输出目录
    output_dir = '/home16T/ljj/1-biaffine-dataconstruct/1.3 Final-data'
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, 'optimized_ALT_vi_2000.conllu')

    print("=" * 80)
    print("伪数据自优化 - 论文3.2节方法")
    print("=" * 80)
    print()

    # 读取数据
    print("读取数据...")
    parser_sentences = read_conllu(parser_file)
    print(f"  Parser: {len(parser_sentences)} 个句子")

    llm_sentences = read_conllu(llm_file)
    print(f"  LLM: {len(llm_sentences)} 个句子")
    print()

    # 创建优化器
    print("初始化优化器（阈值=0.9）...")
    optimizer = PseudoDataOptimizerV2(confidence_threshold=0.9)
    print()

    # 优化（测试前5个句子）
    test_size = 5
    print(f"开始优化（测试：前{test_size}个句子）...")
    print()

    optimized_sentences, annotations = optimizer.optimize_dataset(
        parser_sentences[:test_size],
        llm_sentences[:test_size]
    )

    # 显示结果
    print("=" * 80)
    print("优化结果")
    print("=" * 80)
    print()

    for i, (sent, annotation) in enumerate(zip(optimized_sentences, annotations)):
        print(f"句子 {i+1}:")
        print(f"  文本: {sent.get_text()}")
        print(f"  类型: {annotation.type}")
        print(f"  说明: {annotation.description}")
        print()

    # 统计
    print("=" * 80)
    print("统计")
    print("=" * 80)
    stats = optimizer.get_statistics(annotations)
    total = sum(stats.values())

    print(f"总数: {total}")
    print()
    for opt_type, count in sorted(stats.items()):
        if count > 0:
            pct = (count / total) * 100
            print(f"  {opt_type}: {count} ({pct:.1f}%)")
    print()

    # 保存
    print("=" * 80)
    print("保存结果")
    print("=" * 80)
    write_conllu(optimized_sentences, output_file)
    print(f"已保存到: {output_file}")
    print()

    # 预览
    print("=" * 80)
    print("文件预览（前40行）")
    print("=" * 80)
    with open(output_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 40:
                print("...")
                break
            print(line.rstrip())

    print()
    print("=" * 80)
    print("完成！")
    print("=" * 80)


if __name__ == '__main__':
    main()
