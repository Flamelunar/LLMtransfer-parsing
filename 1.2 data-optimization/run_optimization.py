"""
主程序：伪数据自优化
实现论文3.2节的方法，对传统解析器和LLM生成的伪数据进行优化
"""

import os
import sys
from conllu_parser import read_conllu, write_conllu
from pseudo_data_optimizer import PseudoDataOptimizer


def main():
    # 输入文件路径
    parser_file = '/home16T/ljj/1-biaffine-dataconstruct/1.1 data-generation/Parser_ALT_vi_2000.conllu'
    llm_file = '/home16T/ljj/1-biaffine-dataconstruct/1.1 data-generation/gpt_ALT_vi_2000.conllu'

    # 输出目录
    output_dir = '/home16T/ljj/1-biaffine-dataconstruct/1.3 Final-data'
    os.makedirs(output_dir, exist_ok=True)

    # 输出文件路径
    output_file = os.path.join(output_dir, 'optimized_ALT_vi_2000.conllu')

    print("=" * 80)
    print("伪数据自优化 - 基于论文3.2节方法")
    print("=" * 80)
    print()

    # 读取数据
    print("正在读取数据...")
    print(f"  传统解析器数据: {parser_file}")
    parser_sentences = read_conllu(parser_file)
    print(f"    读取 {len(parser_sentences)} 个句子")

    print(f"  LLM生成数据: {llm_file}")
    llm_sentences = read_conllu(llm_file)
    print(f"    读取 {len(llm_sentences)} 个句子")
    print()

    # 创建优化器
    print("初始化优化器（置信度阈值=0.9）...")
    optimizer = PseudoDataOptimizer(confidence_threshold=0.9)
    print()

    # 执行优化（只处理前5个句子用于测试）
    test_size = 5
    print(f"开始优化（测试模式：只处理前{test_size}个句子）...")
    print()

    optimized_sentences, annotations = optimizer.optimize_dataset(
        parser_sentences[:test_size],
        llm_sentences[:test_size]
    )

    # 显示每个句子的优化结果
    print("=" * 80)
    print("优化结果详情")
    print("=" * 80)
    print()

    for i, (sent, annotation) in enumerate(zip(optimized_sentences, annotations)):
        print(f"句子 {i+1}:")
        print(f"  文本: {sent.get_text()}")
        print(f"  优化类型: {annotation.type}")
        print(f"  说明: {annotation.description}")
        print()

    # 统计信息
    print("=" * 80)
    print("优化统计")
    print("=" * 80)
    stats = optimizer.get_statistics(annotations)
    total = sum(stats.values())

    print(f"总句子数: {total}")
    print()
    print("各类型统计:")
    for opt_type, count in stats.items():
        if count > 0:
            percentage = (count / total) * 100
            print(f"  {opt_type}: {count} ({percentage:.1f}%)")
    print()

    # 保存结果
    print("=" * 80)
    print("保存优化结果")
    print("=" * 80)
    write_conllu(optimized_sentences, output_file, include_confidence=False)
    print(f"优化后的数据已保存到: {output_file}")
    print()

    # 显示输出文件的前几行
    print("=" * 80)
    print("输出文件预览（前30行）")
    print("=" * 80)
    with open(output_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 30:
                print("...")
                break
            print(line.rstrip())

    print()
    print("=" * 80)
    print("完成！")
    print("=" * 80)


if __name__ == '__main__':
    main()
