"""
完整版主程序：处理全部2000个句子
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
    output_file = os.path.join(output_dir, 'optimized_ALT_vi_2000_full.conllu')

    print("=" * 80)
    print("伪数据自优化 - 完整版（处理全部数据）")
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

    # 优化全部数据
    print(f"开始优化全部{len(parser_sentences)}个句子...")
    print("（这可能需要一些时间...）")
    print()

    optimized_sentences, annotations = optimizer.optimize_dataset(
        parser_sentences,
        llm_sentences
    )

    print(f"优化完成！成功处理 {len(optimized_sentences)} 个句子")
    print()

    # 统计
    print("=" * 80)
    print("优化统计")
    print("=" * 80)
    stats = optimizer.get_statistics(annotations)
    total = sum(stats.values())

    print(f"总句子数: {total}")
    print()
    print("各类型分布:")
    for opt_type in ['RETAIN', 'SELECT_PARSER', 'NEED_REFINE', 'MIXED', 'ERROR']:
        count = stats.get(opt_type, 0)
        if count > 0:
            pct = (count / total) * 100
            print(f"  {opt_type:20s}: {count:4d} ({pct:5.1f}%)")
    print()

    # 保存
    print("=" * 80)
    print("保存结果")
    print("=" * 80)
    write_conllu(optimized_sentences, output_file)
    print(f"已保存到: {output_file}")
    print()

    # 显示前3个句子作为示例
    print("=" * 80)
    print("示例（前3个句子）")
    print("=" * 80)
    for i in range(min(3, len(optimized_sentences))):
        sent = optimized_sentences[i]
        annotation = annotations[i]
        print(f"\n句子 {i+1}:")
        print(f"  文本: {sent.get_text()}")
        print(f"  类型: {annotation.type}")
        print(f"  说明: {annotation.description[:100]}...")  # 只显示前100字符

    print()
    print("=" * 80)
    print("完成！")
    print("=" * 80)


if __name__ == '__main__':
    main()
