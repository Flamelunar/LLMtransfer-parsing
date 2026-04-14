"""
伪数据自优化器
实现论文3.2节的Pseudo Data Self-optimizing方法
"""

from conllu_parser import Sentence, Token
from structure_comparator import StructureComparator
import copy


class OptimizationAnnotation:
    """优化批注"""
    def __init__(self, annotation_type, description):
        self.type = annotation_type  # 'RETAIN', 'SELECT_PARSER', 'NEED_REFINE'
        self.description = description

    def to_comment(self):
        """转换为CoNLL-U注释格式"""
        return f"# OPTIMIZATION: [{self.type}] {self.description}"


class PseudoDataOptimizer:
    """伪数据自优化器"""

    def __init__(self, confidence_threshold=0.9):
        self.confidence_threshold = confidence_threshold
        self.comparator = StructureComparator()

    def optimize_sentence(self, parser_sent, llm_sent):
        """
        优化单个句子
        返回: (optimized_sentence, annotation)
        """
        # 比较两个句子的结构
        is_same, differences = self.comparator.compare_sentences(parser_sent, llm_sent)

        # 情况1: 结构完全相同，保留
        if is_same:
            annotation = OptimizationAnnotation(
                'RETAIN',
                '传统解析器和LLM的句法结构完全相同，保留该结构'
            )
            optimized_sent = copy.deepcopy(llm_sent)
            return optimized_sent, annotation

        # 情况2: 结构不同
        if differences is None:
            # 词形不匹配，无法比较
            annotation = OptimizationAnnotation(
                'ERROR',
                '传统解析器和LLM的词形不匹配，无法进行优化'
            )
            return None, annotation

        # 获取高置信度和低置信度的差异
        high_conf_diffs = self.comparator.get_high_confidence_differences(
            differences, self.confidence_threshold
        )
        low_conf_diffs = self.comparator.get_low_confidence_differences(
            differences, self.confidence_threshold
        )

        # 创建优化后的句子（从LLM句子开始）
        optimized_sent = copy.deepcopy(llm_sent)

        # 情况2a: 选择传统解析器的高置信度结构
        if high_conf_diffs:
            for diff in high_conf_diffs:
                token_idx = diff.token_id - 1
                optimized_sent.tokens[token_idx].head = diff.parser_token.head
                optimized_sent.tokens[token_idx].deprel = diff.parser_token.deprel

            high_conf_desc = ', '.join([
                f"词{diff.token_id}'{diff.parser_token.form}': "
                f"选择Parser({diff.parser_token.head},{diff.parser_token.deprel},"
                f"conf={diff.parser_token.arc_confidence:.2f}/{diff.parser_token.label_confidence:.2f})"
                for diff in high_conf_diffs
            ])

            if low_conf_diffs:
                # 还有低置信度差异需要优化
                low_conf_desc = ', '.join([
                    f"词{diff.token_id}'{diff.parser_token.form}': "
                    f"Parser({diff.parser_token.head},{diff.parser_token.deprel},"
                    f"conf={diff.parser_token.arc_confidence:.2f if diff.parser_token.arc_confidence else 'N/A'}/"
                    f"{diff.parser_token.label_confidence:.2f if diff.parser_token.label_confidence else 'N/A'}), "
                    f"LLM({diff.llm_token.head},{diff.llm_token.deprel})"
                    for diff in low_conf_diffs
                ])

                annotation = OptimizationAnnotation(
                    'SELECT_PARSER+NEED_REFINE',
                    f"高置信度选择Parser: {high_conf_desc}; "
                    f"低置信度需要LLM迭代优化: {low_conf_desc}"
                )
            else:
                annotation = OptimizationAnnotation(
                    'SELECT_PARSER',
                    f"选择传统解析器的高置信度结构: {high_conf_desc}"
                )

        # 情况2b: 只有低置信度差异，需要LLM迭代优化
        else:
            low_conf_desc = ', '.join([
                f"词{diff.token_id}'{diff.parser_token.form}': "
                f"Parser({diff.parser_token.head},{diff.parser_token.deprel},"
                f"conf={diff.parser_token.arc_confidence:.2f if diff.parser_token.arc_confidence else 'N/A'}/"
                f"{diff.parser_token.label_confidence:.2f if diff.parser_token.label_confidence else 'N/A'}), "
                f"LLM({diff.llm_token.head},{diff.llm_token.deprel})"
                for diff in low_conf_diffs
            ])

            annotation = OptimizationAnnotation(
                'NEED_REFINE',
                f"所有差异都是低置信度，需要LLM迭代优化直到置信度>0.9: {low_conf_desc}"
            )

        return optimized_sent, annotation

    def optimize_dataset(self, parser_sentences, llm_sentences):
        """
        优化整个数据集
        返回: (optimized_sentences, annotations)
        """
        if len(parser_sentences) != len(llm_sentences):
            raise ValueError(
                f"句子数量不匹配: Parser={len(parser_sentences)}, "
                f"LLM={len(llm_sentences)}"
            )

        optimized_sentences = []
        annotations = []

        for i, (parser_sent, llm_sent) in enumerate(zip(parser_sentences, llm_sentences)):
            optimized_sent, annotation = self.optimize_sentence(parser_sent, llm_sent)

            if optimized_sent is not None:
                # 添加句子索引注释
                optimized_sent.comments.append(f"# sent_id = {i+1}")
                optimized_sent.comments.append(f"# text = {optimized_sent.get_text()}")
                optimized_sent.comments.append(annotation.to_comment())

                optimized_sentences.append(optimized_sent)
                annotations.append(annotation)

        return optimized_sentences, annotations

    def get_statistics(self, annotations):
        """获取优化统计信息"""
        stats = {
            'RETAIN': 0,
            'SELECT_PARSER': 0,
            'SELECT_PARSER+NEED_REFINE': 0,
            'NEED_REFINE': 0,
            'ERROR': 0
        }

        for annotation in annotations:
            stats[annotation.type] = stats.get(annotation.type, 0) + 1

        return stats
