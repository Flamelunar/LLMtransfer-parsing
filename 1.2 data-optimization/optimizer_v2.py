"""
伪数据自优化器 V2（支持不同分词策略）
实现论文3.2节的Pseudo Data Self-optimizing方法
"""

from conllu_parser import Sentence
from token_alignment import align_sentences, get_aligned_structure
import copy


class OptimizationAnnotation:
    """优化批注"""
    def __init__(self, annotation_type, description):
        self.type = annotation_type
        self.description = description

    def to_comment(self):
        """转换为CoNLL-U注释格式"""
        return f"# OPTIMIZATION: [{self.type}] {self.description}"


class PseudoDataOptimizerV2:
    """伪数据自优化器 V2"""

    def __init__(self, confidence_threshold=0.9):
        self.confidence_threshold = confidence_threshold

    def compare_aligned_structures(self, parser_token, llm_tokens):
        """比较对齐后的结构"""
        if not llm_tokens:
            return False, None

        # 使用第一个LLM词作为代表
        main_llm_token = llm_tokens[0]

        # 比较head和deprel
        parser_head = parser_token.head
        llm_head = main_llm_token.head

        # 如果都是root
        if parser_head == 0 and llm_head == 0:
            if parser_token.deprel == main_llm_token.deprel:
                return True, None
            else:
                return False, {
                    'parser_deprel': parser_token.deprel,
                    'llm_deprel': main_llm_token.deprel
                }

        # 比较deprel
        if parser_token.deprel != main_llm_token.deprel:
            return False, {
                'parser_deprel': parser_token.deprel,
                'llm_deprel': main_llm_token.deprel
            }

        return True, None

    def optimize_sentence(self, parser_sent, llm_sent):
        """优化单个句子"""
        # 对齐两个句子
        alignment = align_sentences(parser_sent, llm_sent)

        if not alignment.is_aligned:
            annotation = OptimizationAnnotation(
                'ERROR',
                '无法对齐分词'
            )
            return None, annotation

        # 比较结构
        same_count = 0
        high_conf_diffs = []
        low_conf_diffs = []

        for parser_token in parser_sent.tokens:
            llm_tokens = get_aligned_structure(parser_token, llm_sent.tokens, alignment)

            if not llm_tokens:
                continue

            is_same, diff = self.compare_aligned_structures(parser_token, llm_tokens)

            if is_same:
                same_count += 1
            else:
                # 检查置信度
                has_conf = (parser_token.arc_confidence is not None and
                           parser_token.label_confidence is not None)

                if (has_conf and
                    parser_token.arc_confidence > self.confidence_threshold and
                    parser_token.label_confidence > self.confidence_threshold):
                    high_conf_diffs.append({
                        'parser_token': parser_token,
                        'llm_tokens': llm_tokens,
                        'diff': diff
                    })
                else:
                    low_conf_diffs.append({
                        'parser_token': parser_token,
                        'llm_tokens': llm_tokens,
                        'diff': diff
                    })

        # 生成结果
        optimized_sent = copy.deepcopy(llm_sent)

        # 完全相同
        if same_count == len(parser_sent.tokens):
            annotation = OptimizationAnnotation(
                'RETAIN',
                f'结构完全相同（{same_count}个词）'
            )
            return optimized_sent, annotation

        # 有差异
        desc_parts = []

        if same_count > 0:
            desc_parts.append(f"相同: {same_count}词")

        if high_conf_diffs:
            items = [f"词{d['parser_token'].id}'{d['parser_token'].form}'"
                    f"(conf={d['parser_token'].arc_confidence:.2f}/"
                    f"{d['parser_token'].label_confidence:.2f})"
                    for d in high_conf_diffs]
            desc_parts.append(f"选择Parser: {', '.join(items)}")

        if low_conf_diffs:
            items = [f"词{d['parser_token'].id}'{d['parser_token'].form}'"
                    for d in low_conf_diffs]
            desc_parts.append(f"需优化: {', '.join(items)}")

        description = '; '.join(desc_parts)

        # 确定类型
        if high_conf_diffs and low_conf_diffs:
            opt_type = 'MIXED'
        elif high_conf_diffs:
            opt_type = 'SELECT_PARSER'
        elif low_conf_diffs:
            opt_type = 'NEED_REFINE'
        else:
            opt_type = 'RETAIN'

        annotation = OptimizationAnnotation(opt_type, description)
        return optimized_sent, annotation

    def optimize_dataset(self, parser_sentences, llm_sentences):
        """优化整个数据集"""
        if len(parser_sentences) != len(llm_sentences):
            raise ValueError(f"句子数量不匹配")

        optimized_sentences = []
        annotations = []

        for i, (parser_sent, llm_sent) in enumerate(zip(parser_sentences, llm_sentences)):
            optimized_sent, annotation = self.optimize_sentence(parser_sent, llm_sent)

            if optimized_sent is not None:
                optimized_sent.comments.append(f"# sent_id = {i+1}")
                optimized_sent.comments.append(f"# text = {optimized_sent.get_text()}")
                optimized_sent.comments.append(annotation.to_comment())

                optimized_sentences.append(optimized_sent)
                annotations.append(annotation)

        return optimized_sentences, annotations

    def get_statistics(self, annotations):
        """获取统计信息"""
        stats = {}
        for annotation in annotations:
            stats[annotation.type] = stats.get(annotation.type, 0) + 1
        return stats
