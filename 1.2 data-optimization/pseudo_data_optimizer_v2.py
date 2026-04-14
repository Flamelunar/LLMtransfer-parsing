"""
伪数据自优化器（支持不同分词策略）
实现论文3.2节的Pseudo Data Self-optimizing方法
"""

from conllu_parser import Sentence, Token
from token_alignment import align_sentences, get_aligned_structure
import copy


class OptimizationAnnotation:
    """优化批注"""
    def __init__(self, annotation_type, description):
        self.type = annotation_type  # 'RETAIN', 'SELECT_PARSER', 'NEED_REFINE', 'MIXED'
        self.description = description

    def to_comment(self):
        """转换为CoNLL-U注释格式"""
        return f"# OPTIMIZATION: [{self.type}] {self.description}"


class PseudoDataOptimizer:
    """伪数据自优化器"""

    def __init__(self, confidence_threshold=0.9):
        self.confidence_threshold = threshold
        self.comparator = StructureComparator()

    def compare_aligned_structures(self, parser_token, llm_tokens, alignment):
        """
        比较对齐后的结构
        parser_token: parser中的一个词（可能是多词表达）
        llm_tokens: 对应的LLM词列表
        """
        # 对于多词表达，我们比较其head指向
        # 如果parser词的head指向另一个多词表达，我们需要找到对应的LLM词

        # 简化策略：比较第一个LLM词的结构
        if not llm_tokens:
            return False, None

        # 使用第一个LLM词作为代表
        main_llm_token = llm_tokens[0]

        # 比较head和deprel
        # 注意：由于分词不同，head的ID可能不同，我们需要通过对齐来比较
        parser_head = parser_token.head
        llm_head = main_llm_token.head

        # 如果都是root
        if parser_head == 0 and llm_head == 0:
            if parser_token.deprel == main_llm_token.deprel:
                return True, None
            else:
                return False, {
                    'type': 'deprel_diff',
                    'parser': parser_token.deprel,
                    'llm': main_llm_token.deprel
                }

        # 如果head不同，需要通过对齐来判断
        # 这里简化处理：只比较deprel
        if parser_token.deprel != main_llm_token.deprel:
            return False, {
                'type': 'deprel_diff',
                'parser': parser_token.deprel,
                'llm': main_llm_token.deprel
            }

        return True, None

    def optimize_sentence(self, parser_sent, llm_sent):
        """
        优化单个句子
        返回: (optimized_sentence, annotation)
        """
        # 首先对齐两个句子
        alignment = align_sentences(parser_sent, llm_sent)

        if not alignment.is_aligned:
            annotation = OptimizationAnnotation(
                'ERROR',
                '无法对齐传统解析器和LLM的分词，可能是词形不匹配'
            )
            return None, annotation

        # 比较结构
        same_count = 0
        high_conf_select_parser = []
        low_conf_need_refine = []

        for parser_token in parser_sent.tokens:
            # 获取对齐的LLM词
            llm_tokens = get_aligned_structure(parser_token, llm_sent.tokens, alignment)

            if not llm_tokens:
                continue

            # 比较结构
            is_same, diff = self.compare_aligned_structures(parser_token, llm_tokens, alignment)

            if is_same:
                same_count += 1
            else:
                # 结构不同，检查置信度
                if (parser_token.arc_confidence is not None and
                    parser_token.label_confidence is not None and
                    parser_token.arc_confidence > self.confidence_threshold and
                    parser_token.label_confidence > self.confidence_threshold):
                    # 高置信度，选择parser
                    high_conf_select_parser.append({
                        'parser_token': parser_token,
                        'llm_tokens': llm_tokens,
                        'diff': diff
                    })
                else:
                    # 低置信度，需要优化
                    low_conf_need_refine.append({
                        'parser_token': parser_token,
                        'llm_tokens': llm_tokens,
                        'diff': diff
                    })

        # 生成优化结果
        optimized_sent = copy.deepcopy(llm_sent)

        # 情况1: 完全相同
        if same_count == len(parser_sent.tokens) and not high_conf_select_parser and not low_conf_need_refine:
            annotation = OptimizationAnnotation(
                'RETAIN',
                f'传统解析器和LLM的句法结构完全相同（{same_count}个词）'
            )
            return optimized_sent, annotation

        # 情况2: 有差异
        desc_parts = []

        if same_count > 0:
            desc_parts.append(f"相同结构: {same_count}个词")

        if high_conf_select_parser:
            parser_desc = ', '.join([
                f"词{item['parser_token'].id}'{item['parser_token'].form}'"
                f"(conf={item['parser_token'].arc_confidence:.2f}/"
                f"{item['parser_token'].label_confidence:.2f})"
                for item in high_conf_select_parser
            ])
            desc_parts.append(f"选择Parser高置信度: {parser_desc}")

        if low_conf_need_refine:
            refine_desc = ', '.join([
                f"词{item['parser_token'].id}'{item['parser_token'].form}'"
                f"(conf={item['parser_token'].arc_confidence:.2f if item['parser_token'].arc_confidence else 'N/A'}/"
                f"{item['parser_token'].label_confidence:.2f if item['parser_token'].label_confidence else 'N/A'})"
                for item in low_conf_need_refine
            ])
            desc_parts.append(f"需要LLM迭代优化: {refine_desc}")

        description = '; '.join(desc_parts)

        # 确定类型
        if high_conf_select_parser and low_conf_need_refine:
            opt_type = 'MIXED'
        elif high_conf_select_parser:
            opt_type = 'SELECT_PARSER'
        elif low_conf_need_refine:
            opt_type = 'NEED_REFINE'
        else:
            opt_type = 'RETAIN'

        annotation = OptimizationAnnotation(opt_type, description)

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
            else:
                # 记录错误
                annotations.append(annotation)

        return optimized_sentences, annotations

    def get_statistics(self, annotations):
        """获取优化统计信息"""
        stats = {
            'RETAIN': 0,
            'SELECT_PARSER': 0,
            'MIXED': 0,
            'NEED_REFINE': 0,
            'ERROR': 0
        }

        for annotation in annotations:
            stats[annotation.type] = stats.get(annotation.type, 0) + 1

        return stats
