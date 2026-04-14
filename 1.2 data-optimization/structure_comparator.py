"""
句法结构比较器
用于比较传统解析器和LLM生成的句法结构
"""

from conllu_parser import Token


class StructureDifference:
    """表示句法结构的差异"""
    def __init__(self, token_id, parser_token, llm_token):
        self.token_id = token_id
        self.parser_token = parser_token
        self.llm_token = llm_token

    def __repr__(self):
        return (f"Token {self.token_id} '{self.parser_token.form}': "
                f"Parser({self.parser_token.head}, {self.parser_token.deprel}) "
                f"vs LLM({self.llm_token.head}, {self.llm_token.deprel})")


class StructureComparator:
    """比较两个句法结构"""

    @staticmethod
    def compare_sentences(parser_sent, llm_sent):
        """
        比较两个句子的句法结构
        返回: (is_same, differences)
        """
        if len(parser_sent.tokens) != len(llm_sent.tokens):
            return False, None

        differences = []

        for parser_token, llm_token in zip(parser_sent.tokens, llm_sent.tokens):
            # 检查词形是否相同
            if parser_token.form != llm_token.form:
                return False, None

            # 比较句法结构
            if (parser_token.head != llm_token.head or
                parser_token.deprel != llm_token.deprel):
                differences.append(
                    StructureDifference(parser_token.id, parser_token, llm_token)
                )

        is_same = len(differences) == 0
        return is_same, differences

    @staticmethod
    def get_high_confidence_differences(differences, threshold=0.9):
        """
        获取传统解析器中高置信度的差异
        threshold: 置信度阈值（默认0.9）
        """
        high_conf_diffs = []

        for diff in differences:
            parser_token = diff.parser_token

            # 检查弧和标签的置信度
            if (parser_token.arc_confidence is not None and
                parser_token.label_confidence is not None):

                if (parser_token.arc_confidence > threshold and
                    parser_token.label_confidence > threshold):
                    high_conf_diffs.append(diff)

        return high_conf_diffs

    @staticmethod
    def get_low_confidence_differences(differences, threshold=0.9):
        """
        获取传统解析器中低置信度的差异（需要LLM优化）
        """
        low_conf_diffs = []

        for diff in differences:
            parser_token = diff.parser_token

            # 检查置信度
            if (parser_token.arc_confidence is None or
                parser_token.label_confidence is None or
                parser_token.arc_confidence <= threshold or
                parser_token.label_confidence <= threshold):
                low_conf_diffs.append(diff)

        return low_conf_diffs
