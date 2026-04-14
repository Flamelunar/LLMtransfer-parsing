"""
词对齐模块
用于对齐不同分词策略的句子
"""

class TokenAlignment:
    """词对齐结果"""
    def __init__(self):
        self.parser_to_llm = {}  # parser词ID -> LLM词ID列表
        self.llm_to_parser = {}  # LLM词ID -> parser词ID
        self.is_aligned = False

    def add_mapping(self, parser_id, llm_ids):
        """添加对齐映射"""
        self.parser_to_llm[parser_id] = llm_ids
        for llm_id in llm_ids:
            self.llm_to_parser[llm_id] = parser_id


def align_sentences(parser_sent, llm_sent):
    """
    对齐两个句子的词
    返回: TokenAlignment对象
    """
    alignment = TokenAlignment()

    # 获取两个句子的词形序列
    parser_forms = [token.form for token in parser_sent.tokens]
    llm_forms = [token.form for token in llm_sent.tokens]

    # 将parser的多词表达展开
    parser_expanded = []
    parser_id_map = []  # 记录每个展开的词对应的原始parser词ID

    for i, form in enumerate(parser_forms):
        words = form.split()
        for word in words:
            parser_expanded.append(word)
            parser_id_map.append(i + 1)  # 词ID从1开始

    # 检查展开后是否匹配
    if len(parser_expanded) != len(llm_forms):
        # 长度不匹配，无法对齐
        return alignment

    # 检查每个词是否匹配
    for i, (p_word, l_word) in enumerate(zip(parser_expanded, llm_forms)):
        if p_word != l_word:
            # 词形不匹配，无法对齐
            return alignment

    # 创建对齐映射
    for llm_id, parser_id in enumerate(parser_id_map, start=1):
        if parser_id not in alignment.parser_to_llm:
            alignment.parser_to_llm[parser_id] = []
        alignment.parser_to_llm[parser_id].append(llm_id)
        alignment.llm_to_parser[llm_id] = parser_id

    alignment.is_aligned = True
    return alignment


def get_aligned_structure(parser_token, llm_tokens, alignment):
    """
    获取对齐后的LLM结构
    对于parser的一个词（可能是多词表达），返回对应的LLM词列表的结构
    """
    parser_id = parser_token.id

    if parser_id not in alignment.parser_to_llm:
        return None

    llm_ids = alignment.parser_to_llm[parser_id]

    # 获取对应的LLM词
    aligned_llm_tokens = []
    for llm_id in llm_ids:
        for token in llm_tokens:
            if token.id == llm_id:
                aligned_llm_tokens.append(token)
                break

    return aligned_llm_tokens
