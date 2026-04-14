"""
CoNLL-U格式解析器
用于读取和解析CoNLL-U格式的依存句法数据
"""

class Token:
    """表示CoNLL-U格式中的一个词元"""
    def __init__(self, line):
        # 先按制表符分割
        parts = line.strip().split('\t')

        # 处理第一列可能包含多词表达的情况
        # 例如: "12 thường" 应该被解析为 id=12, form="thường"
        first_col = parts[0].strip()
        if ' ' in first_col:
            # 可能是 "词ID 词形的一部分"
            col_parts = first_col.split(maxsplit=1)
            try:
                self.id = int(col_parts[0])
                # 第一列的第二部分应该是词形的开始
                # 将它与第二列合并
                if len(col_parts) > 1:
                    parts[1] = col_parts[1] + ' ' + parts[1] if len(parts) > 1 else col_parts[1]
            except ValueError:
                # 如果第一部分不是数字，说明整个是词形
                self.id = int(parts[0])
        else:
            # 标准格式: "词ID"
            self.id = int(first_col)

        self.form = parts[1]
        self.lemma = parts[2]
        self.upos = parts[3]
        self.xpos = parts[4]
        self.feats = parts[5]
        self.head = int(parts[6]) if parts[6] != '_' else 0
        self.deprel = parts[7]
        self.deps = parts[8]
        self.misc = parts[9]

        # 解析置信度分数（如果存在）
        self.arc_confidence = None
        self.label_confidence = None
        if len(parts) > 10:
            try:
                self.arc_confidence = float(parts[10])
                if len(parts) > 11:
                    self.label_confidence = float(parts[11])
            except (ValueError, IndexError):
                pass

    def to_conllu(self, include_confidence=False):
        """转换回CoNLL-U格式"""
        parts = [
            str(self.id),
            self.form,
            self.lemma,
            self.upos,
            self.xpos,
            self.feats,
            str(self.head),
            self.deprel,
            self.deps,
            self.misc
        ]

        if include_confidence and self.arc_confidence is not None:
            parts.append(f"{self.arc_confidence:.8f}")
            if self.label_confidence is not None:
                parts.append(f"{self.label_confidence:.8f}")

        return '\t'.join(parts)

    def get_structure_key(self):
        """获取句法结构的关键信息（用于比较）"""
        return (self.id, self.head, self.deprel)


class Sentence:
    """表示一个句子"""
    def __init__(self):
        self.tokens = []
        self.comments = []

    def add_token(self, token):
        self.tokens.append(token)

    def add_comment(self, comment):
        self.comments.append(comment)

    def to_conllu(self, include_confidence=False):
        """转换回CoNLL-U格式"""
        lines = []
        for comment in self.comments:
            lines.append(comment)
        for token in self.tokens:
            lines.append(token.to_conllu(include_confidence))
        lines.append('')  # 空行分隔句子
        return '\n'.join(lines)

    def get_structure_signature(self):
        """获取句子的句法结构签名"""
        return tuple(token.get_structure_key() for token in self.tokens)

    def get_text(self):
        """获取句子文本"""
        return ' '.join(token.form for token in self.tokens)


def read_conllu(file_path):
    """读取CoNLL-U文件"""
    sentences = []
    current_sentence = Sentence()

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')

            if not line:  # 空行，句子结束
                if current_sentence.tokens:
                    sentences.append(current_sentence)
                    current_sentence = Sentence()
            elif line.startswith('#'):  # 注释行
                current_sentence.add_comment(line)
            else:  # 词元行
                try:
                    token = Token(line)
                    current_sentence.add_token(token)
                except Exception as e:
                    print(f"解析错误: {line}")
                    print(f"错误信息: {e}")

    # 处理最后一个句子
    if current_sentence.tokens:
        sentences.append(current_sentence)

    return sentences


def write_conllu(sentences, file_path, include_confidence=False):
    """写入CoNLL-U文件"""
    with open(file_path, 'w', encoding='utf-8') as f:
        for sentence in sentences:
            f.write(sentence.to_conllu(include_confidence))
            f.write('\n')
