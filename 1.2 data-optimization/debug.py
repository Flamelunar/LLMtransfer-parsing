"""
调试脚本：检查数据读取情况
"""

from conllu_parser import read_conllu

# 读取数据
parser_file = '/home16T/ljj/1-biaffine-dataconstruct/1.1 data-generation/Parser_ALT_vi_2000.conllu'
llm_file = '/home16T/ljj/1-biaffine-dataconstruct/1.1 data-generation/gpt_ALT_vi_2000.conllu'

print("读取Parser数据...")
parser_sentences = read_conllu(parser_file)
print(f"读取了 {len(parser_sentences)} 个句子")

if parser_sentences:
    print(f"\n第一个句子有 {len(parser_sentences[0].tokens)} 个词")
    print("前3个词:")
    for i, token in enumerate(parser_sentences[0].tokens[:3]):
        print(f"  {i+1}. id={token.id}, form='{token.form}', head={token.head}, deprel={token.deprel}")

print("\n" + "="*80)
print("读取LLM数据...")
llm_sentences = read_conllu(llm_file)
print(f"读取了 {len(llm_sentences)} 个句子")

if llm_sentences:
    print(f"\n第一个句子有 {len(llm_sentences[0].tokens)} 个词")
    print("前3个词:")
    for i, token in enumerate(llm_sentences[0].tokens[:3]):
        print(f"  {i+1}. id={token.id}, form='{token.form}', head={token.head}, deprel={token.deprel}")

print("\n" + "="*80)
print("比较前5个句子...")
for i in range(min(5, len(parser_sentences), len(llm_sentences))):
    parser_sent = parser_sentences[i]
    llm_sent = llm_sentences[i]

    print(f"\n句子 {i+1}:")
    print(f"  Parser: {len(parser_sent.tokens)} 个词")
    print(f"  LLM: {len(llm_sent.tokens)} 个词")

    if len(parser_sent.tokens) == len(llm_sent.tokens):
        print("  词数相同 ✓")

        # 检查词形是否匹配
        all_match = True
        for j, (p_token, l_token) in enumerate(zip(parser_sent.tokens, llm_sent.tokens)):
            if p_token.form != l_token.form:
                print(f"    词{j+1}不匹配: Parser='{p_token.form}' vs LLM='{l_token.form}'")
                all_match = False

        if all_match:
            print("  所有词形匹配 ✓")
    else:
        print("  词数不同 ✗")
