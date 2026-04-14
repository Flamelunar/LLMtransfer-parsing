import jieba
"""
   https://github.com/fxsjy/jieba 
"""

src_path = "/home/ljj/3-biaffine-LLM/data/ALT-raw/zh-Chinese(Simplified Chinese).txt"
tgt_path = "/home/ljj/3-biaffine-LLM/data/ALT-segment/zh-Chinese(Simplified Chinese).txt"

with open(src_path, "r", encoding="utf-8") as src,\
    open(tgt_path, "w", encoding="utf-8") as tgt:
        lines = src.readlines()
        for line in lines:
            line = line.strip()
            seg_list = jieba.cut(line, cut_all=False)
            newline = "\t".join(seg_list) # 精确模式
            print(newline)  # 打印调试信息
            tgt.write(newline + "\n")



