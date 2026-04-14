src_path = "/home/ljj/3-biaffine-LLM/data/ALT/data_my.txt"
tgt_path = "/home/ljj/3-biaffine-LLM/data/ALT/my-Myanmar(Burmese).txt"

with open(src_path, "r", encoding="utf-8") as src,\
    open(tgt_path, "w", encoding="utf-8") as tgt:
        lines = src.readlines()
        for line in lines:
            
            elements = line.strip().split("\t")
            newline = "\t".join(elements[1:])  # 选择第1个到最后一个元素
            tgt.write(newline+"\n")
            
            