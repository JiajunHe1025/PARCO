# import os

# # 读取文件并提取所有拼音
# def extract_pinyin_from_file(file_path):
#     pinyin_set = set()
#     with open(file_path, 'r') as file:
#         for line in file:
#             # 提取拼音部分（忽略句子ID）
#             pinyin_parts = line.strip().split(' ')[1:]
#             for part in pinyin_parts:
#                 pinyin_set.update(part.split())
#     return pinyin_set

# # 创建词汇表
# def create_vocab(pinyin_set):
#     sorted_pinyin = sorted(pinyin_set)  # 排序以确保一致的索引
#     vocab = {p: i for i, p in enumerate(sorted_pinyin)}
#     return vocab

# # 保存词汇表到文件
# def save_vocab_to_file(vocab, file_path):
#     with open(file_path, 'w') as file:
#         for p, idx in vocab.items():
#             file.write(f"{p} {idx}\n")

# # 主函数
# def main(input_file_path, output_file_path):
#     # 提取拼音并创建词汇表
#     pinyin_set = extract_pinyin_from_file(input_file_path)
#     vocab = create_vocab(pinyin_set)
    
#     # 保存词汇表到文件
#     save_vocab_to_file(vocab, output_file_path)
#     print(f"词汇表已保存到 {output_file_path}")

# # 示例文件路径
# input_file_path = '/data/PARCO_CN/ChineseHP/data/aishell-1/dev/nbest_pinyin.txt'
# output_file_path = '/data/PARCO_CN/ChineseHP/phn.vocab'
# main(input_file_path, output_file_path)

# 给定的拼音序列列表
pinyin_sequences = [
    ['y', 'i', 'd', 'ai', 'l', 'ai'],
    ['zh', 'u', 'h', 'ai', 'sh', 'i'],
    ['x', 'iang', 'g', 'ang'],
    ['c', 'an', 'k', 'ao', 'x', 'iao', 'x', 'i', 'w', 'ang'],
    ['d', 'i', 's', 'i', 'c', 'i', 'j', 'iang'],
    ['x', 'iang', 'g', 'ao', 'd', 'uan'],
    ['y', 'e', 'z', 'ai'],
    ['y', 'i', 'y', 'uan'],
    ['j', 'iao', 'y', 'u', 'h', 'e', 'ch', 'u'],
    ['t', 'i', 'sh', 'eng'],
    ['s', 'ou', 'h', 'u', 'y', 'u', 'l', 'e'],
    ['zh', 'ang', 'g', 'uo', 'w', 'ei'],
    ['j', 'ie', 'q', 'i'],
    ['sh', 'i', 'er', 'ch', 'eng', 'sh', 'i'],
    ['d', 'e', 'h', 'e'],
    ['zh', 'un', 'b', 'ei', 'h', 'ao', 'l', 'e'],
    ['t', 'e', 'l', 'a', 's', 'i'],
    ['zh', 'ong', 'q', 'ing', 'w', 'an', 'b', 'ao'],
    ['zh', 'ong', 'y', 'ang', 'b', 'u'],
    ['l', 'i', 'y', 'ue'],
    ['x', 'in', 'j', 'ian'],
    ['d', 'an', 'w', 'ei'],
    ['d', 'e', 'j', 'i', 'j', 'i', 'x', 'ing'],
    ['zh', 'ang', 'ch', 'ao', 'y', 'ang'],
    ['j', 'un', 'd', 'e', 'j', 'iang', 'b', 'ei'],
    ['sh', 'u', 'c', 'eng'],
    ['b', 'ei', 'j', 'iao', 'y', 'u', 'h', 'e'],
    ['c', 'l', 'uo'],
    ['m', 'en', 'zh', 'eng', 'c', 'e'],
    ['y', 'uan', 'zh', 'i'],
    ['k', 'e', 'ch', 'eng', 'zh', 'i', 'sh', 'eng'],
    ['x', 'in', 'x', 'ia', 'r', 'uo', 'y', 'in'],
    ['d', 'ian', 's', 'i', 'q', 'i'],
    ['j', 'in', 'sh', 'i', 'd', 'e', 'j', 'i'],
    ['x', 'i', 'j', 'ie'],
    ['m', 'ei', 'g', 'uang', 'k', 'e', 'j', 'i'],
    ['g', 'e', 'l', 'i', 'g', 'ong', 's', 'i'],
    ['c', 'eng', 'ai', 'y', 'un'],
    ['w', 'ei', 'l', 'e', 'h', 'ai'],
    ['zh', 'i', 'l', 'ing'],
    ['s', 'i', 'q', 'i', 'f', 'en'],
    ['zh', 'u', 'h', 'ai', 'g', 'ong', 'zh', 'eng', 'ch', 'u'],
    ['m', 'ian', 'd', 'e', 'j', 'i', 'j', 'i'],
    ['d', 'e', 'g', 'u', 'k', 'e', 'sh', 'i'],
    ['j', 'iang', 'x', 'u'],
    ['zh', 'uan', 'sh', 'i', 'p', 'ai', 's', 'an'],
    ['m', 'ian', 'w', 'ai']
]

# 展平所有拼音序列为一个列表
flattened_list = [item for sublist in pinyin_sequences for item in sublist]

# 使用集合去重，并计算唯一拼音的数量
unique_pinyins = set(flattened_list)
unique_count = len(unique_pinyins)

print(f"唯一拼音: {unique_pinyins}")
print(f"唯一拼音的数量: {unique_count}")