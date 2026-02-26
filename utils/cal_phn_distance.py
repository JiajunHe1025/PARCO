import json
import numpy as np
from heapq import nsmallest
from pypinyin import pinyin, Style, lazy_pinyin

def split_pinyin_to_initial_final(word):
    """
    将词语转换为 [声母, 韵母] 序列，用于更细粒度比较。
    返回的格式例如：[['ch', 'en'], ['g', 'uan'], ['x', 'i']]
    """
    initials = lazy_pinyin(word, style=Style.INITIALS, strict=False)
    finals = lazy_pinyin(word, style=Style.FINALS, strict=False)
    return [[i, f] for i, f in zip(initials, finals)]

def flatten(seq):
    """把二维拼音序列 [['ch','en'], ['g','uan']] 展平为 ['ch','en','g','uan']"""
    return [s for pair in seq for s in pair]

def edit_distance(seq1, seq2):
    """计算两个序列的 Levenshtein 编辑距离"""
    m, n = len(seq1), len(seq2)
    dp = np.zeros((m + 1, n + 1), dtype=int)
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if seq1[i - 1] == seq2[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1,
                           dp[i][j - 1] + 1,
                           dp[i - 1][j - 1] + cost)
    return dp[m][n]

def find_top_phoneme_neighbors_by_index(vocab_path, target_index, top_k=5, verbose=True):
    with open(vocab_path, "r") as f:
        word2idx = json.load(f)
    idx2word = {idx: word for word, idx in word2idx.items()}

    if target_index not in idx2word:
        raise ValueError(f"索引 {target_index} 不在词典中")

    target_word = idx2word[target_index]
    target_pinyin = flatten(split_pinyin_to_initial_final(target_word))

    entity2pinyin = {word: flatten(split_pinyin_to_initial_final(word)) for word in word2idx}

    distances = []
    for word, pinyin_seq in entity2pinyin.items():
        idx = word2idx[word]
        if idx == target_index:
            continue
        dist = edit_distance(target_pinyin, pinyin_seq)
        distances.append((idx, word, dist))

    top_neighbors = nsmallest(top_k, distances, key=lambda x: x[2])

    if verbose:
        print(f"\n目标实体 index={target_index}, word='{target_word}', pinyin={target_pinyin}")
        print(f"Top-{top_k} 最相近拼音邻居（按声母韵母级别）：")
        for idx, word, dist in top_neighbors:
            print(f"- ({idx:3d}) {word:20} | distance = {dist:2d} | pinyin = {entity2pinyin[word]}")

    return [idx for idx, _, _ in top_neighbors]


def find_top_phoneme_neighbors_by_index_ne_lst(ne_lst, target_index, top_k=5, verbose=True):
    """
    给定中文实体列表和目标实体索引，返回拼音相似的 Top-K 邻居索引
    """
    # 构建索引映射
    word2idx = {word: idx for idx, word in enumerate(ne_lst)}
    idx2word = {idx: word for idx, word in enumerate(ne_lst)}

    if target_index not in idx2word:
        raise ValueError(f"索引 {target_index} 不在列表中")

    target_word = idx2word[target_index]
    target_pinyin = flatten(split_pinyin_to_initial_final(target_word))

    # 所有词的拼音序列
    entity2pinyin = {
        word: flatten(split_pinyin_to_initial_final(word))
        for word in word2idx
    }

    # 计算编辑距离
    distances = []
    for word, pinyin_seq in entity2pinyin.items():
        idx = word2idx[word]
        if idx == target_index:
            continue
        dist = edit_distance(target_pinyin, pinyin_seq)
        distances.append((idx, word, dist))

    # 取 top-k 最相近项
    top_neighbors = nsmallest(top_k, distances, key=lambda x: x[2])

    if verbose:
        print(f"\n目标实体 index={target_index}, word='{target_word}', pinyin={target_pinyin}")
        print(f"Top-{top_k} 最相近拼音邻居（按声母+韵母）：")
        for idx, word, dist in top_neighbors:
            print(f"- ({idx:3d}) {word:20} | distance = {dist:2d} | pinyin = {entity2pinyin[word]}")

    return [idx for idx, _, _ in top_neighbors]

# # # 示例用法（取消注释后可使用）
# vocab_path = "/data/PARCO_CN/data_to_upload/aishell_vocab/test_ne.vocab"
# target_index = 669
# similar_entities = find_top_phoneme_neighbors_by_index(vocab_path, target_index, top_k=5, verbose=True)
# print(similar_entities)