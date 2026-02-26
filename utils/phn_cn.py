from pypinyin import pinyin, Style

"""
拼音的声母和韵母
"""
# 声母列表
initials = {'b', 'c', 'ch', 'd', 'f', 'g', 'h', 'j', 'k', 'l', 'm', 'n', 'p', 
            'q', 'r', 's', 'sh', 't', 'w', 'x', 'y', 'z', 'zh'}
# 韵母列表
finals = {'a', 'ai', 'an', 'ang', 'ao', 'e', 'ei', 'en', 'eng', 'er', 'i', 
          'ia', 'ian', 'iang', 'iao', 'ie', 'in', 'ing', 'iong', 'iu', 'o', 
          'ong', 'ou', 'u', 'ua', 'uai', 'uan', 'uang', 'ue', 'ui', 'un', 
          'uo', 'v', 've'}

# 分割拼音为声母和韵母
def split_pinyin(syllable):
    for i in range(2, 0, -1):  # 先检查2个字母的声母，再检查1个字母的声母
        if syllable[:i] in initials:
            return syllable[:i], syllable[i:]
    return '', syllable  # 如果没有匹配声母，默认为整个拼音为韵母

# 格式化单个实体的拼音，将声母和韵母分开并放入列表中
def format_pinyin(pinyin_list):
    result = []
    for syllable in pinyin_list:
        result.extend(split_pinyin(syllable[0]))  # 将每个音节的声母和韵母分开并加入列表
    return [item for item in result if item]  # 过滤掉空字符串

# 主函数：处理实体列表并输出拼音序列
def get_pinyin_for_entities(entities):
    # pinyin_sequences = [format_pinyin(pinyin(entity, style=Style.NORMAL)) for entity in entities] # 不带声调的拼音
    pinyin_sequences = [format_pinyin(pinyin(entity, style=Style.TONE3)) for entity in entities] # 带声调的拼音
    return [item for sublist in pinyin_sequences for item in sublist]  # 展平结果
