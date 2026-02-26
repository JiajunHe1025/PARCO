import random
from collections import defaultdict
from pypinyin import lazy_pinyin, Style
from pypinyin.style._utils import get_initials, get_finals
import json



class ChinesePhoneticPerturbator:
    def __init__(self, vocab_path):
        self.py2chars = defaultdict(set)
        chars = self.load_vocab_chars(vocab_path)

        for ch in chars:
            py_list = lazy_pinyin(ch, style=Style.TONE3, errors='ignore') # 带声调
            # py_list = lazy_pinyin(ch, style=Style.NORMAL, errors='ignore')  # 不带声调

            if not py_list:
                continue
            py = py_list[0]
            self.py2chars[py].add(ch)
        self.py2chars = {k: list(v) for k, v in self.py2chars.items()}

        # 拼音扰动规则（含声母+韵母，考虑声调）
        rules = """
        zh z
        ch c
        sh s
        z zh
        c ch
        s sh
        l n
        n l
        in ing
        ing in
        en eng
        eng en
        ai ei
        ei ai
        ao ou
        ou ao
        j q
        q j
        x s
        b p
        d t
        g k
        u v
        uan uang
        ian iang
        ui uei
        iao ia
        an ang
        en eng
        e a
        i e
        n ng
        """
        self.pinyin_rules = self._parse_rules(rules)

    def load_vocab_chars(self, vocab_path):
        chars = []
        with open(vocab_path, encoding='utf8') as f:
            for line in f:
                ch = line.strip().split()[0]
                if len(ch) == 1 and '\u4e00' <= ch <= '\u9fff':
                    chars.append(ch)
        return chars

    def _parse_rules(self, raw_rules):
        rules = defaultdict(set)
        for line in raw_rules.strip().split("\n"):
            src, tgt = line.strip().split()
            rules[src].add(tgt)
            rules[tgt].add(src)
        return {k: list(v) for k, v in rules.items()}

    def get_similar_pinyins(self, syllable):
        tone = ''
        # 解析音节（含声调）为 (声母, 韵母+tone)
        # if syllable[-1].isdigit():
        #     # tone = syllable[-1]
        #     tone = str(random.randint(1,4))
        #     syllable = syllable[:-1]
        # ------受控扰动-------
        if syllable[-1].isdigit():
            orig_tone = int(syllable[-1])
            tone_candidates = [t for t in range(1, 5) if t != orig_tone]
            tone = str(random.choice(tone_candidates))
            syllable = syllable[:-1]
        # ------受控扰动-------
        ini = get_initials(syllable, strict=False)
        fin = get_finals(syllable, strict=False)

        ini_alts = self.pinyin_rules.get(ini, []) if ini else ['']
        fin_alts = self.pinyin_rules.get(fin, []) if fin else ['']

        ini_alts = [ini] + ini_alts
        fin_alts = [fin] + fin_alts

        return list(set(alt_ini + alt_fin + tone for alt_ini in ini_alts for alt_fin in fin_alts))

    def get_similar_pronunciation_candidates(self, word, max_per_char=3):
        candidates = []
        py_list = lazy_pinyin(word, style=Style.TONE3, errors='ignore')     # 带声调
        # py_list = lazy_pinyin(word, style=Style.NORMAL, errors='ignore')  # 不带声调

        for idx, py in enumerate(py_list):
            similar_pys = self.get_similar_pinyins(py)
            sim_chars = []
            for sim_py in similar_pys:
                sim_chars.extend([
                    c for c in self.py2chars.get(sim_py, []) if c != word[idx]
                ])

            if sim_chars:
                candidates.append(random.sample(sim_chars, min(len(sim_chars), max_per_char)))
            else:
                candidates.append([word[idx]])  # fallback

        return candidates

    def generate_perturbations(self, word, num_samples=5):
        candidates = self.get_similar_pronunciation_candidates(word)
        if not candidates:
            return []

        perturbations = set()
        for _ in range(num_samples * 3):
            new_word = ''.join(random.choice(candidates[i]) for i in range(len(word)))
            if new_word != word:
                perturbations.add(new_word)
            if len(perturbations) >= num_samples:
                break
        return list(perturbations)

    def generate_partial_perturbations(self, word, num_samples=5):
        candidates_per_char = self.get_similar_pronunciation_candidates(word)
        if not candidates_per_char or len(candidates_per_char) != len(word):
            return []

        perturbations = set()
        for _ in range(num_samples * 5):
            # n_perturb = random.randint(1, len(word))
            # perturb_indices = set(random.sample(range(len(word)), n_perturb))
            n_perturb = random.randint(1, len(word) - 1)  # 不扰动第一个字
            perturb_indices = set(random.sample(range(1, len(word)), n_perturb))
            new_chars = list(word)

            for i in range(len(word)):
                if i in perturb_indices:
                    choices = [c for c in candidates_per_char[i] if c != word[i]]
                    if choices:
                        new_chars[i] = random.choice(choices)

            new_word = ''.join(new_chars)
            if new_word != word:
                perturbations.add(new_word)
            if len(perturbations) >= num_samples:
                break

        return list(perturbations)

# ==== 使用方法 ====
# ====== 路径设置 ======
vocab_path = "/data/ASR/PARCO/data_to_upload/aishell_vocab/test_ne.vocab"
char_vocab_path = "/data/ASR/PARCO/data_to_upload/aishell_vocab/char.vocab"
output_path = "/data/ASR/PARCO/data_to_upload/aishell_vocab/test_ne_with_neg1_new.vocab"

# ====== 初始化扰动器 ======
perturbator = ChinesePhoneticPerturbator(char_vocab_path)

# ====== 加载原始 JSON 实体词典 ======
with open(vocab_path, "r", encoding="utf8") as f:
    vocab_dict = json.load(f)

new_vocab_dict = dict(vocab_dict)  # 拷贝原始词典
next_id = max(new_vocab_dict.values()) + 1  # 新ID从最大ID+1开始

# ====== 添加每个实体的一个扰动项 ======
for entity in vocab_dict.keys():
    perturbs = perturbator.generate_partial_perturbations(entity, num_samples=1)
    if perturbs:
        perturbed_entity = perturbs[0]
        if perturbed_entity not in new_vocab_dict:
            new_vocab_dict[perturbed_entity] = next_id
            next_id += 1

# ====== 保存为 JSON 格式，单行形式 ======
with open(output_path, "w", encoding="utf8") as f:
    json.dump(new_vocab_dict, f, ensure_ascii=False)