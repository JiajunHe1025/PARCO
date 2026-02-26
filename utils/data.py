import random
import math
import torch
import torchaudio as ta
import re
from utils.process import read_json, read_symbol_table, build_ner_vocab, read_context_table
from supar.utils.fn import pad
from supar.utils.field import SubwordField
import os
import json
import pyopenjtalk
from pypinyin import pinyin, Style

from utils.CN_Perturbator import ChinesePhoneticPerturbator
vocab_path = "/data/ASR/PARCO/data_to_upload/aishell_vocab/char.vocab"
perturbator = ChinesePhoneticPerturbator(vocab_path)


# --------------- for pinyin ----------------
"""
拼音的声母和韵母
目前没考虑音调和多音词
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
    pinyin_sequences = [format_pinyin(pinyin(entity, style=Style.NORMAL)) for entity in entities] # 不带声调的拼音
    # pinyin_sequences = [pinyin(entity, style=Style.TONE2) for entity in entities] # 带声调的拼音
    return [item for sublist in pinyin_sequences for item in sublist]  # 展平结果


# 带声调的拼音处理
from pypinyin import pinyin, Style

# 声母集合
initials = {'b', 'c', 'ch', 'd', 'f', 'g', 'h', 'j', 'k', 'l', 'm', 'n', 'p',
            'q', 'r', 's', 'sh', 't', 'w', 'x', 'y', 'z', 'zh'}

# 将拼音（含声调）拆分为 (声母, 韵母+声调)
def split_pinyin_with_tone(syllable):
    for i in range(2, 0, -1):
        if syllable[:i] in initials:
            return syllable[:i], syllable[i:]
    return '', syllable

# 将单个实体转换为带声调的拼音声母+韵母序列
def format_pinyin_with_tone(pinyin_list):
    result = []
    for syllable in pinyin_list:
        ini, fin = split_pinyin_with_tone(syllable[0])
        if ini:
            result.append(ini)
        if fin:
            result.append(fin)
    return result

# 主函数：接受实体列表，返回拼音片段序列（声母、韵母+声调）
def get_pinyin_for_entities(entities):
    # pinyin_sequences = [format_pinyin(pinyin(entity, style=Style.NORMAL)) for entity in entities] # 不带声调的拼音
    pinyin_sequences = [format_pinyin_with_tone(pinyin(entity, style=Style.TONE3, strict=False)) for entity in entities]
    return [item for sublist in pinyin_sequences for item in sublist]  # 展平
# --------------- for pinyin ----------------

per_regex = '\[.+?\]'
loc_regex = '\(.+?\)'
org_regex = '\<.+?\>'

def process_audio(audio_file, segment_length_sec=10, tgt_sample_rate=16000, tmp_dir = "tmp_dir"):
    if not os.path.exists(tmp_dir):
        os.mkdir(tmp_dir)
    waveform, sample_rate = ta.load(audio_file)
    # resample to 16k
    resampler = ta.transforms.Resample(orig_freq=sample_rate, new_freq=tgt_sample_rate)
    waveform = resampler(waveform)
    sample_rate = tgt_sample_rate

    # split
    segment_length_samples = int(sample_rate * segment_length_sec)
    num_segments = (waveform.size(1) + segment_length_samples - 1) // segment_length_samples
    segments = []
    for i in range(num_segments):
        start = i * segment_length_samples
        end = min((i + 1) * segment_length_samples, waveform.size(1))
        segment = waveform[:, start:end]
        segments.append(segment)
    
    jsonl_file_path = os.path.join(tmp_dir, "segs.jsonl")
    data = []
    for i, segment in enumerate(segments):
        ta.save(os.path.join(tmp_dir, f'segment_{i}.wav'), segment, tgt_sample_rate)
        key = f"segment_{i}"
        wav = os.path.join(tmp_dir, f'segment_{i}.wav')
        txt = "sudo-txt"
        data.append({"key":key,
                     "wav":wav,
                     "txt":txt,
                     "ne_lst":[]
                     })
    with open(jsonl_file_path, "w", encoding="utf8") as f:
        for dic in data:
            f.write(json.dumps(dic, ensure_ascii=False)+"\n")
    
    return jsonl_file_path

def make_ne_vocab_file(input_s, input_type, tmp_dir="tmp_dir"):
    if not os.path.exists(tmp_dir):
        os.mkdir(tmp_dir)

    if input_type == "File":
        dic = {}
        with open(input_s, "r", encoding="utf8") as f:
            for line in f.readlines():
                if len(line) == 0:
                    continue
                word = line.strip()
                if word not in dic:
                    dic[word] = len(dic)
        file_path = os.path.join(tmp_dir, "tmp_ne_vocab.json")
        with open(file_path, "w", encoding="utf8") as f:
            json.dump(dic, f, ensure_ascii=False)
        return file_path
    else:
        assert type(input_s) == str
        dic = {}
        if "," in input_s:
            for word in input_s.strip().split(","):
                word = word.strip()
                if len(word) == 0:
                    continue
                if word not in dic:
                    dic[word] = len(dic)
        elif "，" in input_s:
            for word in input_s.strip().split("，"):
                word = word.strip()
                if len(word) == 0:
                    continue
                if word not in dic:
                    dic[word] = len(dic)
        else:
            # only one
            word = input_s.strip()
            dic[word] = 0
        file_path = os.path.join(tmp_dir, "tmp_ne_vocab.json")
        with open(file_path, "w", encoding="utf8") as f:
            json.dump(dic, f, ensure_ascii=False)
        return file_path



class Dataset(torch.utils.data.Dataset):
    def __init__(self, json_file, char_dict_file, num_mel_bins=80, frame_length=25, frame_shift=10, max_frame_num=100000, speed_perturb=False, spec_aug=False, bert_tokenizer=None, e2ener=False, use_same_tokenizer=False, add_context=False, add_ne_feat=False, nelabel_dict_file=None, add_bert_feat=False) -> None:
        super().__init__()
        self.num_mel_bins = num_mel_bins
        self.frame_length = frame_length
        self.frame_shift = frame_shift
        self.max_frame_num = max_frame_num
        self.data = read_json(json_file)
        self.char_dict = read_symbol_table(char_dict_file)
        self.speed_perturb = speed_perturb
        self.spec_aug = spec_aug
        self.bert_tokenizer = bert_tokenizer
        self.e2ener = e2ener
        self.use_same_tokenizer = use_same_tokenizer
        self.add_context = add_context
        self.add_ne_feat = add_ne_feat
        self.add_bert_feat = add_bert_feat

        if self.add_ne_feat:
            assert nelabel_dict_file is not None
            self.nelabel_dict = read_symbol_table(nelabel_dict_file)
            self.O_idx = self.nelabel_dict['O']

        if self.bert_tokenizer is not None:
            self.word_field = SubwordField('bert', pad=self.bert_tokenizer.pad_token, unk=self.bert_tokenizer.unk_token, bos=self.bert_tokenizer.cls_token, eos=self.bert_tokenizer.sep_token, fix_len=10, tokenize=self.bert_tokenizer.tokenize)
            self.word_field.vocab = self.bert_tokenizer.get_vocab()

    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        audio_path = self.data[index]["wav"]
        waveform, sample_frequency = ta.load(audio_path)

        # speed_pertrub
        if self.speed_perturb:
            speeds = [0.9, 1.0, 1.1]
            speed = random.choice(speeds)
            if speed != 1.0:
                waveform, _ = ta.sox_effects.apply_effects_tensor(
                waveform, sample_frequency,
                [['speed', str(speed)], ['rate', str(sample_frequency)]])
        
        # compute fbank
        waveform = waveform * (1 << 15)
        mat = ta.compliance.kaldi.fbank(waveform, num_mel_bins=self.num_mel_bins, frame_length=self.frame_length, frame_shift=self.frame_shift,
                                    dither=0.1, energy_floor=0.0, sample_frequency=sample_frequency)
        # spec_aug
        if self.spec_aug:
            num_t_mask, num_f_mask, max_t, max_f = 2, 2, 50, 10
            y = mat.clone().detach()
            max_frames = y.size(0)
            max_freq = y.size(1)
            # time mask
            # that is turning some frame to zero
            for i in range(num_t_mask):
                start = random.randint(0, max_frames - 1)
                length = random.randint(1, max_t)
                end = min(max_frames, start + length)
                y[start:end, :] = 0

            # freq mask
            for i in range(num_f_mask):
                start = random.randint(0, max_freq - 1)
                length = random.randint(1, max_f)
                end = min(max_freq, start + length)
                y[:, start:end] = 0
        else:
            y = mat
        
        # frame sample to max_frame_num
        raw_frame_num = y.size(0)
        if raw_frame_num > self.max_frame_num:
            sample_rate = raw_frame_num / self.max_frame_num
            selected_idx = torch.tensor([i for i in range(raw_frame_num) if math.floor(i % sample_rate) == 0], dtype=torch.long)
            y = torch.index_select(y, 0, selected_idx)

        if not self.e2ener:
            sentence = self.data[index]["txt"]
        else:
            sentence = self.data[index]["ner_txt"]
        label, tokens = self.tokenize_for_asr(sentence)
        if not self.use_same_tokenizer:
            label = torch.tensor(label, dtype=torch.long)
        else:
            label = self.word_field.transform([tokens])[0][1:-1].squeeze(-1)
        
        key = self.data[index]["key"]

        if self.bert_tokenizer is not None and self.add_bert_feat:
            bert_input = self.word_field.transform([tokens])[0][1:-1]
        else:
            bert_input = None

        if self.add_context:
            need_att_mask = self.build_need_att_mask(sentence)
        else:
            need_att_mask = None

        if self.add_ne_feat:
            bio_lst = self.data[index]["bio_lst"]
            bio_lst = [self.nelabel_dict[item] for item in bio_lst]
            bio_tensor = torch.tensor(bio_lst, dtype=torch.long)
        else:
            bio_tensor = None

        return y, label, key, bert_input, need_att_mask, bio_tensor

    def build_need_att_mask(self, sentence, add_bos=True):
        if add_bos:
            mask = [0] * (len(sentence)+1)
            sentence = '#' + sentence
        else:
            mask = [0] * len(sentence)
        mask = torch.tensor(mask)

        per_intervals = [(item.span()[0], item.span()[1]-2) for item in re.finditer(per_regex, sentence)]
        loc_intervals = [(item.span()[0], item.span()[1]-2) for item in re.finditer(loc_regex, sentence)]
        org_intervals = [(item.span()[0], item.span()[1]-2) for item in re.finditer(org_regex, sentence)]

        for st, ed in per_intervals+loc_intervals+org_intervals:
            mask[st:ed+1] = 1
        
        return mask

    def tokenize_for_asr(self, sentence):
        label = []
        tokens = []
        for ch in sentence:
            if ch == ' ':
                ch = "▁"
            tokens.append(ch)
        for ch in tokens:
            if ch in self.char_dict:
                label.append(self.char_dict[ch])
            elif '<unk>' in self.char_dict:
                label.append(self.char_dict['<unk>'])
            else:
                raise KeyError
        return label, tokens

def collate_fn(batch):
    audio_feat = pad([instance[0] for instance in batch])
    audio_feat_length = torch.tensor([instance[0].size(0) for instance in batch],
                                    dtype=torch.int32)
    asr_target = pad([instance[1] for instance in batch], padding_value=-1)
    asr_target_length = torch.tensor([instance[1].size(0) for instance in batch],
                                    dtype=torch.int32)
    keys = [instance[2] for instance in batch]
    
    curr_bert = batch[0][3]

    if batch[0][4] is not None:
        need_att_mask = pad([instance[4] for instance in batch], padding_value=0)
        need_att_mask = need_att_mask.bool()
    else:
        need_att_mask = None

    if curr_bert is not None:
        bert_pad_idx = 0
        bert_input = pad([instance[3] for instance in batch], padding_value=bert_pad_idx)
    else:
        bert_input = None
    
    if batch[0][5] is not None:
        bio_tensor = pad([instance[5] for instance in batch], padding_value=-1)
    else:
        bio_tensor = None

    return {'audio_feat': audio_feat,
            'asr_target': asr_target,
            'audio_feat_length': audio_feat_length,
            'asr_target_length': asr_target_length,
            'keys': keys,
            'need_att_mask': need_att_mask,
            'bio_ne': bio_tensor,
            'bert_input': bert_input}


class NERDataset(torch.utils.data.Dataset):
    def __init__(self, json_file, char_dict_file, if_flat, if_build_ner_vocab=True, ner_vocab=None, num_mel_bins=80, speed_perturb=False, spec_aug=False, bert_tokenizer=None, use_same_tokenizer=False) -> None:
        super().__init__()
        self.num_mel_bins = num_mel_bins
        self.data = read_json(json_file, if_flat)
        # <black> = 0, <unk> = 1, <sos/eos> = 4232
        self.char_dict = read_symbol_table(char_dict_file)
        self.speed_perturb = speed_perturb
        self.spec_aug = spec_aug
        self.bert_tokenizer = bert_tokenizer
        self.use_same_tokenizer = use_same_tokenizer
        if self.bert_tokenizer is not None:
            self.word_field = SubwordField('bert',
                                    pad=self.bert_tokenizer.pad_token,
                                    unk=self.bert_tokenizer.unk_token,
                                    bos=self.bert_tokenizer.cls_token,
                                    eos=self.bert_tokenizer.sep_token,
                                    fix_len=10,
                                    tokenize=self.bert_tokenizer.tokenize)
            self.word_field.vocab = self.bert_tokenizer.get_vocab()

        if if_build_ner_vocab:
            self.ner_vocab = build_ner_vocab(self.data)
        else:
            self.ner_vocab = ner_vocab

    def __len__(self):
        return len(self.data)

    def get_ner(self, index):
        # based on words
        """
        sentence: 我是苏州人 -> [BOS] 我 是 苏 州 人 [EOS]
        ner_labels: [[None, None, None, None, None, None],
                     [None, None, None, None, None, None],
                     [None, None, None, None, None, None],
                     [None, None, None, None, LOC, None],
                     [None, None, None, LOC, None, None],
                     [None, None, None, None, None, None],
                     [None, None, None, None, None, None],
                    ]
        """
        real_char_num = len(self.data[index]['sentence'])
        # plus bos and eos
        char_num = real_char_num + 2
        null_label_idx = len(self.ner_vocab)
        # row: end; column: start
        ner_labels = [[null_label_idx] * char_num for i in range(char_num)]

        dic = self.data[index]
        for ner in dic['entity']:
            st, ed, label = ner[0], ner[1], ner[3]
            ner_labels[ed][st+1] = self.ner_vocab[label]
        # lower triangular
        return ner_labels
    
    def tokenize_for_asr(self, sentence):
        label = []
        tokens = []
        for ch in sentence:
            if ch == ' ':
                ch = "▁"
            tokens.append(ch)
        for ch in tokens:
            if ch in self.char_dict:
                label.append(self.char_dict[ch])
            elif '<unk>' in self.char_dict:
                label.append(self.char_dict['<unk>'])
            else:
                raise KeyError
        return label, tokens

    def __getitem__(self, index):
        try:
            audio_path = self.data[index]["wav"]
        except KeyError:
            audio_path = self.data[index]["audio"]
        waveform, sample_frequency = ta.load(audio_path)

        # speed_pertrub
        if self.speed_perturb:
            speeds = [0.9, 1.0, 1.1]
            speed = random.choice(speeds)
            if speed != 1.0:
                waveform, _ = ta.sox_effects.apply_effects_tensor(
                waveform, sample_frequency,
                [['speed', str(speed)], ['rate', str(sample_frequency)]])
        
        # compute fbank
        waveform = waveform * (1 << 15)
        mat = ta.compliance.kaldi.fbank(waveform, num_mel_bins=self.num_mel_bins, frame_length=25, frame_shift=10,
                                    dither=0.1, energy_floor=0.0, sample_frequency=sample_frequency)
        
        # spec_aug
        if self.spec_aug:
            num_t_mask, num_f_mask, max_t, max_f = 2, 2, 50, 10
            y = mat.clone().detach()
            max_frames = y.size(0)
            max_freq = y.size(1)
            # time mask
            # that is turning some frame to zero
            for i in range(num_t_mask):
                start = random.randint(0, max_frames - 1)
                length = random.randint(1, max_t)
                end = min(max_frames, start + length)
                y[start:end, :] = 0

            # freq mask
            for i in range(num_f_mask):
                start = random.randint(0, max_freq - 1)
                length = random.randint(1, max_f)
                end = min(max_freq, start + length)
                y[:, start:end] = 0
        else:
            y = mat
        
        try:
            sentence = self.data[index]["txt"]
        except KeyError:
            sentence = self.data[index]["sentence"]
        label, tokens = self.tokenize_for_asr(sentence)
        if not self.use_same_tokenizer:
            label = torch.tensor(label, dtype=torch.long)
        else:
            label = self.word_field.transform([tokens])[0][1:-1].squeeze(-1)
        
        try:
            key = self.data[index]["key"]
        except KeyError:
            key = None

        if self.bert_tokenizer is not None:
            bert_input = self.word_field.transform([tokens])[0]
        else:
            bert_input = None
        
        # get ner labels
        ner_tensor = torch.tensor(self.get_ner(index))
        return y, label, key, bert_input, ner_tensor

def ner_collate_fn(batch):
    audio_feat = pad([instance[0] for instance in batch])
    audio_feat_length = torch.tensor([instance[0].size(0) for instance in batch],
                                    dtype=torch.int32)
    asr_target = pad([instance[1] for instance in batch], padding_value=-1)
    asr_target_length = torch.tensor([instance[1].size(0) for instance in batch],
                                    dtype=torch.int32)
    keys = [instance[2] for instance in batch]
    ner_labels = pad([instance[4] for instance in batch], padding_value=-1)
    
    curr_bert = batch[0][3]
    if curr_bert is not None:
        bert_pad_idx = 0
        bert_input = pad([instance[3] for instance in batch], padding_value=bert_pad_idx)
        return {'audio_feat': audio_feat,
                'asr_target': asr_target,
                'audio_feat_length': audio_feat_length,
                'asr_target_length': asr_target_length,
                'keys': keys,
                'bert_input': bert_input,
                'ner': ner_labels}
    
    return {'audio_feat': audio_feat,
                'asr_target': asr_target,
                'audio_feat_length': audio_feat_length,
                'asr_target_length': asr_target_length,
                'keys': keys,
                'ner': ner_labels}
 
class BartSeq2SeqDataset(torch.utils.data.Dataset):
    def __init__(self, 
                json_file,
                num_mel_bins=80, 
                frame_length=25,
                frame_shift=10,
                max_frame_num=512,
                speed_perturb=False, 
                spec_aug=False, 
                bart_tokenizer=None, 
                e2ener=False) -> None:
        """
        in fnlp/bart-base-chinese, the tokenizer is same as bert-base-chinese
        """
        super().__init__()
        self.num_mel_bins = num_mel_bins
        self.frame_length = frame_length
        self.frame_shift = frame_shift
        self.max_frame_num = max_frame_num
        self.data = read_json(json_file)
        self.speed_perturb = speed_perturb
        self.spec_aug = spec_aug
        self.bart_tokenizer = bart_tokenizer
        self.e2ener = e2ener
        if self.bart_tokenizer is not None:
            self.word_field = SubwordField('bart',
                                    pad=self.bart_tokenizer.pad_token,
                                    unk=self.bart_tokenizer.unk_token,
                                    bos=self.bart_tokenizer.cls_token,
                                    eos=self.bart_tokenizer.sep_token,
                                    fix_len=10,
                                    tokenize=self.bart_tokenizer.tokenize)
            self.word_field.vocab = self.bart_tokenizer.get_vocab()
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        audio_path = self.data[index]["wav"]
        waveform, sample_frequency = ta.load(audio_path)

        # speed_pertrub
        if self.speed_perturb:
            speeds = [0.9, 1.0, 1.1]
            speed = random.choice(speeds)
            if speed != 1.0:
                waveform, _ = ta.sox_effects.apply_effects_tensor(
                waveform, sample_frequency,
                [['speed', str(speed)], ['rate', str(sample_frequency)]])
        
        # compute fbank
        waveform = waveform * (1 << 15)
        mat = ta.compliance.kaldi.fbank(waveform, num_mel_bins=self.num_mel_bins, frame_length=self.frame_length, frame_shift=self.frame_shift,
                                    dither=0.1, energy_floor=0.0, sample_frequency=sample_frequency)
        
        # spec_aug
        if self.spec_aug:
            num_t_mask, num_f_mask, max_t, max_f = 2, 2, 50, 10
            y = mat.clone().detach()
            max_frames = y.size(0)
            max_freq = y.size(1)
            # time mask
            # that is turning some frame to zero
            for i in range(num_t_mask):
                start = random.randint(0, max_frames - 1)
                length = random.randint(1, max_t)
                end = min(max_frames, start + length)
                y[start:end, :] = 0

            # freq mask
            for i in range(num_f_mask):
                start = random.randint(0, max_freq - 1)
                length = random.randint(1, max_f)
                end = min(max_freq, start + length)
                y[:, start:end] = 0
        else:
            y = mat
        
        # frame sample to max_frame_num
        raw_frame_num = y.size(0)
        if raw_frame_num > self.max_frame_num:
            sample_rate = raw_frame_num / self.max_frame_num
            selected_idx = torch.tensor([i for i in range(raw_frame_num) if math.floor(i % sample_rate) == 0], dtype=torch.long)
            y = torch.index_select(y, 0, selected_idx)
        
        if not self.e2ener:
            sentence = self.data[index]["txt"]
        else:
            sentence = self.data[index]["ner_txt"]

        tokens = self.tokenize(sentence)
        key = self.data[index]["key"]
        if self.bart_tokenizer is not None:
            bart_input = self.word_field.transform([tokens])[0]
        else:
            bart_input = None
        
        return y, key, bart_input

    def tokenize(self, sentence):
        tokens = []
        for ch in sentence:
            if ch == ' ':
                ch = "▁"
            tokens.append(ch)
        return tokens
        
def bartseq2seq_collate_fn(batch):
    audio_feat = pad([instance[0] for instance in batch])
    audio_feat_length = torch.tensor([instance[0].size(0) for instance in batch],
                                    dtype=torch.int32)
    keys = [instance[1] for instance in batch]
    curr_bart = batch[0][2]
    if curr_bart is not None:
        bart_pad_idx = 0
        bart_input = pad([instance[2] for instance in batch], padding_value=bart_pad_idx)
        return {'audio_feat': audio_feat,
                'audio_feat_length': audio_feat_length,
                'keys': keys,
                'bart_input': bart_input}
    else:
        raise KeyError("need bart input")

class BartTxtSeq2SeqDataset(torch.utils.data.Dataset):
    def __init__(self, 
                json_file,
                bart_tokenizer=None, 
                e2ener=False,
                add_noise=False,
                mask_rate=0.35,
                poisson_avg=3) -> None:
        """
        in fnlp/bart-base-chinese, the tokenizer is same as bert-base-chinese
        """
        super().__init__()
        self.data = read_json(json_file)
        self.bart_tokenizer = bart_tokenizer
        self.e2ener = e2ener
        self.add_noise = add_noise
        self.mask_rate = mask_rate
        self.poisson_avg = poisson_avg
        self.poisson = torch.distributions.Poisson(poisson_avg)
        if self.bart_tokenizer is not None:
            self.word_field = SubwordField('bart',
                                    pad=self.bart_tokenizer.pad_token,
                                    unk=self.bart_tokenizer.unk_token,
                                    bos=self.bart_tokenizer.cls_token,
                                    eos=self.bart_tokenizer.sep_token,
                                    fix_len=10,
                                    tokenize=self.bart_tokenizer.tokenize)
            self.word_field.vocab = self.bart_tokenizer.get_vocab()
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        if not self.e2ener:
            tgt = self.data[index]["txt"]
        else:
            tgt = self.data[index]["ner_txt"]
        tgt_tokens = self.my_tokenize(tgt)

        # src = self.data[index]["asrout"]
        src = self.data[index]["txt"]
        src_tokens = self.my_tokenize(src)
        if self.add_noise:
            # TODO
            pass
        key = self.data[index]["key"]

        return self.word_field.transform([src_tokens])[0].squeeze(-1), self.word_field.transform([tgt_tokens])[0].squeeze(-1), key

    def my_tokenize(self, sentence):
        tokens = []
        for ch in sentence:
            if ch == ' ':
                ch = "▁"
            tokens.append(ch)
        return tokens

    def add_noise_for_text_infilling(self, src_tokens_lst, max_span_len=10):
        src_token_num = len(src_tokens_lst)
        n_masked_num = math.ceil(src_token_num * self.mask_rate)
        if n_masked_num == 0:
            return src_tokens_lst
        
        span_masked_res = []
        # containing the character masked and the [MASK] added
        masked_num = 0
        masked_mask = torch.tensor([1] * src_token_num, dtype=torch.long)
        # the num of [MASK] added
        added_mask_num = 0

        while masked_num < n_masked_num:
            span_len = min(self.poisson.sample(sample_shape=(1,)).item(), max_span_len)
            if span_len > 0:
                span_len = min()
            else:
                added_mask_num += 1
                masked_num += 1

def barttxtseq2seq_collate_fn(batch):
    bart_pad_idx = 0
    keys = [instance[2] for instance in batch]
    src = pad([instance[0] for instance in batch], padding_value=bart_pad_idx)
    tgt = pad([instance[1] for instance in batch], padding_value=bart_pad_idx)
    return {'keys': keys,
            'src': src,
            'tgt': tgt}

class CLASDataset(Dataset):
    def __init__(self, json_file, char_dict_file, phn_dict_file, ne_dict_file, is_training, is_dev, is_test, num_mel_bins=80, frame_length=25, frame_shift=10, max_frame_num=100000, speed_perturb=False, spec_aug=False, bert_tokenizer=None, e2ener=False, use_same_tokenizer=False, add_context=True, pad_context=2, use_phn=False, lang='CN', use_cl=False) -> None:
        super().__init__(json_file, char_dict_file, num_mel_bins, frame_length, frame_shift, max_frame_num, speed_perturb, spec_aug, bert_tokenizer, e2ener, use_same_tokenizer, add_context)
        self.ne_stoi = read_context_table(ne_dict_file)
        self.ne_itos = {v:k for k, v in self.ne_stoi.items()}
        self.is_training = is_training
        self.is_dev = is_dev
        self.is_test = is_test
        self.pad_context = pad_context
        self.use_phn = use_phn
        if self.use_phn:
            self.phn_vocab = read_symbol_table(phn_dict_file)
        self.lang = lang
        self.use_cl = use_cl

    def __getitem__(self, index):
        audio_path = self.data[index]["wav"]
        waveform, sample_frequency = ta.load(audio_path)

        # speed_pertrub
        if self.speed_perturb:
            speeds = [0.9, 1.0, 1.1]
            speed = random.choice(speeds)
            if speed != 1.0:
                waveform, _ = ta.sox_effects.apply_effects_tensor(
                waveform, sample_frequency,
                [['speed', str(speed)], ['rate', str(sample_frequency)]])

        # compute fbank
        waveform = waveform * (1 << 15)
        mat = ta.compliance.kaldi.fbank(waveform, num_mel_bins=self.num_mel_bins, frame_length=self.frame_length, frame_shift=self.frame_shift,
                                    dither=0.1, energy_floor=0.0, sample_frequency=sample_frequency)

        # spec_aug
        if self.spec_aug:
            num_t_mask, num_f_mask, max_t, max_f = 2, 2, 50, 10
            y = mat.clone().detach()
            max_frames = y.size(0)
            max_freq = y.size(1)
            # time mask
            # that is turning some frame to zero
            for i in range(num_t_mask):
                start = random.randint(0, max_frames - 1)
                length = random.randint(1, max_t)
                end = min(max_frames, start + length)
                y[start:end, :] = 0

            # freq mask
            for i in range(num_f_mask):
                start = random.randint(0, max_freq - 1)
                length = random.randint(1, max_f)
                end = min(max_freq, start + length)
                y[:, start:end] = 0
        else:
            y = mat

        # frame sample to max_frame_num
        raw_frame_num = y.size(0)
        if raw_frame_num > self.max_frame_num:
            sample_rate = raw_frame_num / self.max_frame_num
            selected_idx = torch.tensor([i for i in range(raw_frame_num) if math.floor(i % sample_rate) == 0], dtype=torch.long)
            y = torch.index_select(y, 0, selected_idx)

        if not self.e2ener:
            sentence = self.data[index]["txt"]
        else:
            sentence = self.data[index]["ner_txt"]

        ne_set = set([sentence[st: ed+1] for ne_label, st, ed in self.data[index]["ne_lst"] if ed > st])

        key = self.data[index]["key"]
        if self.use_phn:
            return y, sentence, ne_set, key, self.ne_itos, self.is_training, self.is_dev, self.is_test, self.char_dict, self.pad_context, self.use_phn, self.phn_vocab, self.lang, self.use_cl
        else: 
            return y, sentence, ne_set, key, self.ne_itos, self.is_training, self.is_dev, self.is_test, self.char_dict, self.pad_context, self.use_phn, None, self.lang, self.use_cl

def add_match_symbol(sentence, ne_set):
        """
        add '$' at the end of nes
        """
        # if len(ne_lst) == 0:
        #     return sentence
        # new_sentence = sentence
        # for i in range(len(ne_lst)):
        #     raw_st, raw_ed = ne_lst[i][1], ne_lst[i][2]
        #     new_sentence = new_sentence[0: raw_ed+1+i] + '$' + new_sentence[raw_ed+1+i:]
        # return new_sentence
        new_s = sentence
        for item in ne_set:
            new_s = re.sub(r'({})'.format(item), r'\1$', new_s)
        return new_s

def clas_collate_fn(batch):
    """
    ne_vocab: is_training==true, the ne_vocab is all the nes in train set.
              or, it is the supported vocabulary in the dev or test time.
    is_training: is_training==true during training and dev, we need to generate context vocabulary for every training batch.
    if_sample_nes: whhether to sample nes from ne_vocab for batch
    note: ne_vocab do not contain the NULL, we add NULL in the model

    """
    ne_vocab, is_training, is_dev, is_test, char_vocab = batch[0][4], batch[0][5], batch[0][6], batch[0][7], batch[0][8]

    batch_size = len(batch)
    audio_feat = pad([instance[0] for instance in batch])
    audio_feat_length = torch.tensor([instance[0].size(0) for instance in batch],
                                    dtype=torch.int32)

    raw_sentence_lst = [instance[1] for instance in batch]

    sample_num = None
    if is_training:
        batch_ne_set = set()
        for instance in batch:
            this_ne_set = instance[2]
            if len(this_ne_set) > 0:
                batch_ne_set = batch_ne_set | this_ne_set
            else:
                # sample n-grams as ne
                this_s = instance[1]
                k = torch.randint(1, 3, (1, )).item()
                n_order = min(torch.randint(2, 5, (1, )).item(), len(this_s))
                if n_order == len(this_s):
                    k = 1
                while k > 0:
                    st_idx = torch.randint(0, len(this_s)-n_order+1, (1, )).item()
                    batch_ne_set.add(this_s[st_idx:st_idx+n_order])
                    k -= 1
        
        max_bei = batch[0][9]
        # min_ne_num = batch_size
        # max_ne_num = batch_size * max_bei
        sample_num = int(torch.rand(1).item() * batch_size + batch_size * (max_bei-1))
        if len(batch_ne_set) < sample_num:
            # sample nes from the training_ne_vocab
            while len(batch_ne_set) < sample_num:
                sample_idx = random.randint(0, len(ne_vocab)-1)
                if len(ne_vocab[sample_idx]) > 1:
                    batch_ne_set.add(ne_vocab[sample_idx])
        
        batch_ne_lst = list(batch_ne_set)
        new_sentence_lst = [add_match_symbol(sentence, batch_ne_lst) for sentence in raw_sentence_lst]
    elif is_dev:
        # 因为要计算dev loss, 所以dev也要重新处理一下句子, dev用的是提供的全部的ne_vocab
        batch_ne_lst = [ne_vocab[i] for i in range(len(ne_vocab))]
        new_sentence_lst = [add_match_symbol(sentence, batch_ne_lst) for sentence in raw_sentence_lst]
    else:
        # 在测试的的时候并不需要用到sentence, 但是为了统一, 还是将这个输出
        batch_ne_lst = [ne_vocab[i] for i in range(len(ne_vocab))]
        new_sentence_lst = raw_sentence_lst

    # TODO: build batch_ne_lst tensor
    if is_training:
        # 在dev和test的时候context都是固定的，所以可以只创建一次, 如果是None, 则说明没有创建, 需要创建
        context_tensor = build_ne_vocab_tensor(batch_ne_lst, char_vocab)
    else:
        context_tensor = None

    # TODO: build new_sentence_lst tensor
    asr_target, asr_target_length = build_new_s_tensor(new_sentence_lst, char_vocab)

    keys = [instance[3] for instance in batch]

    return {'audio_feat': audio_feat,
            'asr_target': asr_target,
            'audio_feat_length': audio_feat_length,
            'asr_target_length': asr_target_length,
            'keys': keys,
            'need_att_mask': None,
            'context_tensor': context_tensor,
            'sample_num': sample_num}

def copyne_collate_fn(batch):
    """
    for instances without nes, we sample n-grams,
    and can choose to pad ne dict with other nes
    """
    ne_vocab, is_training, is_dev, is_test, char_vocab, use_phn, phn_vocab, lang, use_cl = batch[0][4], batch[0][5], batch[0][6], batch[0][7], batch[0][8], batch[0][10], batch[0][11], batch[0][12], batch[0][13]
    batch_size = len(batch)
    audio_feat = pad([instance[0] for instance in batch])
    audio_feat_length = torch.tensor([instance[0].size(0) for instance in batch],
                                    dtype=torch.int32)

    raw_sentence_lst = [instance[1] for instance in batch]
    sample_num = None
    # # ############## 对实体进行扰动来决定 hard negatives #################
    # if is_training:
    #     batch_ne_set = set()
    #     batch_real_ne_set = set()  # ✅ 只存真实实体
    #     for instance in batch:
    #         this_ne_set = instance[2]  # 来自标注的实体
    #         """
    #         在当前 copyne_collate_fn 的实现逻辑下，<no_bias> token 几乎学不到任何有效内容，甚至可能完全失效。
    #         保留部分句子为 truly no-bias（引入一个概率（比如 10~30%），不对“无实体”的句子做 n-gram 采样）
    #         如下所示：
    #         import random
    #         # 控制是否采样 n-gram
    #         if len(this_ne_set) > 0:
    #             batch_ne_set |= this_ne_set
    #         else:
    #             if random.random() < 0.7:  # 70% 采样伪实体，30% 留空
    #                 # sample n-gram as NE（保留原代码）
    #                 ...
    #             else:
    #                 # 什么也不做，这句将留作 no-bias 例子
    #                 pass
    #         """
    #         if len(this_ne_set) > 0:
    #             batch_ne_set = batch_ne_set | this_ne_set # 或通过采样生成
    #             batch_real_ne_set |= this_ne_set  # ✅ 收集真实实体
    #         else:
    #             # sample n-grams as ne（生成伪实体）
    #             this_s = instance[1]
    #             # k = torch.randint(1, 3, (1, )).item()
    #             k = torch.randint(1, 2, (1, )).item()   # 只取一个实体呢？
    #             n_order = min(torch.randint(2, 5, (1, )).item(), len(this_s))
    #             if n_order == len(this_s):
    #                 k = 1
    #             while k > 0:
    #                 st_idx = torch.randint(0, len(this_s)-n_order+1, (1, )).item()
    #                 n_gram = this_s[st_idx:st_idx + n_order]
    #                 if use_phn:
    #                     if lang == 'CN':
    #                         phn_lst = get_pinyin_for_entities(n_gram)
    #                     # 检查 n-gram 是否有phoneme序列
    #                     if phn_lst:   # 采样成功
    #                         batch_ne_set.add(n_gram)
    #                         k -= 1
    #                 else:
    #                     batch_ne_set.add(n_gram)
    #                     k -= 1
        
    #     # pad distractors 
    #     max_bei = batch[0][9] # pad_context = 2
    #     # sample_num = int(torch.rand(1).item() * batch_size + batch_size * (max_bei-1))  # 原始的采样数量
    #     max_bei = int(max_bei)
    #     sample_num = len(batch_ne_set) * (max_bei + 1)
    #     # print('len(batch_ne_set):', len(batch_ne_set))
    #     # print('sample_num:', sample_num)

    #     if not use_cl: # 不使用对比学习
    #         if len(batch_ne_set) < sample_num:
    #             # 方法二: 利用局部扰动补足
    #             new_distractors = set()
    #             for ne in batch_ne_set:
    #                 perturbs = perturbator.generate_partial_perturbations(ne, num_samples=max_bei)  # 局部扰动，取max_bei个
    #                 for p in perturbs:
    #                     if len(batch_ne_set | new_distractors) >= sample_num:
    #                         break
    #                     if p not in batch_ne_set:
    #                         new_distractors.add(p)
    #                 if len(batch_ne_set | new_distractors) >= sample_num:
    #                     break
    #             batch_ne_set |= new_distractors
    #             # 方法一（兜底）: 仍不足则从 vocab 中补
    #             # sample nes from the training_ne_vocab
    #             while len(batch_ne_set) < sample_num:
    #                 sample_idx = torch.randint(0, len(ne_vocab), (1, )).item()
    #                 ne_cand = ne_vocab[sample_idx]
    #                 if len(ne_cand) > 1:
    #                     batch_ne_set.add(ne_cand)
    #         batch_ne_lst = list(batch_ne_set)
    #     else: # 使用对比学习
    #         if len(batch_ne_set) < sample_num:
    #             # 初始化：记录目标实体 -> 负样本字符串
    #             batch_pos_neg_str_map = {}  # 临时记录字符串
    #             new_distractors = set()
    #             # for ne in batch_ne_set: # 对所有实体做扰动
    #             for ne in batch_real_ne_set:  # ✅ 只对真实实体做扰动
    #                 perturbs = perturbator.generate_partial_perturbations(ne, num_samples=max_bei)
    #                 selected_negs = []
    #                 for p in perturbs:
    #                     if len(batch_ne_set | new_distractors) >= sample_num:
    #                         break
    #                     if p not in batch_ne_set:
    #                         new_distractors.add(p)
    #                         selected_negs.append(p)
    #                 if selected_negs:
    #                     batch_pos_neg_str_map[ne] = selected_negs  # 字符串形式

    #             batch_ne_set |= new_distractors
            
    #         batch_ne_lst = list(batch_ne_set)
    #         pos_neg_map_idx = {}
    #         pos_entity_len_map = {}  # {pos_idx: entity_len}

    #         for pos_str, neg_str_list in batch_pos_neg_str_map.items():
    #             if pos_str not in batch_ne_lst:
    #                 continue
    #             pos_idx = batch_ne_lst.index(pos_str)
    #             pos_entity_len_map[pos_idx] = len(pos_str)  # ⚠️ 简化：每个汉字=1个token（前提是 char-level）
    #             neg_indices = [batch_ne_lst.index(neg_str) for neg_str in neg_str_list if neg_str in batch_ne_lst]
    #             if neg_indices:
    #                 pos_neg_map_idx[pos_idx] = neg_indices
    #         # print("batch_ne_lst:", len(batch_ne_lst))
    #         # print("batch_ne_lst:", batch_ne_lst)
    #         # print("pos_neg_map_idx:", pos_neg_map_idx)
    #         # print("pos_entity_len_map:", pos_entity_len_map)
    #         # input('ssssss')
    #         # ############## 对实体进行扰动来决定 hard negatives #################

    # ############## 在batch内部来决定 hard negatives #################
    if is_training:
        batch_real_ne_set = set()
        batch_ne_set = set()

        for instance in batch:
            this_ne_set = instance[2]  # 实体集（真实标注）
            this_s = instance[1]       # 当前样本 token list

            if len(this_ne_set) > 0:
                batch_real_ne_set |= this_ne_set
                batch_ne_set |= this_ne_set
            else:
                # 构造伪实体（n-gram）
                k = torch.randint(1, 2, (1, )).item()
                n_order = min(torch.randint(2, 5, (1, )).item(), len(this_s))
                if n_order == len(this_s):
                    k = 1
                while k > 0:
                    st_idx = torch.randint(0, len(this_s)-n_order+1, (1, )).item()
                    sampled_ngram = this_s[st_idx:st_idx+n_order]
                    batch_ne_set.add(sampled_ngram)
                    k -= 1

        # 加载 hard negatives JSON
        with open('/data/ASR/CopyNE/data_to_upload/aishell_vocab/train_ne_hard_negatives_tone_top10.json', 'r') as f:
            hard_neg_dict = json.load(f)

        batch_ne_lst = list(batch_ne_set)  # 先加入真实 + 伪实体
        batch_ne_idx_lst = [-1] * len(batch_ne_lst)  # 占位
        ne2idx = {ne: i for i, ne in enumerate(batch_ne_lst)}

        pos_neg_map_idx = {}
        pos_entity_len_map = {}

        for real_ne in batch_real_ne_set:
            if real_ne not in hard_neg_dict or len(real_ne) <= 1:
                continue

            # 如果真实实体不在 batch_ne_lst，则加入
            if real_ne not in ne2idx:
                real_ne_idx = len(batch_ne_lst)
                batch_ne_lst.append(real_ne)
                batch_ne_idx_lst.append(hard_neg_dict[real_ne]["index"])
                ne2idx[real_ne] = real_ne_idx
            else:
                real_ne_idx = ne2idx[real_ne]
                batch_ne_idx_lst[real_ne_idx] = hard_neg_dict[real_ne]["index"]

            pos_entity_len_map[real_ne_idx] = len(real_ne)

            neg_candidates = hard_neg_dict[real_ne]["negatives"]
            added_neg_indices = []

            for neg in neg_candidates:
                neg_word = neg["word"]
                neg_vocab_index = neg["index"]
                if len(neg_word) <= 1 or neg_word in ne2idx:
                    continue
                neg_idx = len(batch_ne_lst)
                batch_ne_lst.append(neg_word)
                batch_ne_idx_lst.append(neg_vocab_index)
                ne2idx[neg_word] = neg_idx
                added_neg_indices.append(neg_idx)
                if len(added_neg_indices) == 2:
                    break
            if added_neg_indices:
                pos_neg_map_idx[real_ne_idx] = added_neg_indices
        # 修复之前填的 -1 占位 index
        for i, ne in enumerate(batch_ne_lst):
            if batch_ne_idx_lst[i] == -1 and ne in hard_neg_dict:
                batch_ne_idx_lst[i] = hard_neg_dict[ne]["index"]

        # # 输出调试
        # print('batch_ne_lst:', batch_ne_lst)
        # print('batch_ne_idx_lst:', batch_ne_idx_lst)
        # print('pos_neg_map_idx:', pos_neg_map_idx)
        # print('pos_entity_len_map:', pos_entity_len_map)
        # # input('>>>> Press Enter to continue...')

        # 1. 保存原始索引
        original_indices = list(range(len(batch_ne_lst)))
        shuffled_indices = original_indices.copy()
        random.shuffle(shuffled_indices)
        # 2. 重新排列实体和索引
        batch_ne_lst = [batch_ne_lst[i] for i in shuffled_indices]
        batch_ne_idx_lst = [batch_ne_idx_lst[i] for i in shuffled_indices]
        # 3. 构造 old_idx -> new_idx 的映射
        old_to_new = {old: new for new, old in enumerate(shuffled_indices)}
        # 4. 更新 pos_neg_map_idx & pos_entity_len_map
        new_pos_neg_map_idx = {}
        new_pos_entity_len_map = {}
        for old_pos_idx, negs in pos_neg_map_idx.items():
            new_pos_idx = old_to_new[old_pos_idx]
            new_negs = [old_to_new[neg_idx] for neg_idx in negs if neg_idx in old_to_new]
            if new_negs:
                new_pos_neg_map_idx[new_pos_idx] = new_negs
                new_pos_entity_len_map[new_pos_idx] = pos_entity_len_map[old_pos_idx]
        # 替换旧映射
        if use_cl:
            pos_neg_map_idx = new_pos_neg_map_idx
            pos_entity_len_map = new_pos_entity_len_map
        else:
            pos_neg_map_idx = None
            pos_entity_len_map = None

        # # ✅ 打印打乱后的结果
        # print('🔀 Shuffled batch_ne_lst:', batch_ne_lst)
        # print('🔀 Shuffled batch_ne_idx_lst:', batch_ne_idx_lst)
        # print('🔀 Updated pos_neg_map_idx:', pos_neg_map_idx)
        # print('🔀 Updated pos_entity_len_map:', pos_entity_len_map)
        # input('>>>> Press Enter after shuffle...')
        # ############## 在batch内部来决定 hard negatives #################

    # # ############## Original sample way #################
    # if is_training:
    #     batch_ne_set = set()
    #     for instance in batch:
    #         this_ne_set = instance[2]
    #         if len(this_ne_set) > 0:
    #             batch_ne_set = batch_ne_set | this_ne_set
    #         else:
    #             # sample n-grams as ne
    #             this_s = instance[1]
    #             k = torch.randint(1, 3, (1, )).item()
    #             n_order = min(torch.randint(2, 5, (1, )).item(), len(this_s))
    #             if n_order == len(this_s):
    #                 k = 1
    #             while k > 0:
    #                 st_idx = torch.randint(0, len(this_s)-n_order+1, (1, )).item()
    #                 batch_ne_set.add(this_s[st_idx:st_idx+n_order])
    #                 k -= 1
        
    #     max_bei = batch[0][9]
    #     # min_ne_num = batch_size
    #     # max_ne_num = batch_size * max_bei
    #     sample_num = int(torch.rand(1).item() * batch_size + batch_size * (max_bei-1))
    #     if len(batch_ne_set) < sample_num:
    #         # sample nes from the training_ne_vocab
    #         while len(batch_ne_set) < sample_num:
    #             sample_idx = random.randint(0, len(ne_vocab)-1)
    #             if len(ne_vocab[sample_idx]) > 1:
    #                 batch_ne_set.add(ne_vocab[sample_idx])
        
    #     batch_ne_lst = list(batch_ne_set)
    #     new_sentence_lst = [add_match_symbol(sentence, batch_ne_lst) for sentence in raw_sentence_lst]
    # # ############## Original sample way #################
            
        
    elif is_dev:
        # dev is used to analyse the effect of the size of the vocab
        # we use the _min_len file, so the set will not be empty
        batch_ne_set = set()
        for instance in batch:
            this_ne_set = instance[2]
            if len(this_ne_set) > 0:
                batch_ne_set = batch_ne_set | this_ne_set
        # only use the ne in the sentence, without n-grams and other nes
        batch_ne_lst = list(batch_ne_set)
    else:
        batch_ne_lst = [ne_vocab[i] for i in range(len(ne_vocab))]
        # batch_ne_lst = sorted(batch_ne_lst, key=lambda x:len(x), reverse=True)
    
    if use_phn:
        # 初始化一个空列表用于存储所有不同的音素
        batch_phn_lst = []
        # 对 batch_ne_lst 中的每个文本进行处理
        for text in batch_ne_lst:
            # 提取音素列表
            if lang == 'CN':
                phn_lst = get_pinyin_for_entities(text)
            # phn_lst = pyopenjtalk.g2p(text, kana=False, join=False)
            if not phn_lst:
                print(text)
                print(phn_lst)
            # 将音素列表合并到列表中
            batch_phn_lst.append(phn_lst)

    if is_training:
        context_tensor = build_ne_vocab_tensor(batch_ne_lst, char_vocab)
        if use_phn:
            try:
                # 检查是否存在 'ｃ'
                contains_c = any('ｃ' in sublist for sublist in batch_phn_lst)
                if contains_c:
                    # 替换 'ｃ' 为 'c'
                    batch_phn_lst = [
                        [phoneme.replace('ｃ', 'c') for phoneme in sublist]
                        for sublist in batch_phn_lst
                    ]
                context_phn_tensor = build_ne_vocab_tensor(batch_phn_lst, phn_vocab)
            except KeyError:
                print("batch_phn_lst:", batch_phn_lst)
                print("phn_vocab:", phn_vocab)
        att_tgt = pad([build_copy_tgt(sent, batch_ne_lst) for sent in raw_sentence_lst], padding_value=-1)
    elif is_dev:
        context_tensor = build_ne_vocab_tensor(batch_ne_lst, char_vocab)
        if use_phn:
            context_phn_tensor = build_ne_vocab_tensor(batch_phn_lst, phn_vocab)
        att_tgt = pad([build_copy_tgt(sent, batch_ne_lst) for sent in raw_sentence_lst], padding_value=-1)
    else:
        context_tensor = None
        if use_phn:
            context_phn_tensor = None
            if use_cl:
                pos_neg_map_idx = None
                pos_entity_len_map = None
        att_tgt = None

        # # ------------------ hjj ------------------
        # # 另一种构建方法: 只保留在句子中出现过的实体,并且加上扰动
        # # 筛选出现过的 NE
        # new_batch_ne_lst = [ne for ne in batch_ne_lst if any(ne in sent for sent in raw_sentence_lst)]
        # sample_num = 200
        # if len(new_batch_ne_lst) < sample_num:
        #     # 利用局部扰动补足
        #     new_batch_ne_lst = set(new_batch_ne_lst)
        #     new_distractors = set()
        #     for ne in new_batch_ne_lst:
        #         perturbs = perturbator.generate_partial_perturbations(ne, num_samples=1)  # 局部扰动，取max_bei个
        #         for p in perturbs:
        #             if len(new_batch_ne_lst | new_distractors) >= sample_num:
        #                 break
        #             if p not in new_batch_ne_lst:
        #                 new_distractors.add(p)
        #         if len(new_batch_ne_lst | new_distractors) >= sample_num:
        #             break
        #     new_batch_ne_lst |= new_distractors
        #     # 仍不足则从 vocab 中补
        #     # sample nes from the training_ne_vocab
        #     while len(new_batch_ne_lst) < sample_num:
        #         sample_idx = torch.randint(0, len(ne_vocab), (1, )).item()
        #         ne_cand = ne_vocab[sample_idx]
        #         if len(ne_cand) > 1:
        #             new_batch_ne_lst.add(ne_cand)
        # batch_ne_lst = list(new_batch_ne_lst)
        # context_tensor = build_ne_vocab_tensor(batch_ne_lst, char_vocab)
        # if use_phn:
        #         # 初始化一个空列表用于存储所有不同的音素
        #         batch_phn_lst = []
        #         # 对 batch_ne_lst 中的每个文本进行处理
        #         for text in batch_ne_lst:
        #             # 提取音素列表
        #             if lang == 'CN':
        #                 phn_lst = get_pinyin_for_entities(text)
        #             # phn_lst = pyopenjtalk.g2p(text, kana=False, join=False)
        #             if not phn_lst:
        #                 print(text)
        #                 print(phn_lst)
        #             # 将音素列表合并到列表中
        #             batch_phn_lst.append(phn_lst)
        # if use_phn:
        #     context_phn_tensor = build_ne_vocab_tensor(batch_phn_lst, phn_vocab)
        # # ------------------ hjj ------------------

        # # ------------------ hjj 每句话都不同上下文 ------------------
        batch_ne_set = set()
        for instance in batch:
            this_ne_set = instance[2]
            if len(this_ne_set) > 0:
                batch_ne_set = batch_ne_set | this_ne_set
        
        # pad distractors
        max_bei = batch[0][9]
        sample_num = 0 # 改变这里为干扰项个数
        if len(batch_ne_set) < sample_num:
            # sample nes from the training_ne_vocab
            # 固定随机种子（一次性执行即可）
            random.seed(42)
            torch.manual_seed(42)
            while len(batch_ne_set) < sample_num:
                sample_idx = torch.randint(0, len(ne_vocab), (1, )).item()
                if len(ne_vocab[sample_idx]) > 1:
                    batch_ne_set.add(ne_vocab[sample_idx])
        batch_ne_lst = list(batch_ne_set)

        if not batch_ne_lst:
            batch_ne_lst = ['淦']

        if use_phn:
            # 初始化一个空列表用于存储所有不同的音素
            batch_phn_lst = []
            # 对 batch_ne_lst 中的每个文本进行处理
            for text in batch_ne_lst:
                # 提取音素列表
                phn_lst = get_pinyin_for_entities(text)
                if not phn_lst:
                    print(text)
                    print(phn_lst)
                # 将音素列表合并到列表中
                batch_phn_lst.append(phn_lst)

        context_tensor = build_ne_vocab_tensor(batch_ne_lst, char_vocab)
        if use_phn:
            context_phn_tensor = build_ne_vocab_tensor(batch_phn_lst, phn_vocab)
        att_tgt = pad([build_copy_tgt(sent, batch_ne_lst) for sent in raw_sentence_lst], padding_value=-1)
        # # ------------------ hjj 每句话都不同上下文 ------------------

    asr_target, asr_target_length = build_new_s_tensor(raw_sentence_lst, char_vocab)
    keys = [instance[3] for instance in batch]

    if use_phn:
        if not use_cl:
            return {'audio_feat': audio_feat,
                    'asr_target': asr_target,
                    'audio_feat_length': audio_feat_length,
                    'asr_target_length': asr_target_length,
                    'keys': keys,
                    'need_att_mask': None,
                    'context_tensor': context_tensor,
                    'sample_num': sample_num,
                    'ne_lst': batch_ne_lst,
                    'att_tgt': att_tgt,
                    'context_phn_tensor': context_phn_tensor}
        else:
            return {'audio_feat': audio_feat,
                    'asr_target': asr_target,
                    'audio_feat_length': audio_feat_length,
                    'asr_target_length': asr_target_length,
                    'keys': keys,
                    'need_att_mask': None,
                    'context_tensor': context_tensor,
                    'sample_num': sample_num,
                    'ne_lst': batch_ne_lst,
                    'att_tgt': att_tgt,
                    'context_phn_tensor': context_phn_tensor,
                    'pos_neg_map_idx': pos_neg_map_idx,
                    'pos_entity_len_map': pos_entity_len_map} # 👈 用于 contrastive loss
    else:
        return {'audio_feat': audio_feat,
                'asr_target': asr_target,
                'audio_feat_length': audio_feat_length,
                'asr_target_length': asr_target_length,
                'keys': keys,
                'need_att_mask': None,
                'context_tensor': context_tensor,
                'sample_num': sample_num,
                'ne_lst': batch_ne_lst,
                'att_tgt': att_tgt}

def build_copy_tgt(sentence, ne_lst):
    res = [len(ne_lst)] * (len(sentence)+1)  # 初始化：所有位置默认“不属于实体”
    for idx, ne in enumerate(ne_lst):
        lst = [(item.span()[0], item.span()[1]-1) for item in re.finditer(ne, sentence)]
        for st, ed in lst:
            if res[st] != len(ne_lst):
                continue
            res[st] = idx   # 将匹配到的第一个位置 st 标记为实体 ne 的 index
    return torch.tensor(res, dtype=torch.int64)
    
def build_ne_vocab_tensor(ne_lst, char_vocab):
    res = []
    for ne in ne_lst:
        label = []
        for ch in ne:
            if ch == 'ｃ':
                ch == 'c'
            if ch == ' ':
                ch = '_'
            if ch in char_vocab:
                label.append(char_vocab[ch])
            elif '<unk>' in char_vocab:
                label.append(char_vocab['<unk>'])
            else:
                print("ne: ", ne)
                print("ch: ", ch)
                raise KeyError
        res.append(torch.tensor(label, dtype=torch.long))
    return pad(res, padding_value=-1)
    
def build_new_s_tensor(new_s_lst, char_vocab):
    s_tensor = build_ne_vocab_tensor(new_s_lst, char_vocab)
    return s_tensor, s_tensor.ne(-1).sum(-1)

class CopyASRDataset(Dataset):
    def __init__(self, json_file, char_dict_file, ne_dict_file, is_training, is_dev, is_test, num_mel_bins=80, frame_length=25, frame_shift=10, max_frame_num=100000, speed_perturb=False, spec_aug=False, bert_tokenizer=None, e2ener=False, use_same_tokenizer=False, pad_context=2, add_context=True):
        super().__init__(json_file, char_dict_file, num_mel_bins, frame_length, frame_shift, max_frame_num, speed_perturb, spec_aug, bert_tokenizer, e2ener, use_same_tokenizer, add_context)
        self.ne_stoi = read_context_table(ne_dict_file)
        self.ne_itos = {v:k for k, v in self.ne_stoi.items()}
        assert min(len(k) for k in self.ne_stoi.keys()) > 1
        self.is_training = is_training
        self.is_dev = is_dev
        self.is_test = is_test
        self.pad_context = pad_context
        char_itos_dict = {v:k for k, v in self.char_dict.items()}
        self.char_itos = [char_itos_dict[i] for i in range(len(char_itos_dict))]

    def __getitem__(self, index):
        audio_path = self.data[index]["wav"]
        waveform, sample_frequency = ta.load(audio_path)

        # speed_pertrub
        if self.speed_perturb:
            speeds = [0.9, 1.0, 1.1]
            speed = random.choice(speeds)
            if speed != 1.0:
                waveform, _ = ta.sox_effects.apply_effects_tensor(
                waveform, sample_frequency,
                [['speed', str(speed)], ['rate', str(sample_frequency)]])

        # compute fbank
        waveform = waveform * (1 << 15)
        mat = ta.compliance.kaldi.fbank(waveform, num_mel_bins=self.num_mel_bins, frame_length=self.frame_length, frame_shift=self.frame_shift,
                                    dither=0.1, energy_floor=0.0, sample_frequency=sample_frequency)

        # spec_aug
        if self.spec_aug:
            num_t_mask, num_f_mask, max_t, max_f = 2, 2, 50, 10
            y = mat.clone().detach()
            max_frames = y.size(0)
            max_freq = y.size(1)
            # time mask
            # that is turning some frame to zero
            for i in range(num_t_mask):
                start = random.randint(0, max_frames - 1)
                length = random.randint(1, max_t)
                end = min(max_frames, start + length)
                y[start:end, :] = 0

            # freq mask
            for i in range(num_f_mask):
                start = random.randint(0, max_freq - 1)
                length = random.randint(1, max_f)
                end = min(max_freq, start + length)
                y[:, start:end] = 0
        else:
            y = mat

        # frame sample to max_frame_num
        raw_frame_num = y.size(0)
        if raw_frame_num > self.max_frame_num:
            sample_rate = raw_frame_num / self.max_frame_num
            selected_idx = torch.tensor([i for i in range(raw_frame_num) if math.floor(i % sample_rate) == 0], dtype=torch.long)
            y = torch.index_select(y, 0, selected_idx)

        if not self.e2ener:
            sentence = self.data[index]["txt"]
        else:
            sentence = self.data[index]["ner_txt"]
        
        # only contain nes that length > 1
        ne_set = set([sentence[st: ed+1] for ne_label, st, ed in self.data[index]["ne_lst"] if ed>st])

        key = self.data[index]["key"]

        return y, sentence, ne_set, key, self.ne_itos, self.is_training, self.is_dev, self.is_test, self.char_dict, self.pad_context, self.char_itos

def copyasr_collate_fn(batch):
    """_summary_
        for instances without nes, we sample n-grams,
        and can choose to pad ne dict with other nes.
        use max match 
    """
    ne_vocab, is_training, is_dev, is_test, char_vocab = batch[0][4], batch[0][5], batch[0][6], batch[0][7], batch[0][8]
    char_itos = batch[0][10]
    unk_token = "<unk>"
    unk_id = char_vocab[unk_token]
    eos_token = "<sos/eos>"
    eos_id = char_vocab[eos_token]
    batch_size = len(batch)
    audio_feat = pad([instance[0] for instance in batch])
    audio_feat_length = torch.tensor([instance[0].size(0) for instance in batch],
                                    dtype=torch.int32)

    raw_sentence_lst = [instance[1] for instance in batch]
    sample_num = None
    if is_training:
        batch_ne_set = set()
        for instance in batch:
            this_ne_set = instance[2]
            if len(this_ne_set) > 0:
                batch_ne_set = batch_ne_set | this_ne_set
            else:
                # sample n-grams as ne
                this_s = instance[1]
                if len(this_s) <= 1:
                    continue
                k = torch.randint(1, 3, (1, )).item()
                n_order = min(torch.randint(2, 5, (1, )).item(), len(this_s))
                if n_order == len(this_s):
                    k = 1
                while k > 0:
                    # may have the same st_idx, but its ok
                    st_idx = torch.randint(0, len(this_s)-n_order+1, (1, )).item()
                    batch_ne_set.add(this_s[st_idx:st_idx+n_order])
                    k -= 1
        # pad distractors
        # sample nes from the training_ne_vocab
        num_inbatch_nums = len(batch_ne_set)
        sample_num = (batch[0][9]-1) * num_inbatch_nums
        while sample_num > 0:
            sample_idx = torch.randint(0, len(ne_vocab), (1, )).item()
            if ne_vocab[sample_idx] not in batch_ne_set:
                batch_ne_set.add(ne_vocab[sample_idx])
                sample_num -= 1
        batch_ne_lst = list(batch_ne_set)
        # 从大到小排序
        batch_ne_lst = sorted(batch_ne_lst, key=lambda x:len(x), reverse=True)
        assert min(len(ne) for ne in batch_ne_lst) > 1
    elif is_dev:
        batch_ne_lst = [ne_vocab[i] for i in range(len(ne_vocab))]
    else:
        batch_ne_lst = [ne_vocab[i] for i in range(len(ne_vocab))]
    
    if is_training:
        context_tensor = build_ne_vocab_tensor(batch_ne_lst, char_vocab)
        batch_info_tgt = []
        batch_info_mask = []
        for sent in raw_sentence_lst:
            info_tgt, info_mask = build_infonce_tgt(sent, batch_ne_lst, char_itos, unk_id, eos_id)
            batch_info_tgt.append(info_tgt)
            batch_info_mask.append(info_mask)
        batch_info_tgt = pad(batch_info_tgt, padding_value=-1)
        batch_info_mask = pad(batch_info_mask, padding_value=0).bool()
    else:
        context_tensor = None
        batch_info_tgt = None
        batch_info_mask = None
    
    asr_target, asr_target_length = build_new_s_tensor(raw_sentence_lst, char_vocab)
    keys = [instance[3] for instance in batch]
    return {'audio_feat': audio_feat,
            'asr_target': asr_target,
            'audio_feat_length': audio_feat_length,
            'asr_target_length': asr_target_length,
            'keys': keys,
            'need_att_mask': None,
            'context_tensor': context_tensor,
            'sample_num': sample_num,
            'ne_lst': batch_ne_lst,
            'info_tgt': batch_info_tgt,
            'info_mask': batch_info_mask}

def build_infonce_tgt(s, ne_lst, char_itos, unk_id, eos_id):
    """
    use max match
    """
    match_lst = char_itos + ne_lst
    res = [unk_id] * len(s)  # 初始化res列表， 每个字符属于match_lst中的哪个词，全部填充为unk_id
    mask = [False] * len(s)  # 初始化mask列表, 每个字符是否是一个切分的首个字符，全部填充为False
    i = 0
    len_max = min(len(s), max(len(ne) for ne in match_lst))
    while i < len(s):
        match = False
        for length in range(len_max, 0, -1):
            if s[i:i+length] in match_lst:
                res[i:i+length] = [match_lst.index(s[i:i+length])] * length
                if length == 1:
                    mask[i] = True
                else:
                    mask[i] = True
                    mask[i+1:i+length] = [False] * (length - 1)
                i += length
                match = True
                break
        if not match:
            mask[i] = True
            i += 1
        len_max = min(len_max, len(s) - i)
    # shift
    res.append(eos_id)
    mask.append(True)
    return torch.tensor(res, dtype=torch.int64), torch.tensor(mask, dtype=torch.long)



    
         
        

            

