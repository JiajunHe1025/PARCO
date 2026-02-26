# 读取文件并解析每个utterance
def parse_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        data = file.read().split('\n\n')
    
    utterances = {}
    for entry in data:
        lines = entry.split('\n')
        # print('lines: ', lines)
        try:
            utt = lines[1].split(': ')[1]  # 提取utt标识符
            lab = lines[3].split(': ')[1].strip()  # 提取lab
            rec = lines[4].split(': ')[1].strip()  # 提取rec
        except IndexError:
            print(utt)
        
        utterances[utt] = {'lab': lab, 'rec': rec}
    
    return utterances

# 比较两个文件并找出错误的情况
def find_mismatches(file1, file2, output_file):
    # 解析文件
    utterances_file1 = parse_file(file1)
    utterances_file2 = parse_file(file2)
    
    mismatches = []
    
    # 对比两个文件中相同utt的情况
    for utt in utterances_file1:
        if utt in utterances_file2:
            lab1 = utterances_file1[utt]['lab']
            rec1 = utterances_file1[utt]['rec']
            lab2 = utterances_file2[utt]['lab']
            rec2 = utterances_file2[utt]['rec']
            
            # 如果lab和rec不匹配，记录下该例子
            if lab1 != rec1 and lab2 == rec2:
                mismatches.append(f"utt: {utt}\nlab: {lab1}\nrec: {rec1}\n")
    
    # 将错误识别的内容写入新的txt文件
    with open(output_file, 'w', encoding='utf-8') as output:
        output.write("\n".join(mismatches))

# 文件路径
# file1 = '/data/CopyNE/test-addne-conformer.pred.asr.ne-cer'
# file2 = '/data/PARCO_CN/test-addne-parco-conformer.pred.asr.ne-cer'
# output_file = '/data/PARCO_CN/mismatched_utterances.txt'
file2 = '//data/ASR/CopyNE/test-addne-0.9-conformer-firsttoken-phnfilter-0dis.pred.asr.ne-wer'
file1 = '/data/ASR/CopyNE/test-addne-0.9-conformer1-0dis.pred.asr.ne-wer'
output_file = '/data/ASR/CopyNE/mismatched_utterances.txt'

# 执行对比并生成新的文件
find_mismatches(file1, file2, output_file)

print("Mismatched utterances have been saved to", output_file)