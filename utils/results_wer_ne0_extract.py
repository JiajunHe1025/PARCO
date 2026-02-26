input_path = "/data/ASR/PARCO/test-addne-parco_aishell_beta1_conformer_tone_nocl_maxbei2_64_lambda1_hardnegfromvocab.asr.ne-cer"
output_path = "/data/ASR/PARCO/wer_errors_only.txt"

with open(input_path, "r", encoding="utf-8") as infile, open(output_path, "w", encoding="utf-8") as outfile:
    block = []
    for line in infile:
        if line.strip() == "":
            # 判断当前 block 是否是 WER ≠ 0 的
            for bline in block:
                if bline.startswith("WER:"):
                    wer = float(bline.split()[1])
                    if wer != 0.0:
                        outfile.write("".join(block) + "\n")
                    break
            block = []
        else:
            block.append(line)
    # 处理最后一个 block（如果没有以空行结束）
    if block:
        for bline in block:
            if bline.startswith("WER:"):
                wer = float(bline.split()[1])
                if wer != 0.0:
                    outfile.write("".join(block) + "\n")
                break

print(f"已将所有 WER ≠ 0 的条目写入 {output_path}")