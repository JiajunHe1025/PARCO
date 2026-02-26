import os
import requests
from bs4 import BeautifulSoup

def fetch_most_common_chars():
    # 来源为清华开放汉字资源
    url = 'https://www.qqxiuzi.cn/zh/hanzi-pinyin/guifanhanzi.php'
    response = requests.get(url)
    response.encoding = 'utf-8'

    soup = BeautifulSoup(response.text, 'html.parser')
    pre_blocks = soup.find_all('pre')
    common_chars = []

    # 一级表和二级表
    for block in pre_blocks[:2]:
        lines = block.text.strip().split('\n')
        for line in lines:
            common_chars.extend(list(line.strip()))

    return common_chars

def write_to_file(char_list, output_path='/data/ASR/PARCO/utils/common_chars.txt'):
    with open(output_path, 'w', encoding='utf-8') as f:
        for char in char_list:
            f.write(char + '\n')
    print(f"✅ 已成功写入 {len(char_list)} 个常用汉字至 {output_path}")

if __name__ == '__main__':
    chars = fetch_most_common_chars()
    write_to_file(chars)